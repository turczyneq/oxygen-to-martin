import os

import pint_csv
from pathlib import Path
import json
import pint
import pandas as pd
from pandarallel import pandarallel

import numpy as np

import statsmodels.api as sm
import statsmodels.formula.api as smf

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cmocean

HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_ARGO_ALOHA = HERE / "data" / "argo_aloha.csv"
INPUT_FILE_ARGO_PAPA = HERE / "data" / "argo_papa.csv"
INPUT_FILE_ARGO_PAPSO = HERE / "data" / "argo_papso.csv"

INPUT_FILE_SEDIMENT_PAPA = HERE / "data" / "poc_flux_estapa_2020.csv"
INPUT_FILE_SEDIMENT_PAPSO = HERE / "data" / "poc_flux_giering_2014.csv"
INPUT_FILE_SEDIMENT_LONG = HERE / "raw_data" / "poc_flux_long.csv"

INPUT_FILE_CONSTANTS = HERE / "physical_values.json"
STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

OUTPUT_FILE_LOC = HERE / "graphics"

STATIONS = {
    "aloha": INPUT_FILE_ARGO_ALOHA,
    "papa": INPUT_FILE_ARGO_PAPA,
    "papso": INPUT_FILE_ARGO_PAPSO,
}
DEPTH_BIN_SIZE = 30
TIME_BIN_SIZE = 30
BIN_SIZE_TRAPS = 50

pandarallel.initialize(os.cpu_count() - 1)

# =========================
# Figure settings
# =========================

FIGURE_WIDTH = 10
FIGURE_HEIGHT = 6

plt.style.use(STYLE_FILE)
TABLEAU = list(mcolors.TABLEAU_COLORS)

CMAP = cmocean.cm.thermal

# =========================
# Physical quantities
# =========================

ureg = pint.get_application_registry()

with open(INPUT_FILE_CONSTANTS, "r") as file:
    PHYSICAL_QUANTITIES = json.load(file)


def from_constants(name):
    return PHYSICAL_QUANTITIES[name]["value"]


MOLECULAR_WEIGHT = 12 * ureg("g/mol")
eddy_surface = from_constants("eddy_surface") * ureg("m^2/s")
eddy_quiescent = from_constants("eddy_quiescent") * ureg("m^2/s")
eddy_attenuation = from_constants("eddy_attenuation") * ureg("1/m")

# =========================
# Load long data
# =========================

df_long = pd.read_csv(INPUT_FILE_SEDIMENT_LONG)
df_long = df_long.rename(
    columns={
        "Depth water [m] (Sediment trap deployment depth)": "depth",
        "POC flux [mg/m**2/day]": "carbon_flux",
    }
)

df_long["depth"] = df_long["depth"].astype("pint[m]")
df_long["carbon_flux"] = (
    df_long["carbon_flux"].astype("pint[mg/m^2/day]") / MOLECULAR_WEIGHT
).pint.to("mmol/m^2/s")

df_long = df_long[df_long["carbon_flux"].notna()]

# =========================
# Fit data to the station PAPA
# =========================

papa_df_full = pint_csv.pint_pandas_from_csv(STATIONS["papa"])

papa_df_full["bin_depth"] = DEPTH_BIN_SIZE * (
    (papa_df_full["depth"] / DEPTH_BIN_SIZE).pint.m.round()
)
depth_bins_list = sorted(papa_df_full["bin_depth"].unique())[:-1]

floats_ids = papa_df_full["float_id"].unique()

papa_df_full["day_of_year"] = pd.to_datetime(papa_df_full["date"]).dt.dayofyear.astype(
    "pint[day]"
)
papa_df_full["bin_days"] = TIME_BIN_SIZE * (
    (papa_df_full["day_of_year"] / TIME_BIN_SIZE).pint.m.round()
)
time_bins_list = sorted(papa_df_full["bin_days"].unique())[:-1]


def create_X_matrix(row):
    "TODO do this but vectorized"
    coeffs_depth = row["depth"].m - depth_bins_list
    coeffs_depth = np.maximum(coeffs_depth, 0)
    new_row = {f"depth_coeff{n}": coef for n, coef in enumerate(coeffs_depth)}

    new_row["intercept"] = 1

    coeffs_time = row["day_of_year"].m - time_bins_list
    coeffs_time = np.maximum(coeffs_time, 0)
    new_row.update({f"time_coeff{n}": coef for n, coef in enumerate(coeffs_time)})

    return pd.Series(new_row)


fits = {}
for float_id in floats_ids:
    mask = papa_df_full["float_id"] == float_id
    to_analys = papa_df_full[mask]

    X = to_analys.parallel_apply(create_X_matrix, axis=1)
    y = pd.DataFrame({"oxygen": to_analys["oxygen"].pint.m})

    mod = sm.OLS(y, X)
    res = mod.fit()

    coefficients = res.params
    oxy_pred = X.dot(coefficients)

    papa_df_full.loc[mask, "predicted_oxygen"] = oxy_pred.astype("pint[µmol/m^3]")

    fits.update({float_id: {"coeffs": coefficients, "prediction": oxy_pred}})

print("fitted")

plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

plt.scatter(papa_df_full["depth"].pint.m, papa_df_full["oxygen"].pint.m)

colors = [CMAP(mth / (len(floats_ids) - 1)) for mth in range(0, len(floats_ids) + 1)]
for n, float_id in enumerate(floats_ids):
    mask = papa_df_full["float_id"] == float_id
    plt.plot(
        papa_df_full[mask]["depth"].pint.m,
        papa_df_full[mask]["predicted_oxygen"].pint.m,
        ls="-",
        c=colors[n],
    )

plt.show()

raise RuntimeError


def average_depth_dependence(df):
    z = np.asarray(df["depth"])
    args_depth = z[:, None] - depth_bins_list
    args_depth = np.maximum(args_depth, 0)

    coeff_keys_depth = sorted(
        [k for k in coefficients.keys() if not isinstance(k, str)]
    )
    coeff_vals_depth = np.array([coefficients[k] for k in coeff_keys_depth])

    coeff_other = [k for k in coefficients.items() if isinstance(k, str) and k]
    coeff_vals_depth = np.array([coefficients[k] for k in coeff_keys_depth])

    oxy = coefficients["intercept"] + args_depth @ coeff_vals_depth

    return oxy


papa_df_full["deviation_oxygen"] = papa_df_full["oxygen"] - average_depth_dependence(
    papa_df_full["depth"].pint.m
) * ureg("µmol/m^3")


plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

plt.scatter(papa_df_full["day_of_year"].pint.m, papa_df_full["deviation_oxygen"].pint.m)

plt.show()


papa_df_full["time"]

results = {}
for key, station_path in STATIONS.items():

    station = (pint_csv.pint_pandas_from_csv(station_path)).sort_values(by="depth")
    station["bin"] = DEPTH_BIN_SIZE * (
        (station["depth"] / DEPTH_BIN_SIZE).pint.m.round()
    )
    print(station.keys())
    raise RuntimeError

    average_station = pd.DataFrame()
    average_station = (
        station[["bin", "depth", "oxygen"]].groupby("bin", observed=False).agg("mean")
    )

    average_station["eddy_diffusivity"] = (
        eddy_surface * np.exp(-eddy_attenuation * average_station["depth"])
        + eddy_quiescent
    )

    z = 0.5 * (average_station["depth"].shift(1) + average_station["depth"])
    kappa = eddy_surface * np.exp(-eddy_attenuation * z) + eddy_quiescent

    dz = average_station["depth"].diff()
    doxy = average_station["oxygen"].diff()

    carbon_flux = -kappa * doxy / dz

    to_plot = pd.DataFrame()

    to_plot["depth"] = z
    to_plot["carbon_flux"] = carbon_flux
    to_plot = to_plot[to_plot["carbon_flux"].notna()]
    to_plot["carbon_flux"] = to_plot["carbon_flux"] - to_plot["carbon_flux"].iloc[0]

    lat = station["station_lat"].iloc[0]
    lon = station["station_lon"].iloc[0]

    df_long["bin"] = BIN_SIZE_TRAPS * (
        (df_long["depth"] / BIN_SIZE_TRAPS).pint.m.round()
    )
    df_long["carbon_flux_no_unit"] = df_long["carbon_flux"].pint.to("nmol/m^2/s").pint.m

    station_sediment = df_long[
        (df_long["Latitude"] < lat + 3)
        & (lat - 3 < df_long["Latitude"])
        & (lon - 3 < df_long["Longitude"])
        & (df_long["Longitude"] < lon + 3)
        # & (df_long["Reference"] != "Timothy et al. 2013, pers. comm.")
    ]

    station_average = (
        station_sediment.groupby("bin")[["depth", "carbon_flux"]].mean().reset_index()
    )

    station_error = (
        station_sediment.groupby("bin")["carbon_flux_no_unit"].sem().reset_index()
    )
    station_error["carbon_flux"] = station_error["carbon_flux_no_unit"].astype(
        "pint[nmol/m^2/s]"
    )

    results[key] = {
        "oxy": to_plot.copy(),
        "all_sed": station_sediment.copy(),
        "avg_sed": station_average.copy(),
        "err_sed": station_error.copy(),
    }

# =========================
# Make Plot
# =========================

n_stations = len(results.items())
fig, axes = plt.subplots(
    nrows=n_stations,
    figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
    sharex=True,
)

n = 0
for key, station in results.items():

    axes[n].scatter(
        station["oxy"]["depth"].pint.to("m").pint.m,
        station["oxy"]["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
        # label=f"long data",
        c="0.7",
        s=2,
    )

    axes[n].scatter(
        station["all_sed"]["depth"].pint.to("m").pint.m,
        station["all_sed"]["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
        # label=f"long data",
        alpha=0.1,
    )

    axes[n].errorbar(
        station["avg_sed"]["depth"].pint.to("m").pint.m,
        station["avg_sed"]["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
        yerr=station["err_sed"]["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
        label=f"long data",
        ls="",
    )

    if key == "papa":
        local = pint_csv.pint_pandas_from_csv(INPUT_FILE_SEDIMENT_PAPA)
        axes[n].scatter(
            local["depth"].pint.to("m").pint.m,
            local["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
            label=f"external experiments",
        )
    elif key == "papso":
        local = pint_csv.pint_pandas_from_csv(INPUT_FILE_SEDIMENT_PAPSO)
        local["carbon_flux"] = local["carbon_flux"] / MOLECULAR_WEIGHT
        axes[n].scatter(
            local["depth"].pint.to("m").pint.m,
            local["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
            label=f"external experiments",
        )

    axes[n].text(
        0.4,
        0.9,
        f"station {key}",
        ha="center",
        transform=axes[n].transAxes,
    )
    axes[n].set_ylabel(r"poc flux [nmol/$\textrm{m}^2$ s]")
    axes[n].set_xlim(0, 1100)
    axes[n].set_ylim(0, 50)
    axes[n].legend(loc="upper right")

    n += 1

axes[-1].set_xlabel("depth")
fig.subplots_adjust(hspace=0)

to_save = HERE / "analysis" / "old" / f"fluxes_all.pdf"

plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

# plt.show()
