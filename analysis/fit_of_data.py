import os

import pint_csv
from pathlib import Path
import json
import pint
import pandas as pd
from pandarallel import pandarallel

import numpy as np

import statsmodels.api as sm

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cmocean

import random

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
DEPTH_BIN_SIZE_SHALLOW = 50
DEPTH_BIN_SIZE_DEEP = 100
DEPTH_BIN_TYPE_SWITH = 900

TIME_BIN_SIZE = 30
BIN_SIZE_TRAPS = 50

# pandarallel.initialize(os.cpu_count() - 1)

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

papa_df_full_shallow = papa_df_full["depth"][
    papa_df_full["depth"].pint.m <= DEPTH_BIN_TYPE_SWITH
]
papa_df_full_deep = papa_df_full["depth"][
    papa_df_full["depth"].pint.m > DEPTH_BIN_TYPE_SWITH
]

papa_df_full_shallow_bins = DEPTH_BIN_SIZE_SHALLOW * (
    (papa_df_full_shallow / DEPTH_BIN_SIZE_SHALLOW).pint.m.round()
)
papa_df_full_deep_bins = DEPTH_BIN_SIZE_DEEP * (
    (papa_df_full_deep / DEPTH_BIN_SIZE_DEEP).pint.m.round()
)
depth_bins_list = sorted(papa_df_full_shallow_bins.unique()) + sorted(
    papa_df_full_deep_bins.unique()
)
# depth_bins_list = depth_bins_list[:-1]

max_depth = np.max(papa_df_full["depth"].pint.m)

floats_ids = papa_df_full["float_id"].unique()

papa_df_full["date"] = pd.to_datetime(papa_df_full["date"])
papa_df_full["day_from_start"] = (
    papa_df_full["date"] - papa_df_full["date"].min()
).dt.days.astype("pint[day]")

papa_df_full["day_of_year"] = papa_df_full["date"].dt.dayofyear.astype("pint[day]")


def create_X_matrix_rows(row):
    "TODO do this but vectorized"

    new_row = {}

    new_row["intercept"] = 1.0

    new_row["intercept_cos"] = np.cos(
        (2 * np.pi / 365) * row["day_of_year"] * ureg("1/day")
    ).m
    new_row["intercept_sin"] = np.sin(
        (2 * np.pi / 365) * row["day_of_year"] * ureg("1/day")
    ).m

    coeffs_depth = row["depth"].m - depth_bins_list
    coeffs_depth = np.maximum(coeffs_depth, 0) / max_depth
    new_row.update({f"depth_coeff_{n}": coef for n, coef in enumerate(coeffs_depth)})

    coeffs_depth_cos = np.cos((2 * np.pi / 365) * row["day_of_year"].m) * coeffs_depth
    new_row.update(
        {f"depth_coeff_cos_{n}": coef for n, coef in enumerate(coeffs_depth_cos)}
    )

    coeffs_depth_sin = np.sin((2 * np.pi / 365) * row["day_of_year"].m) * coeffs_depth
    new_row.update(
        {f"depth_coeff_sin_{n}": coef for n, coef in enumerate(coeffs_depth_sin)}
    )

    return pd.Series(new_row)


def create_X_matrix(
    df_station, adjust_seazonality=True, adjust_float_id=True, adjust_horizontal=True
):

    X_matrix = pd.DataFrame()

    # ===========================
    # fit a curve for depth
    # ===========================

    depth_dict = {"intercept": np.ones_like(df_station["depth"].pint.m)}

    for n, depth_bin in enumerate(depth_bins_list[:-1]):
        depth_dict[f"depth_coeff_{n}"] = df_station["depth"].pint.m - depth_bin
        depth_dict[f"depth_coeff_{n}"] = np.maximum(depth_dict[f"depth_coeff_{n}"], 0)
        depth_dict[f"depth_coeff_{n}"] = (
            np.minimum(
                depth_dict[f"depth_coeff_{n}"], depth_bins_list[n + 1] - depth_bin
            )
            / DEPTH_BIN_SIZE_DEEP
        )

    X_matrix = pd.DataFrame(depth_dict)

    # ===========================
    # adjust for seazonality
    # ===========================

    if adjust_seazonality:

        sin_dict = {
            "intercept_sin": np.sin(
                (2 * np.pi / 365) * df_station["day_of_year"].pint.m
            )
        }
        cos_dict = {
            "intercept_cos": np.cos(
                (2 * np.pi / 365) * df_station["day_of_year"].pint.m
            )
        }

        for n in range(len(depth_bins_list) - 1):
            cos_dict[f"depth_coeff_cos_{n}"] = (
                cos_dict["intercept_cos"] * depth_dict[f"depth_coeff_{n}"]
            )

            sin_dict[f"depth_coeff_sin_{n}"] = (
                sin_dict["intercept_sin"] * depth_dict[f"depth_coeff_{n}"]
            )

        X_matrix = pd.concat(
            [
                X_matrix,
                pd.DataFrame(cos_dict),
                pd.DataFrame(sin_dict),
            ],
            axis=1,
        )
    # ===========================
    # adjust for float id
    # ===========================

    if adjust_float_id:
        float_df = pd.get_dummies(df_station["float_id"]) * 1.0

        X_matrix = pd.concat(
            [X_matrix, float_df],
            axis=1,
        )

    # ===========================
    # adjust for northing/southing
    # ===========================

    if adjust_horizontal:

        horizontal_dict = {
            "intercept_north": df_station["norhtings_wrt_station"].pint.m,
            "intercept_east": df_station["eastings_wrt_station"].pint.m,
        }

        for n in range(len(depth_bins_list) - 1):
            horizontal_dict[f"depth_coeff_north_{n}"] = (
                horizontal_dict["intercept_north"] * depth_dict[f"depth_coeff_{n}"]
            )
            
        for n in range(len(depth_bins_list) - 1):
            horizontal_dict[f"depth_coeff_east_{n}"] = (
                horizontal_dict["intercept_east"] * depth_dict[f"depth_coeff_{n}"]
            )

        X_matrix = pd.concat(
            [
                X_matrix,
                pd.DataFrame(horizontal_dict),
            ],
            axis=1,
        )

    return X_matrix


# X = papa_df_full.parallel_apply(create_X_matrix, axis=1)
X = create_X_matrix(papa_df_full)

print("X made")
y = pd.DataFrame({"oxygen": np.log(papa_df_full["oxygen"].pint.m)})

model = sm.OLS(y, X).fit()

papa_df_full["fitted_oxygen"] = model.get_prediction(X).summary_frame()["mean"]

print(model.summary())

zargs = np.linspace(0, 2000, 1500)
targs = np.linspace(0, 365, 365)


def get_depth_series(t):
    df_plot_avg_time = pd.DataFrame()

    for n, depth_bin in enumerate(depth_bins_list[:-1]):
        df_plot_avg_time[f"depth_coeff_{n}"] = zargs - depth_bin
        df_plot_avg_time[f"depth_coeff_{n}"] = np.maximum(
            df_plot_avg_time[f"depth_coeff_{n}"], 0
        )
        df_plot_avg_time[f"depth_coeff_{n}"] = (
            np.minimum(
                df_plot_avg_time[f"depth_coeff_{n}"], depth_bins_list[n + 1] - depth_bin
            )
        ) / DEPTH_BIN_SIZE_DEEP

    df_plot_avg_time["intercept_sin"] = np.sin((2 * np.pi / 365) * t)
    df_plot_avg_time["intercept_cos"] = np.cos((2 * np.pi / 365) * t)
    df_plot_avg_time["intercept"] = 1.0

    cos_dict = {
        f"depth_coeff_cos_{n}": (
            df_plot_avg_time["intercept_cos"] * df_plot_avg_time[f"depth_coeff_{n}"]
        )
        for n in range(len(depth_bins_list) - 1)
    }
    sin_dict = {
        f"depth_coeff_sin_{n}": (
            df_plot_avg_time["intercept_sin"] * df_plot_avg_time[f"depth_coeff_{n}"]
        )
        for n in range(len(depth_bins_list) - 1)
    }

    float_dict = {
        float_id: X[float_id].mean() * df_plot_avg_time["intercept"]
        for float_id in floats_ids
    }

    horizontal_dict = {
        "norhtings_wrt_station": df_plot_avg_time["intercept"] * 0,
        "eastings_wrt_station": df_plot_avg_time["intercept"] * 0,
    }

    for n in range(len(depth_bins_list) - 1):
        horizontal_dict[f"depth_coeff_north_{n}"] = (
            horizontal_dict["intercept_north"] * df_plot_avg_time[f"depth_coeff_{n}"]
        )

        horizontal_dict[f"depth_coeff_east_{n}"] = (
            horizontal_dict["intercept_east"] * df_plot_avg_time[f"depth_coeff_{n}"]
        )

    df_plot_avg_time = pd.concat(
        [
            df_plot_avg_time,
            pd.DataFrame(cos_dict),
            pd.DataFrame(sin_dict),
            pd.DataFrame(float_dict),
            pd.DataFrame(horizontal_dict),
        ],
        axis=1,
    )

    return model.get_prediction(df_plot_avg_time[X.columns]).summary_frame()


def get_days_series(z):
    df_plot_avg_time = pd.DataFrame()

    for n, depth_bin in enumerate(depth_bins_list):
        df_plot_avg_time[f"depth_coeff_{n}"] = z * np.ones_like(targs) - depth_bin
        df_plot_avg_time[f"depth_coeff_{n}"] = np.maximum(
            df_plot_avg_time[f"depth_coeff_{n}"], 0
        )
        df_plot_avg_time[f"depth_coeff_{n}"] = (
            np.minimum(
                df_plot_avg_time[f"depth_coeff_{n}"], depth_bins_list[n + 1] - depth_bin
            )
        ) / DEPTH_BIN_SIZE_DEEP
    df_plot_avg_time["intercept_sin"] = np.sin((2 * np.pi / 365) * targs)
    df_plot_avg_time["intercept_cos"] = np.cos((2 * np.pi / 365) * targs)
    df_plot_avg_time["intercept"] = 1.0

    cos_dict = {
        f"depth_coeff_cos_{n}": (
            df_plot_avg_time["intercept_cos"] * df_plot_avg_time[f"depth_coeff_{n}"]
        )
        for n in range(len(depth_bins_list) - 1)
    }
    sin_dict = {
        f"depth_coeff_sin_{n}": (
            df_plot_avg_time["intercept_sin"] * df_plot_avg_time[f"depth_coeff_{n}"]
        )
        for n in range(len(depth_bins_list) - 1)
    }

    float_dict = {
        float_id: X[float_id].mean() * df_plot_avg_time["intercept"]
        for float_id in floats_ids
    }

    horizontal_dict = {
        "norhtings_wrt_station": df_plot_avg_time["intercept"] * 0,
        "eastings_wrt_station": df_plot_avg_time["intercept"] * 0,
    }

    for n in range(len(depth_bins_list) - 1):
        horizontal_dict[f"depth_coeff_north_{n}"] = (
            horizontal_dict["intercept_north"] * df_plot_avg_time[f"depth_coeff_{n}"]
        )

        horizontal_dict[f"depth_coeff_east_{n}"] = (
            horizontal_dict["intercept_east"] * df_plot_avg_time[f"depth_coeff_{n}"]
        )

    df_plot_avg_time = pd.concat(
        [
            df_plot_avg_time,
            pd.DataFrame(cos_dict),
            pd.DataFrame(sin_dict),
            pd.DataFrame(float_dict),
            pd.DataFrame(horizontal_dict),
        ],
        axis=1,
    )

    return model.get_prediction(df_plot_avg_time[X.columns]).summary_frame()


def get_seasonality():
    cos_amplitude = (
        get_depth_series(0)["mean"] - get_depth_series(365 / 2)["mean"]
    ) / 2
    cos_amplitude_sem = (
        np.sqrt(
            get_depth_series(0)["mean_se"] ** 2
            + get_depth_series(365 / 2)["mean_se"] ** 2
        )
        / 2
    )
    sin_amplitude = (
        get_depth_series(365 / 4)["mean"] - get_depth_series(365 * (3 / 4))["mean"]
    ) / 2
    sin_amplitude_sem = (
        np.sqrt(
            get_depth_series(365 / 4)["mean_se"] ** 2
            + get_depth_series(365 * (3 / 4))["mean_se"] ** 2
        )
        / 2
    )

    total_amplitude = np.sqrt(cos_amplitude**2 + sin_amplitude**2)
    total_amplitude_sem = (
        np.sqrt(
            (cos_amplitude * cos_amplitude_sem) ** 2
            + (sin_amplitude * sin_amplitude_sem) ** 2
        )
        / total_amplitude
    )

    return (
        cos_amplitude,
        cos_amplitude_sem,
        sin_amplitude,
        sin_amplitude_sem,
        total_amplitude,
        total_amplitude_sem,
    )


def make_seazonal_plot():
    (
        cos_amplitude,
        cos_amplitude_sem,
        sin_amplitude,
        sin_amplitude_sem,
        total_amplitude,
        total_amplitude_sem,
    ) = get_seasonality()

    plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    plt.plot(
        zargs, cos_amplitude, ls="-", label="cos amplitude", marker="None", c=TABLEAU[0]
    )

    plt.plot(
        zargs,
        cos_amplitude - cos_amplitude_sem,
        ls="--",
        marker="None",
        label=f"error of cos amplitude",
        c=TABLEAU[0],
    )

    plt.plot(
        zargs,
        cos_amplitude + cos_amplitude_sem,
        ls="--",
        marker="None",
        c=TABLEAU[0],
    )

    plt.plot(
        zargs,
        sin_amplitude,
        ls="-",
        label="sin amplitude",
        marker="None",
        c=TABLEAU[1],
    )

    plt.plot(
        zargs,
        sin_amplitude - sin_amplitude_sem,
        ls="--",
        marker="None",
        label=f"error of sin amplitude",
        c=TABLEAU[1],
    )

    plt.plot(
        zargs,
        sin_amplitude + sin_amplitude_sem,
        ls="--",
        marker="None",
        c=TABLEAU[1],
    )

    plt.xlabel("depth")
    plt.ylabel("log(oxygen)")

    plt.legend(loc=(0.7, 0.8))

    to_save = HERE / "analysis" / "old" / f"cos_sin.pdf"
    plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

    plt.show()

    return None


def make_depth_dependence():
    plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    plt.scatter(
        papa_df_full["depth"].pint.m,
        np.log(papa_df_full["oxygen"].pint.m),
        c=TABLEAU[0],
        rasterized=True,
    )

    for n, t in enumerate([0, 365 / 4, 365 / 2, 365 * (3 / 4)]):
        df_plot_avg_time_prediction = get_depth_series(t)
        plt.plot(
            zargs,
            df_plot_avg_time_prediction["mean"],
            ls="-",
            lw=3,
            label=f"mean for t = {t} days",
            c=TABLEAU[n + 1],
            marker="None",
        )

        plt.plot(
            zargs,
            df_plot_avg_time_prediction["mean_ci_lower"],
            ls="--",
            marker="None",
            label=f"mean_ci_lower, t = {t} days",
            c=TABLEAU[n + 1],
        )

        plt.plot(
            zargs,
            df_plot_avg_time_prediction["mean_ci_upper"],
            ls="--",
            marker="None",
            label=f"mean_ci_upper, t = {t} days",
            c=TABLEAU[n + 1],
        )

    plt.xlabel("depth")
    plt.ylabel(r"$\log$(oxygen)")

    plt.legend(loc=(0.28, 0.72), ncol=2)

    to_save = HERE / "analysis" / "old" / f"oxy_good_fit.pdf"

    plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

    plt.show()

    return None


def make_horizontal_dependence():
    plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    plt.scatter(
        papa_df_full["eastings_wrt_station"].pint.m,
        np.log(papa_df_full["oxygen"].pint.m),
        c=TABLEAU[0],
        rasterized=True,
    )

    for n, t in enumerate([0, 365 / 4, 365 / 2, 365 * (3 / 4)]):
        df_plot_avg_time_prediction = get_depth_series(t)
        plt.plot(
            zargs,
            df_plot_avg_time_prediction["mean"],
            ls="-",
            lw=3,
            label=f"mean for t = {t} days",
            c=TABLEAU[n + 1],
            marker="None",
        )

        plt.plot(
            zargs,
            df_plot_avg_time_prediction["mean_ci_lower"],
            ls="--",
            marker="None",
            label=f"mean_ci_lower, t = {t} days",
            c=TABLEAU[n + 1],
        )

        plt.plot(
            zargs,
            df_plot_avg_time_prediction["mean_ci_upper"],
            ls="--",
            marker="None",
            label=f"mean_ci_upper, t = {t} days",
            c=TABLEAU[n + 1],
        )

    plt.xlabel("depth")
    plt.ylabel(r"$\log$(oxygen)")

    plt.legend(loc=(0.28, 0.72), ncol=2)

    to_save = HERE / "analysis" / "old" / f"oxy_good_fit.pdf"

    plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

    plt.show()

get_depth_series(0)

raise RuntimeError

# plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

# mask = (750 < papa_df_full["depth"].pint.m) & (papa_df_full["depth"].pint.m < 850)

# plt.scatter(
#     papa_df_full[mask]["day_of_year"].pint.m,
#     np.log(papa_df_full[mask]["oxygen"].pint.m),
#     c=TABLEAU[0],
#     rasterized=True,
# )

# df_plot_avg_time_prediction = get_days_series(800)
# plt.plot(
#     targs,
#     df_plot_avg_time_prediction["mean"],
#     ls="-",
#     lw=3,
#     label=f"mean",
#     c=TABLEAU[1],
#     marker="None",
# )

# plt.plot(
#     targs,
#     df_plot_avg_time_prediction["mean_ci_lower"],
#     ls="--",
#     marker="None",
#     label=f"mean_ci_lower",
#     c=TABLEAU[1],
# )

# plt.plot(
#     targs,
#     df_plot_avg_time_prediction["mean_ci_upper"],
#     ls="--",
#     marker="None",
#     label=f"mean_ci_upper",
#     c=TABLEAU[1],
# )

# plt.show()

# raise RuntimeError

# df_plot_avg_time_prediction = get_depth_series(
#     papa_df_full["day_of_year"].pint.m.mean()
# )

plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

plt.scatter(papa_df_full["depth"].pint.m, papa_df_full["oxygen"].pint.m)

plt.plot(
    zargs,
    df_plot_avg_time_prediction["mean"],
    ls="-",
    label="mean",
)

plt.plot(
    zargs,
    df_plot_avg_time_prediction["mean_ci_lower"],
    ls="-",
    marker="None",
    label="mean_ci_lower",
)

plt.plot(
    zargs,
    df_plot_avg_time_prediction["mean_ci_upper"],
    ls="-",
    marker="None",
    label="mean_ci_upper",
)

plt.xlabel("depth")
plt.ylabel("oxygen")

plt.legend(loc=(0.8, 0.8))

plt.show()


colors = [CMAP(mth / (len(floats_ids) - 1)) for mth in range(0, len(floats_ids) + 1)]
for n, float_id in enumerate(floats_ids):
    mask = papa_df_full["float_id"] == float_id
    plt.plot(
        papa_df_full[mask]["day_of_year"].pint.m,
        papa_df_full[mask]["predicted_oxygen"].pint.m,
        ls="-",
        c=colors[n],
        marker="None",
    )

fits = {}
for float_id in floats_ids:
    mask = papa_df_full["float_id"] == float_id
    to_analys = papa_df_full[mask]

    X = to_analys.parallel_apply(create_X_matrix, axis=1)
    y = pd.DataFrame({"oxygen": to_analys["oxygen"].pint.m})

    mod = sm.OLS(y, X)
    results = mod.fit()

    coefficients = results.params
    oxy_pred = X.dot(coefficients)

    papa_df_full.loc[mask, "predicted_oxygen"] = oxy_pred.astype("pint[µmol/m^3]")

    fits.update({float_id: {"coeffs": coefficients, "prediction": oxy_pred}})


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
