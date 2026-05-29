import pint_csv
from pathlib import Path
import json
import pint
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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
BIN_SIZE = 50

# =========================
# Figure settings
# =========================

FIGURE_WIDTH = 6
FIGURE_HEIGHT = 10

plt.style.use(STYLE_FILE)

# =========================
# Physical quantities
# =========================

ureg = pint.get_application_registry()

with open(INPUT_FILE_CONSTANTS, "r") as file:
    PHYSICAL_QUANTITIES = json.load(file)


def from_constants(name):
    return PHYSICAL_QUANTITIES[name]["value"]


MOLECULAR_WEIGHT = 12 * ureg("g/mol")
eddy_surface = 0 * ureg("m^2/s")  # from_constants("eddy_surface")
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
# Select stations
# =========================

results = {}
for key, station_path in STATIONS.items():

    station = (pint_csv.pint_pandas_from_csv(station_path)).sort_values(by="depth")

    lat = station["station_lat"].iloc[0]
    lon = station["station_lon"].iloc[0]

    df_long["bin"] = BIN_SIZE * ((df_long["depth"] / BIN_SIZE).pint.m.round())
    df_long["carbon_flux_no_unit"] = df_long["carbon_flux"].pint.to("nmol/m^2/s").pint.m

    station_sediment = df_long[
        (df_long["Latitude"] < lat + 3)
        & (lat - 3 < df_long["Latitude"])
        & (lon - 3 < df_long["Longitude"])
        & (df_long["Longitude"] < lat - 3)
        # & (df_long["Reference"] != "Timothy et al. 2013, pers. comm.")
    ]

    station_average = (
        station_sediment.groupby("bin")[["depth", "carbon_flux"]].mean().reset_index()
    )

    station_error = (
        station_sediment.groupby("bin")["carbon_flux_no_unit"].sem().reset_index()
    )
    station_error["carbon_flux"] = station_error["carbon_flux_no_unit"].astype("pint[nmol/m^2/s]")

    results[key] = {
        "all": station_sediment.copy(),
        "avg": station_average.copy(),
        "err": station_error.copy(),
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
        station["all"]["depth"].pint.to("m").pint.m,
        station["all"]["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
        # label=f"long data",
        alpha=0.1,
    )

    axes[n].errorbar(
        station["avg"]["depth"].pint.to("m").pint.m,
        station["avg"]["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
        yerr=station["err"]["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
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
    axes[n].set_ylim(0, 105)
    axes[n].legend(loc="upper right")

    n += 1

axes[-1].set_xlabel("depth")
fig.subplots_adjust(hspace=0)

to_save = OUTPUT_FILE_LOC / f"sediment_traps_station.pdf"

plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

# plt.show()
