import _pint_csv as _pint_csv
from pathlib import Path
import json
import pint
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# --- generate paths ---
HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_POC = HERE / "data" / "poc_fluxes.csv"

CARBON_FLUX_PATH = HERE / "analysis" / "results" / "carbon_flux_argo.csv"

INPUT_FILE_CONSTANTS = HERE / "physical_values.json"
STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

OUTPUT_FILE_LOC = HERE / "graphics"

# --- physical quantities
ureg = pint.get_application_registry()

with open(INPUT_FILE_CONSTANTS, "r") as file:
    PHYSICAL_QUANTITIES = json.load(file)


def from_constants(name):
    return PHYSICAL_QUANTITIES[name]["value"]


MOLECULAR_WEIGHT = 12 * ureg("g/mol")


def mol_to_g(mol_flux):
    return mol_flux * 12


def g_to_mol(g_flux):
    return g_flux / 12


# --- import model results ---
oxygen_estimated = _pint_csv.pint_pandas_from_csv(CARBON_FLUX_PATH)

# --- import data ---
poc_flux_measurements = _pint_csv.pint_pandas_from_csv(INPUT_FILE_POC)

poc_flux_measurements["date_str"] = poc_flux_measurements["date"]
poc_flux_measurements["date"] = pd.to_datetime(
    poc_flux_measurements["date"], format="ISO8601"
)
poc_flux_measurements["year"] = poc_flux_measurements["date"].dt.year
poc_flux_measurements["measurement_author"] = (
    poc_flux_measurements["measurement_author"]
    .str.replace(r"\s*\(?\d{4}\)?", "", regex=True)
    .str.strip()
)

depth_bins = np.linspace(0, 1200, 10)
year_bins = [1980, 2000, 2010, 2020]
carbon_flux_unit = "mmol/d/m^2"
depth_unit = "m"

(
    poc_flux_measurements["depth_no_units"],
    poc_flux_measurements["carbon_flux_no_units"],
) = (
    poc_flux_measurements["depth"].pint.to(depth_unit).pint.m,
    poc_flux_measurements["carbon_flux"].pint.to(carbon_flux_unit).pint.m,
)
poc_flux_measurements["log_carbon_flux"] = np.log(
    poc_flux_measurements["carbon_flux_no_units"]
)

poc_flux_measurements["year_bins"] = pd.cut(poc_flux_measurements["year"], year_bins)
poc_flux_measurements["depth_bins"] = pd.cut(
    poc_flux_measurements["depth"].pint.m, depth_bins
)
mean_df = (
    poc_flux_measurements[
        [
            "depth",
            "carbon_flux",
            "log_carbon_flux",
            "year_bins",
            "depth_bins",
        ]
    ]
    .groupby(["depth_bins", "year_bins"], observed=False)
    .mean()
    .reset_index()
)
std_df = (
    poc_flux_measurements[
        [
            "depth_no_units",
            "carbon_flux_no_units",
            "log_carbon_flux",
            "year_bins",
            "depth_bins",
        ]
    ]
    .groupby(
        ["depth_bins", "year_bins"],
        observed=False,
    )
    .sem()
    .reset_index()
)
mean_df["carbon_flux_from_log"] = np.exp(mean_df["log_carbon_flux"]).astype(
    f"pint[{carbon_flux_unit}]"
)
mean_df["depth_se"] = std_df["depth_no_units"].astype(f"pint[{depth_unit}]")
mean_df["log_carbon_flux_se"] = std_df["log_carbon_flux"]

year_split = {}
for key, value in mean_df.groupby("year_bins", observed=True):
    value.copy()
    value["log_TE"] = value["log_carbon_flux"] - value["log_carbon_flux"].iloc[0]
    value["log_TE_se"] = np.sqrt(
        mean_df["log_carbon_flux_se"] ** 2 + mean_df["log_carbon_flux_se"].iloc[0] ** 2
    )
    value["TE"] = np.exp(value["log_TE"])
    value["TE_up"] = np.exp(value["log_TE"] + value["log_TE_se"])
    value["TE_low"] = np.exp(value["log_TE"] - value["log_TE_se"])
    year_split[str(key)] = value

# --- prepare style ---
FIGURE_WIDTH = 7 * (1.15)
FIGURE_HEIGHT = 2.5 * (1.15)

STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

TABLEAU = list(mcolors.TABLEAU_COLORS)

plt.style.use(STYLE_FILE)

# --- make plot ---
fig = plt.figure(
    figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
    # constrained_layout=True,
)

# ------------- linear axis plot ---------------
oxy = plt.errorbar(
    oxygen_estimated["depth"].pint.to("m").pint.m,
    oxygen_estimated["transfer_efficiency"].pint.m,
    yerr=oxygen_estimated["transfer_efficiency_se"].pint.m,
    ls="",
    lw=1,
    c="#444",
    zorder=1,
    capsize=2.5,
    marker="o",
    markeredgecolor="k",
    markerfacecolor="k",
    ecolor="k",
    elinewidth=1,
    # label="oxygen method predictions",
)

oxy = plt.plot(
    oxygen_estimated["depth"].pint.to("m").pint.m,
    oxygen_estimated["transfer_efficiency"].pint.m,
    # ls="",
    lw=1,
    c="#777",
    zorder=0,
    # label="oxygen method predictions",
)

oxy = plt.errorbar(
    [-20],
    [1],
    yerr=[1],
    lw=1,
    c="#777",
    zorder=1,
    capsize=2.5,
    marker="o",
    markeredgecolor="k",
    markerfacecolor="k",
    ecolor="k",
    elinewidth=1,
    label="oxygen method predictions",
)
# plt.plot(
#     oxygen_estimated["depth"].pint.to("m").pint.m,
#     oxygen_estimated["carbon_flux_up"].pint.to("mmol/m^2/day").pint.m,
#     ls="--",
#     lw=1,
#     c="k",
#     zorder=1,
# )
# plt.plot(
#     oxygen_estimated["depth"].pint.to("m").pint.m,
#     oxygen_estimated["carbon_flux_low"].pint.to("mmol/m^2/day").pint.m,
#     ls="--",
#     lw=1,
#     c="k",
#     zorder=1,
# )
# fill = plt.fill_between(
#     oxygen_estimated["depth"].pint.to("m").pint.m,
#     oxygen_estimated["carbon_flux_low"].pint.to("mmol/m^2/day").pint.m,
#     oxygen_estimated["carbon_flux_up"].pint.to("mmol/m^2/day").pint.m,
#     color="#bbbbbb44",
#     label="uncertainty of eddy diffusion",
#     zorder=1,
# )

n = 0
for year_bin, poc in year_split.items():
    label = year_bin.replace("(", "").replace("]", "").replace(", ", " - ")
    yerr = np.array(
            [
                poc["TE"] - poc["TE_low"],
                poc["TE_up"] - poc["TE"],
            ]
        )
    yerr[0, 0] = 0
    yerr[1, 0] = 0
    plt.errorbar(
        poc["depth"].pint.to("m").pint.m,
        poc["TE"],
        xerr=poc["depth_se"].pint.to("m").pint.m,
        yerr=yerr,
        c=TABLEAU[n],
        zorder=0,
        ls="",
        label="years " + label,
        capsize=2.5,
        elinewidth=1,
        marker="o",
        markersize=5,
        markeredgecolor="k",
    )
    n += 1

# ------------- legends and labels ---------------
plt.ylabel(r"transfer efficiency")
plt.ylim(0, 1.1)
plt.legend(loc=(0.618, 0.6), labelspacing=0.5)

plt.xlim(0, 1100)
plt.xlabel(r"depth [m]")

# ------------- save ---------------
to_save = OUTPUT_FILE_LOC / f"transfer_efficiency.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

# plt.show()
