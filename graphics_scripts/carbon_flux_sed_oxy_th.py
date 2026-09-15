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

# --- import data ---
oxygen_estimated = _pint_csv.pint_pandas_from_csv(CARBON_FLUX_PATH)

poc_flux_measurements = _pint_csv.pint_pandas_from_csv(INPUT_FILE_POC)

poc_flux_measurements["date_str"] = poc_flux_measurements["date"]
poc_flux_measurements["date"] = pd.to_datetime(
    poc_flux_measurements["date"], format="ISO8601"
)
poc_flux_measurements["year"] = poc_flux_measurements["date"].dt.year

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

poc_flux_measurements["year_bins"] = pd.cut(poc_flux_measurements["year"], year_bins)
poc_flux_measurements["depth_bins"] = pd.cut(
    poc_flux_measurements["depth"].pint.m, depth_bins
)
mean_df = (
    poc_flux_measurements[["depth", "carbon_flux", "year_bins", "depth_bins"]]
    .groupby(["depth_bins", "year_bins"], observed=False)
    .mean()
    .reset_index()
)
std_df = (
    poc_flux_measurements[
        ["depth_no_units", "carbon_flux_no_units", "year_bins", "depth_bins"]
    ]
    .groupby(["depth_bins", "year_bins"], observed=False)
    .std()
    .reset_index()
)
std_df["depth"] = std_df["depth_no_units"].astype(f"pint[{depth_unit}]")
std_df["carbon_flux"] = std_df["carbon_flux_no_units"].astype(
    f"pint[{carbon_flux_unit}]"
)

year_split = {
    str(key): value for key, value in mean_df.groupby("year_bins", observed=True)
}
year_split_std = {
    str(key): value for key, value in std_df.groupby("year_bins", observed=True)
}

# --- prepare style ---
FIGURE_WIDTH = 6
FIGURE_HEIGHT = 10

STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

TABLEAU = list(mcolors.TABLEAU_COLORS)

FIGURE_WIDTH = 10
FIGURE_HEIGHT = 6

plt.style.use(STYLE_FILE)

# --- make plot ---
fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

plt.errorbar(
    oxygen_estimated["depth"].pint.to("m").pint.m,
    oxygen_estimated["carbon_flux"].pint.to("mmol/m^2/day").pint.m,
    yerr=oxygen_estimated["carbon_flux_se"].pint.to("mmol/m^2/day").pint.m,
    ls="--",
    lw=1,
    c="k",
    zorder=1,
    capsize=5,
    marker="o",
    markeredgecolor="k",
    label="oxygen method predictions",
)

n = 0
for year_bin, poc in year_split.items():
    label = year_bin.replace("(", "").replace("]", "").replace(", ", " - ")
    plt.errorbar(
        poc["depth"].pint.to("m").pint.m + 5 * n,
        poc["carbon_flux"].pint.to("mmol/m^2/day").pint.m,
        xerr=year_split_std[year_bin]["depth"].pint.to("m").pint.m,
        yerr=year_split_std[year_bin]["carbon_flux"].pint.to("mmol/m^2/day").pint.m,
        c=TABLEAU[n],
        label="years " + label,
        zorder=0,
        ls="",
        # lw=1,
        capsize=5,
        marker="o",
        markeredgecolor="k",
    )
    n += 1

plt.ylabel(r"poc flux [mmol/$\textrm{m}^2$ day]")
plt.xlim(0, 1100)
plt.ylim(0, 4.3)
# plt.yscale("log")
plt.legend(loc="upper right", labelspacing = 0.4)
plt.xlabel("depth [m]")

to_save = OUTPUT_FILE_LOC / f"carbon_flux.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

plt.close()

fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

plt.errorbar(
    oxygen_estimated["depth"].pint.to("m").pint.m,
    oxygen_estimated["carbon_flux"].pint.to("mmol/m^2/day").pint.m,
    yerr=oxygen_estimated["carbon_flux_se"].pint.to("mmol/m^2/day").pint.m,
    ls="--",
    lw=1,
    c="k",
    zorder=1,
    capsize=5,
    marker="o",
    markeredgecolor="k",
    label="oxygen method predictions",
)

n = 0
for year_bin, poc in year_split.items():
    label = year_bin.replace("(", "").replace("]", "").replace(", ", " - ")
    plt.errorbar(
        poc["depth"].pint.to("m").pint.m + 5 * n,
        poc["carbon_flux"].pint.to("mmol/m^2/day").pint.m,
        xerr=year_split_std[year_bin]["depth"].pint.to("m").pint.m,
        yerr=year_split_std[year_bin]["carbon_flux"].pint.to("mmol/m^2/day").pint.m,
        c=TABLEAU[n],
        label="years " + label,
        zorder=0,
        ls="",
        # lw=1,
        capsize=5,
        marker="o",
        markeredgecolor="k",
    )
    n += 1

plt.ylabel(r"poc flux [mmol/$\textrm{m}^2$ day]")
plt.xlim(0, 1100)
plt.ylim(0, 10)
# plt.yscale("log")
plt.legend(loc="upper right", labelspacing = 0.4)
plt.xlabel("depth [m]")

to_save = OUTPUT_FILE_LOC / f"carbon_flux_big_yrange.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

# plt.show()


# plt.scatter(
#     carbon_flux["depth"].pint.to("m").pint.m,
#     carbon_flux["carbon_flux"].pint.to("mmol/m^2/day").pint.m,
#     c=TABLEAU[2],
#     zorder=4,
#     # s=4,
# )

# plt.errorbar(
#     sediment_estapa["depth"].pint.to("m").pint.m,
#     sediment_estapa["carbon_flux"].pint.to("mmol/m^2/day").pint.m,
#     yerr=sediment_estapa["carbon_flux_se"].pint.to("mmol/m^2/day").pint.m,
#     ls="",
#     c=TABLEAU[1],
#     capsize=5,
#     zorder=2,
#     marker="o",
#     markeredgecolor="k",
#     label="Estapa et. al. (2021), sediment traps",
# )

# plt.errorbar(
#     sediment_wong["depth"].pint.to("m").pint.m,
#     sediment_wong["carbon_flux"].pint.to("mmol/m^2/day").pint.m,
#     yerr=sediment_wong["carbon_flux_se"].pint.to("mmol/m^2/day").pint.m,
#     ls="",
#     c=TABLEAU[2],
#     capsize=2,
#     capthick=0.1,
#     elinewidth=1,
#     markersize=3,
#     zorder=1,
#     marker="o",
#     markeredgecolor="k",
#     label="Wong et. al. (1999), sediment traps",
# )

# plt.scatter(
#     poc_flux_measurements[poc_flux_measurements["month"] == 6]["depth"]
#     .pint.to("m")
#     .pint.m,
#     poc_flux_measurements[poc_flux_measurements["month"] == 6]["carbon_flux"]
#     .pint.to("mmol/m^2/day")
#     .pint.m,
#     c=TABLEAU[0],
#     edgecolors="none",
#     s=10,
#     alpha=0.5,
#     label="june",
#     zorder=0,
# )

# plt.scatter(
#     poc_flux_measurements[poc_flux_measurements["month"] == 2]["depth"]
#     .pint.to("m")
#     .pint.m+10,
#     poc_flux_measurements[poc_flux_measurements["month"] == 2]["carbon_flux"]
#     .pint.to("mmol/m^2/day")
#     .pint.m,
#     c=TABLEAU[1],
#     edgecolors="none",
#     s=10,
#     alpha=0.5,
#     label="january",
#     zorder=0,
# )

# plt.scatter(
#     thorium["depth"].pint.to("m").pint.m,
#     thorium["carbon_flux"].pint.to("mmol/m^2/day").pint.m,
#     c=TABLEAU[4],
#     edgecolors="k",
#     s=20,
#     label="thorium method, Buesseler et. al. (2020)",
#     zorder=0,
# )