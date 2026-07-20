import pint_csv
from pathlib import Path
import json
import pint
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# --- generate paths ---
HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_SEDIMENT_PAPA = HERE / "data" / "poc_flux_estapa_2020.csv"
INPUT_FILE_SEDIMENT_LONG = HERE / "raw_data" / "poc_flux_long.csv"
INPUT_FILE_SEDIMENT_WONG = HERE / "data" / "poc_flux_wong_1999.csv"
INPUT_FILE_THORIUM_EXPORTS = HERE / "data" / "poc_flux_thorium.csv"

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
thorium = pint_csv.pint_pandas_from_csv(INPUT_FILE_THORIUM_EXPORTS)

carbon_flux = pint_csv.pint_pandas_from_csv(CARBON_FLUX_PATH)

sediment_wong = pint_csv.pint_pandas_from_csv(INPUT_FILE_SEDIMENT_WONG)

sediment_estapa = pint_csv.pint_pandas_from_csv(INPUT_FILE_SEDIMENT_PAPA)
lat, lon = float(sediment_estapa["Latitude"].iloc[0]), float(
    sediment_estapa["Longitude"].iloc[0]
)

HOW_FAR = 4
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

papa_sediment = df_long[
    (df_long["Latitude"] < lat + HOW_FAR)
    & (lat - HOW_FAR < df_long["Latitude"])
    & (lon - HOW_FAR < df_long["Longitude"])
    & (df_long["Longitude"] < lon + HOW_FAR)
]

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
    carbon_flux["depth"].pint.to("m").pint.m,
    carbon_flux["carbon_flux"].pint.to("µmol/m^2/s").pint.m,
    yerr=carbon_flux["carbon_flux_se"].pint.to("µmol/m^2/s").pint.m,
    ls="--",
    lw=1,
    c=TABLEAU[3],
    zorder=1,
    capsize=5,
    marker="o",
    markeredgecolor="k",
    label="oxygen method predictions",
)
# plt.scatter(
#     carbon_flux["depth"].pint.to("m").pint.m,
#     carbon_flux["carbon_flux"].pint.to("µmol/m^2/s").pint.m,
#     c=TABLEAU[2],
#     zorder=4,
#     # s=4,
# )

plt.errorbar(
    sediment_estapa["depth"].pint.to("m").pint.m,
    sediment_estapa["carbon_flux"].pint.to("µmol/m^2/s").pint.m,
    yerr=sediment_estapa["carbon_flux_se"].pint.to("µmol/m^2/s").pint.m,
    ls="",
    c=TABLEAU[1],
    capsize=5,
    zorder=2,
    marker="o",
    markeredgecolor="k",
    label="Estapa et. al. (2021), sediment traps",
)

plt.errorbar(
    sediment_wong["depth"].pint.to("m").pint.m,
    sediment_wong["carbon_flux"].pint.to("µmol/m^2/s").pint.m,
    yerr=sediment_wong["carbon_flux_se"].pint.to("µmol/m^2/s").pint.m,
    ls="",
    c=TABLEAU[2],
    capsize=2,
    capthick=0.1,
    elinewidth=1,
    markersize=3,
    zorder=1,
    marker="o",
    markeredgecolor="k",
    label="Wong et. al. (1999), sediment traps",
)

plt.scatter(
    papa_sediment["depth"].pint.to("m").pint.m,
    papa_sediment["carbon_flux"].pint.to("µmol/m^2/s").pint.m,
    c=TABLEAU[0],
    edgecolors="none",
    s=10,
    alpha=0.5,
    label="sediment traps, long data",
    zorder=0,
)

plt.scatter(
    thorium["depth"].pint.to("m").pint.m,
    thorium["carbon_flux"].pint.to("µmol/m^2/s").pint.m,
    c=TABLEAU[4],
    edgecolors="k",
    s=20,
    label="thorium method, Buesseler et. al. (2020)",
    zorder=0,
)

plt.ylabel(r"poc flux [$\mu$mol/$\textrm{m}^2$ s]")
plt.xlim(0, 1100)
plt.ylim(0, 0.2)
plt.legend(loc="upper right")

plt.xlabel("depth")


to_save = OUTPUT_FILE_LOC / f"carbon_flux_oxy_sed_th.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

# plt.show()
