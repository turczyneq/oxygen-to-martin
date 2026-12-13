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


# --- import data ---
oxygen_estimated = _pint_csv.pint_pandas_from_csv(CARBON_FLUX_PATH)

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
            "measurement_author",
        ]
    ]
    .groupby(["depth_bins", "year_bins", "measurement_author"], observed=False)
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
            "measurement_author",
        ]
    ]
    .groupby(
        ["depth_bins", "year_bins", "measurement_author"],
        observed=False,
    )
    .sem()
    .reset_index()
)
mean_df["carbon_flux_from_log"] = np.exp(mean_df["log_carbon_flux"]).astype(
    f"pint[{carbon_flux_unit}]"
)

std_df["depth"] = std_df["depth_no_units"].astype(f"pint[{depth_unit}]")
std_df["carbon_flux"] = std_df["carbon_flux_no_units"].astype(
    f"pint[{carbon_flux_unit}]"
)
std_df["carbon_flux_from_log_up"] = np.exp(
    mean_df["log_carbon_flux"] + std_df["log_carbon_flux"]
).astype(f"pint[{carbon_flux_unit}]")
std_df["carbon_flux_from_log_low"] = np.exp(
    mean_df["log_carbon_flux"] - std_df["log_carbon_flux"]
).astype(f"pint[{carbon_flux_unit}]")

year_split = {
    str(key): {
        str(author): meas
        for author, meas in value.groupby("measurement_author", observed=True)
    }
    for key, value in mean_df.groupby("year_bins", observed=True)
}
year_split_std = {
    str(key): {
        str(author): meas
        for author, meas in value.groupby("measurement_author", observed=True)
    }
    for key, value in std_df.groupby("year_bins", observed=True)
}

# --- prepare style ---
FIGURE_WIDTH = 7 * (1.15)
FIGURE_HEIGHT = 5 * (1.15)

SYMBOLS = ["s", "D", "v", "P", "^", "<", ">", "*", "H"]
AUTHOR_SYMBOL = {
    author: symbol
    for symbol, author in zip(
        SYMBOLS, poc_flux_measurements["measurement_author"].drop_duplicates()
    )
}

STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

TABLEAU = list(mcolors.TABLEAU_COLORS)

plt.style.use(STYLE_FILE)

# --- make plot ---
fig, axes = plt.subplots(
    figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
    nrows=2,
    sharex=True,
    gridspec_kw={"hspace": 0, "wspace": 0},
    # constrained_layout=True,
)

# ------------- linear axis plot ---------------
axes[0].errorbar(
    oxygen_estimated["depth"].pint.to("m").pint.m,
    oxygen_estimated["carbon_flux"].pint.to("mmol/m^2/day").pint.m,
    yerr=oxygen_estimated["carbon_flux_se"].pint.to("mmol/m^2/day").pint.m,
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
)

axes[0].plot(
    oxygen_estimated["depth"].pint.to("m").pint.m,
    oxygen_estimated["carbon_flux"].pint.to("mmol/m^2/day").pint.m,
    lw=1,
    c="#777",
    zorder=0,
)

oxy = axes[0].errorbar(
    [-10],
    [1],
    yerr=[1],
    # ls="--",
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

n = 0
for year_bin, author_dict in year_split.items():
    label = year_bin.replace("(", "").replace("]", "").replace(", ", " - ")
    m = 0
    for author, poc in author_dict.items():
        if poc["carbon_flux_from_log"].notna().any():
            std_loc = year_split_std[year_bin][author]
            axes[0].errorbar(
                poc["depth"].pint.to("m").pint.m,
                poc["carbon_flux_from_log"].pint.to("mmol/m^2/day").pint.m,
                xerr=std_loc["depth"].pint.to("m").pint.m,
                yerr=np.array(
                    [
                        poc["carbon_flux_from_log"].pint.to("mmol/m^2/day").pint.m
                        - std_loc["carbon_flux_from_log_low"]
                        .pint.to("mmol/m^2/day")
                        .pint.m,
                        std_loc["carbon_flux_from_log_up"]
                        .pint.to("mmol/m^2/day")
                        .pint.m
                        - poc["carbon_flux_from_log"].pint.to("mmol/m^2/day").pint.m,
                    ]
                ),
                c=TABLEAU[n],
                zorder=0,
                ls="",
                capsize=2.5,
                marker=AUTHOR_SYMBOL[author],
                markersize=5,
                elinewidth=1,
                markeredgecolor="k",
            )
            m += 1
    n += 1

# ------------- make mock plots for data ---------------:
authors = [
    axes[0].scatter(
        [-1],
        [-1],
        label=author,
        c="0.7",
        s=25,
        marker=AUTHOR_SYMBOL[author],
    )
    for author, symbol in AUTHOR_SYMBOL.items()
]

years = []
for n, year_bin in enumerate(year_split.keys()):
    label = year_bin.replace("(", "").replace("]", "").replace(", ", " - ")
    years += [
        axes[0].scatter(
            [-1],
            [-1],
            label=label,
            c=TABLEAU[n],
            marker="o",
            s=25,
        )
    ]

# ------------- legends and labels ---------------
axes[0].set_ylabel(r"POC flux [mmol/$\textrm{m}^2$ day]")
axes[0].set_ylim(0, 8)
leg1 = axes[0].legend(loc=(0.153, 0.75), ncol=3, handles=authors)
leg2 = axes[0].legend(loc=(0.7, 0.46), handles=years + [oxy])
axes[0].add_artist(leg1)
axes[0].add_artist(leg2)
axes[0].set_xlabel("depth [m]")

secax = axes[0].secondary_yaxis("right", functions=(mol_to_g, g_to_mol))
secax.set_ylabel(r"POC flux [mg/$\textrm{m}^2$ day]")

# ------------- log-scale plots ---------------

mask_no_explode = oxygen_estimated["carbon_flux"].pint.to("mmol/m^2/day").pint.m != 0
oxy_no_explode = oxygen_estimated[mask_no_explode]

axes[1].errorbar(
    oxy_no_explode["depth"].pint.to("m").pint.m,
    oxy_no_explode["carbon_flux"].pint.to("mmol/m^2/day").pint.m,
    yerr=oxy_no_explode["carbon_flux_se"].pint.to("mmol/m^2/day").pint.m,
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
)

axes[1].plot(
    oxy_no_explode["depth"].pint.to("m").pint.m,
    oxy_no_explode["carbon_flux"].pint.to("mmol/m^2/day").pint.m,
    lw=1,
    c="#777",
    zorder=0,
)


n = 0
for year_bin, author_dict in year_split.items():

    m = 0
    for author, poc in author_dict.items():
        if poc["carbon_flux_from_log"].notna().any():
            std_loc = year_split_std[year_bin][author]
            axes[1].errorbar(
                poc["depth"].pint.to("m").pint.m,
                poc["carbon_flux_from_log"].pint.to("mmol/m^2/day").pint.m,
                xerr=std_loc["depth"].pint.to("m").pint.m,
                yerr=np.array(
                    [
                        poc["carbon_flux_from_log"].pint.to("mmol/m^2/day").pint.m
                        - std_loc["carbon_flux_from_log_low"]
                        .pint.to("mmol/m^2/day")
                        .pint.m,
                        std_loc["carbon_flux_from_log_up"]
                        .pint.to("mmol/m^2/day")
                        .pint.m
                        - poc["carbon_flux_from_log"].pint.to("mmol/m^2/day").pint.m,
                    ]
                ),
                c=TABLEAU[n],
                zorder=0,
                ls="",
                capsize=2.5,
                marker=AUTHOR_SYMBOL[author],
                elinewidth=1,
                markersize=5,
                markeredgecolor="k",
            )
            m += 1
    n += 1

# ------------- make mock plots for data ---------------
authors = [
    axes[1].scatter(
        [-1],
        [-1],
        label=author,
        c="0.7",
        s=25,
        marker=AUTHOR_SYMBOL[author],
    )
    for author, symbol in AUTHOR_SYMBOL.items()
]

years = []
for n, year_bin in enumerate(year_split.keys()):
    label = year_bin.replace("(", "").replace("]", "").replace(", ", " - ")
    years += [
        axes[1].scatter(
            [-1],
            [-1],
            label=label,
            c=TABLEAU[n],
            marker="o",
            s=25,
        )
    ]

# ------------- legends and labels ---------------
axes[1].set_ylabel(r"POC flux [mmol/$\textrm{m}^2$ day]")
axes[1].set_ylim(2.5e-1, 13)
axes[1].set_yscale("log")
# leg1 = axes[1].legend(loc=(0.33, 0.7), ncol=2, handles=authors)
# leg2 = axes[1].legend(handles=years + [oxy, fill])
# axes[1].add_artist(leg1)
# axes[1].add_artist(leg2)

secax = axes[1].secondary_yaxis("right", functions=(mol_to_g, g_to_mol))
secax.set_ylabel(r"POC flux [mg/$\textrm{m}^2$ day]")

plt.xlim(0, 1100)
plt.xlabel(r"depth [m]")

# ------------- save ---------------
to_save = OUTPUT_FILE_LOC / f"carbon_flux.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

# plt.show()
