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

SENSITIVITY_ANALYSIS_SURFACE = (
    HERE / "analysis" / "results" / "vary_surface_diffusivity.csv"
)
SENSITIVITY_ANALYSIS_QUIESCENT = (
    HERE / "analysis" / "results" / "vary_quiescent_diffusivity.csv"
)

INPUT_FILE_CONSTANTS = HERE / "physical_values.json"
STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

OUTPUT_FILE_LOC = HERE / "graphics"

# --- physical quantities
ureg = pint.get_application_registry()

with open(INPUT_FILE_CONSTANTS, "r") as file:
    PHYSICAL_QUANTITIES = json.load(file)


def from_constants(name):
    return PHYSICAL_QUANTITIES[name]["value"] * ureg(PHYSICAL_QUANTITIES[name]["units"])


MOLECULAR_WEIGHT = 12 * ureg("g/mol")
eddy_unit = ureg("m^2/s")
eddy_surface = from_constants("eddy_surface")
eddy_surface_sem = from_constants("eddy_surface_sem")
eddy_quiescent = from_constants("eddy_quiescent")
eddy_quiescent_sem = from_constants("eddy_quiescent_sem")
eddy_attenuation = from_constants("eddy_attenuation")
log_mean_surf = -7.07
log_mean_surf_sem = 0.05
log_mean_quie = -11.4
log_mean_quie_sem = 0.3

# --- define gauss ---


def dist_surface(kappa):
    return np.exp(
        -((np.log(kappa) - log_mean_surf) ** 2) / (2 * log_mean_surf_sem**2)
    ) / np.sqrt(2 * np.pi * log_mean_surf_sem**2)


surf_norm = float(np.sqrt(2 * np.pi * log_mean_surf_sem**2))


def surf_f_1(x):
    return x * surf_norm


def surf_f_inv(x):
    return x / surf_norm


def dist_quiescent(kappa):
    return np.exp(
        -((np.log(kappa) - log_mean_quie) ** 2) / (2 * log_mean_quie_sem**2)
    ) / np.sqrt(2 * np.pi * log_mean_quie_sem**2)


quie_norm = float(np.sqrt(2 * np.pi * log_mean_quie_sem**2))


def quie_f_1(x):
    return x * quie_norm


def quie_f_inv(x):
    return x / quie_norm


# --- import sensitivity analysis ---
vary_surface = _pint_csv.pint_pandas_from_csv(SENSITIVITY_ANALYSIS_SURFACE)
vary_quiescent = _pint_csv.pint_pandas_from_csv(SENSITIVITY_ANALYSIS_QUIESCENT)

index = vary_quiescent[vary_quiescent["depth"] > 500 * ureg.m].iloc[0]["depth"]
te_500m_vary_quiescent = np.array(
    [
        [
            float(key / eddy_unit),
            float(df["transfer_efficiency"][df["depth"] == index].iloc[0]),
        ]
        for key, df in vary_quiescent.groupby("eddy_quiescent")
    ]
)
quie_low_lim, quie_up_lim = te_500m_vary_quiescent[0, 0], te_500m_vary_quiescent[-1, 0]


index = vary_surface[vary_surface["depth"] > 500 * ureg.m].iloc[0]["depth"]
te_500m_vary_surface = np.array(
    [
        [
            float(key / eddy_unit),
            float(df["transfer_efficiency"][df["depth"] == index].iloc[0]),
        ]
        for key, df in vary_surface.groupby("eddy_surface")
    ]
)
surf_low_lim, surf_up_lim = te_500m_vary_surface[0, 0], te_500m_vary_surface[-1, 0]

# --- compute eddy distributions ---
surf_xargs = np.logspace(np.log10(surf_low_lim), np.log10(surf_up_lim), 1000)
surf_yargs = dist_surface(surf_xargs)

quie_xargs = np.logspace(np.log10(quie_low_lim), np.log10(quie_up_lim), 1000)
quie_yargs = dist_quiescent(quie_xargs)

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

plt.plot(
    te_500m_vary_surface[:, 0],
    te_500m_vary_surface[:, 1],
    c=TABLEAU[0],
    zorder=99,
    lw=1.5,
    label=r"transfer efficiency from oxygen",
)

plt.plot(
    surf_xargs,
    surf_yargs * surf_norm,
    color=TABLEAU[3],
    lw=1,
    label=r"distribution from results of Pelland et al. 2017"
)
plt.fill_between(
    surf_xargs,
    surf_yargs * surf_norm,
    0,
    color=TABLEAU[3],
    alpha=0.6,
    zorder=0,
    # ls="--",
    # lw=1,
)

secax = plt.gca().secondary_yaxis("right", functions=(surf_f_inv, surf_f_1), color=TABLEAU[3])
secax.set_ylabel(r"PDF of $K_\mathrm{surface}$ [1 / $\log(K_\mathrm{surface})$]")
plt.gca().spines['right'].set_color(TABLEAU[3])

# ------------- legends and labels ---------------
plt.ylabel(r"transfer efficiency $t$ [1]")
plt.ylim(0, 1.1)
plt.legend(loc=(0.01, 0.8), labelspacing=0.5)

plt.xlim(surf_low_lim, surf_up_lim)
plt.xscale("log")
plt.xlabel(r"surface eddy diffusion $K_\mathrm{surface}$ [$\mathrm{m}^2$/s]")

# ------------- save ---------------
to_save = OUTPUT_FILE_LOC / f"vary_surface_eddy.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

plt.close()


# --- make plot ---
fig = plt.figure(
    figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
    # constrained_layout=True,
)

# ------------- linear axis plot ---------------

plt.plot(
    te_500m_vary_quiescent[:, 0],
    te_500m_vary_quiescent[:, 1],
    c=TABLEAU[0],
    zorder=99,
    lw=1.5,
    label=r"transfer efficiency from oxygen",
)

plt.plot(
    quie_xargs,
    quie_yargs * quie_norm,
    color=TABLEAU[3],
    lw=1,
    label=r"distribution from results of Waterhouse et al. 2014"
)
plt.fill_between(
    quie_xargs,
    quie_yargs * quie_norm,
    0,
    color=TABLEAU[3],
    alpha=0.6,
    zorder=0,
    # ls="--",
    # lw=1,
)

secax = plt.gca().secondary_yaxis("right", functions=(quie_f_inv, quie_f_1), color=TABLEAU[3])
secax.set_ylabel(r"PDF of $K_\mathrm{deep}$ [1 / $\log(K_\mathrm{deep})$]")
plt.gca().spines['right'].set_color(TABLEAU[3])

# ------------- legends and labels ---------------
plt.ylabel(r"transfer efficiency $t$ [1]")
plt.ylim(0, 1.1)
plt.legend(loc=(0.01, 0.91), labelspacing=0.5, ncol=2)

plt.xlim(quie_low_lim, quie_up_lim)
plt.xscale("log")
plt.xlabel(r"quiescent eddy diffusion $K_\mathrm{deep}$ [$\mathrm{m}^2$/s]")

# ------------- save ---------------
to_save = OUTPUT_FILE_LOC / f"vary_quiescent_eddy.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)