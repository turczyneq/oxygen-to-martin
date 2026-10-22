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

sigma_1_to_95CI = 1.96


# --- import sensitivity analysis ---
vary_surface = _pint_csv.pint_pandas_from_csv(SENSITIVITY_ANALYSIS_SURFACE)
vary_quiescent = _pint_csv.pint_pandas_from_csv(SENSITIVITY_ANALYSIS_QUIESCENT)

index = vary_quiescent[vary_quiescent["depth"] > 500 * ureg.m].iloc[0]["depth"]
te_500m_vary_quiescent = np.array(
    [
        [
            float(key / eddy_unit),
            float(df["transfer_efficiency"][df["depth"] == index].iloc[0]),
            float(df["transfer_efficiency_sem_pure_oxy"][df["depth"] == index].iloc[0]),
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
            float(df["transfer_efficiency_sem_pure_oxy"][df["depth"] == index].iloc[0]),
        ]
        for key, df in vary_surface.groupby("eddy_surface")
    ]
)
surf_low_lim, surf_up_lim = te_500m_vary_surface[0, 0], te_500m_vary_surface[-1, 0]

# --- prepare style ---
FIGURE_WIDTH = 7 * (1.15)
FIGURE_HEIGHT = 2.5 * (1.15)

STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

TABLEAU = list(mcolors.TABLEAU_COLORS)

plt.style.use(STYLE_FILE)

def make_handle(ax, eddy_value, eddy_sem, height = 0.05, handle = 0.02 ):
    
    ax.plot(
        [
            (eddy_value - eddy_sem) / eddy_unit,
            (eddy_value + eddy_sem) / eddy_unit,
        ],
        [height, height],
        c="k",
        lw=1,
    )
    ax.plot(
        [
            (eddy_value - eddy_sem) / eddy_unit,
            (eddy_value - eddy_sem) / eddy_unit,
        ],
        [height - handle, height + handle],
        c="k",
        lw=1,
    )
    ax.plot(
        [
            (eddy_value + eddy_sem) / eddy_unit,
            (eddy_value + eddy_sem) / eddy_unit,
        ],
        [height - handle, height + handle],
        c="k",
        lw=1,
    )

# --- make plot ---
fig, axes = plt.subplots(
    ncols=2,
    figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
    sharey=True,
    gridspec_kw={"hspace": 0, "wspace": 0.1},
    # constrained_layout=True,
)

# ------------- surface ---------------

axes[0].plot(
    te_500m_vary_surface[:, 0],
    100 * te_500m_vary_surface[:, 1],
    c=TABLEAU[0],
    zorder=0,
    lw=1.5,
    label=r"oxygen model",
)

axes[0].fill_between(
    te_500m_vary_surface[:, 0],
    100 * (te_500m_vary_surface[:, 1] + te_500m_vary_surface[:, 2] * sigma_1_to_95CI),
    100 * (te_500m_vary_surface[:, 1] - te_500m_vary_surface[:, 2] * sigma_1_to_95CI),
    color=TABLEAU[0],
    alpha=0.6,
    zorder=0,
    lw=0,
    label=r"95 CI from model",
)

axes[0].hlines(
    100 * te_500m_vary_surface[te_500m_vary_surface[:, 0] == eddy_surface / eddy_unit, 1],
    -1,
    2,
    colors="k",
    ls="--",
    lw=1,
)

make_handle(axes[0], eddy_surface, eddy_surface_sem, height=5, handle=2)

axes[0].legend(
    loc=(0.01, 0.8), labelspacing=0.5, frameon=True, framealpha=0.9, edgecolor="none"
)

axes[0].vlines(eddy_surface / eddy_unit, -1, 200, colors="k", ls="--", lw=1)
# axes[0].text(
#     eddy_surface / eddy_unit * 0.25,
#     0.05,
#     rf"$K_\mathrm{{surface}}={float(eddy_surface / eddy_unit) * 1e3:.2f}\times10^{{-3}}$ $\textrm{{m}}^2/\textrm{{s}}$",
# )

# ------------- quiescent ---------------

axes[1].plot(
    te_500m_vary_quiescent[:, 0],
    100 * te_500m_vary_quiescent[:, 1],
    c=TABLEAU[0],
    zorder=0,
    lw=1.5,
    label=r"oxygen model",
)

axes[1].fill_between(
    te_500m_vary_quiescent[:, 0],
    100 * (te_500m_vary_quiescent[:, 1] + te_500m_vary_quiescent[:, 2] * sigma_1_to_95CI),
    100 * (te_500m_vary_quiescent[:, 1] - te_500m_vary_quiescent[:, 2] * sigma_1_to_95CI),
    color=TABLEAU[0],
    alpha=0.6,
    zorder=0,
    lw=0,
    # ls="",
    label=r"95 CI from model",
)

make_handle(axes[1], eddy_quiescent, eddy_quiescent_sem, height=5, handle=2)

axes[1].hlines(
    100 * te_500m_vary_quiescent[
        te_500m_vary_quiescent[:, 0] == eddy_quiescent / eddy_unit, 1
    ],
    -1,
    2,
    colors="k",
    ls="--",
    lw=1,
)
axes[1].vlines(eddy_quiescent / eddy_unit, 1e-6, 200, colors="k", ls="--", lw=1)

axes[1].legend(
    loc=(0.5, 0.8), labelspacing=0.5, frameon=True, framealpha=0.9, edgecolor="none"
)
# axes[1].text(
#     eddy_quiescent / eddy_unit * 0.185,
#     0.05,
#     rf"$K_\mathrm{{deep}}={float(eddy_quiescent / eddy_unit) * 1e5:.1f}\times10^{{-5}}$ $\textrm{{m}}^2/\textrm{{s}}$",
# )

# ------------- legends and labels ---------------

custom_ticks_surf = [2e-4, 5e-4, 1e-3, 2e-3]
custom_labels_surf = [r"$0.2$", r"$0.5$", r"$1$", r"$2$"]

custom_ticks_quie = [5e-6, 1e-5, 2e-5, 5e-5]
custom_labels_quie = [r"$0.5$", r"$1$", r"$2$", r"$5$"]

axes[0].set_ylabel(r"$\mathrm{TE}$ at $500$ m  [1]")
axes[0].set_ylim(0, 100)

axes[0].set_xlim(surf_low_lim, surf_up_lim)
axes[0].set_xscale("log")
axes[0].set_xlabel(
    r"$K_\mathrm{surface}$ [$10^{-3}\;\mathrm{m}^2$/s]"
)
axes[0].set_xticks(custom_ticks_surf, labels=custom_labels_surf)

axes[1].set_ylabel(r"$\mathrm{TE}_{\mathrm{500}}$ at $500$ m [1]")
axes[1].set_ylim(0, 100)

axes[1].set_xlim(quie_low_lim, quie_up_lim)
axes[1].set_xscale("log")
axes[1].set_xlabel(
    r"$K_\mathrm{deep}$ [$10^{-5}\;\mathrm{m}^2$/s]"
)
axes[1].set_xticks(custom_ticks_quie, labels=custom_labels_quie)

# ------------- save ---------------
to_save = OUTPUT_FILE_LOC / f"vary_eddy.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)
