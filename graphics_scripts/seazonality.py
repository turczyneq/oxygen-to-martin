import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.colors as mcolors
import pandas as pd
import numpy as np
import _pint_csv as _pint_csv

# --- generate paths ---
HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_RESULTS = HERE / "analysis" / "results"
SEAZONALITY = INPUT_FILE_RESULTS / "log_seazonality_argo.csv"

OUTPUT = HERE / "graphics" / "seazonality.pdf"

# --- import data ---
seazonality_df = _pint_csv.pint_pandas_from_csv(SEAZONALITY)

CHARACTERISTIC_LENGTH = 80  # meters
SURFACE_AMPLITUDE = 0.1  # meters
SURFACE_PHASE = (10 / 365) # cycles


def make_continous(phase):
    return (
        np.hstack(
            [
                [0],
                np.cumsum(np.mod(np.diff(phase) + np.pi, 2 * np.pi) - np.pi),
            ]
        )
        + phase.iloc[0]
    )


confidence = 1.95

phase_continous_rt = make_continous(seazonality_df["phase"])

# --- prepare style ---
STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

TABLEAU = list(mcolors.TABLEAU_COLORS)

FIGURE_WIDTH = 7
FIGURE_HEIGHT = 5

plt.style.use(STYLE_FILE)
plt.rcParams.update({"lines.marker": ""})

# --- make figure ---
fig, axes = plt.subplots(
    figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
    nrows=2,
    sharex=True,
    gridspec_kw={"hspace": 0, "wspace": 0},
    constrained_layout=True,
)

for y_series, ls, lw in (
    (seazonality_df["total_amplitude"], None, None),
    (
        seazonality_df["total_amplitude"]
        + confidence * seazonality_df["total_amplitude_sem"],
        "--",
        0.5,
    ),
    (
        seazonality_df["total_amplitude"]
        - confidence * seazonality_df["total_amplitude_sem"],
        "--",
        0.5,
    ),
):

    axes[0].plot(
        seazonality_df["depth"],
        y_series,
        ls=ls,
        lw=lw,
        c=TABLEAU[4],
        label=f"mean total amplitude",
    )

for y_series, ls, lw in (
    (phase_continous_rt / (2 * np.pi), None, None),
    (
        (phase_continous_rt + confidence * seazonality_df["phase_sem"]) / (2 * np.pi),
        "--",
        0.5,
    ),
    (
        (phase_continous_rt - confidence * seazonality_df["phase_sem"]) / (2 * np.pi),
        "--",
        0.5,
    ),
):

    axes[1].plot(
        seazonality_df["depth"],
        y_series,
        ls=ls,
        lw=lw,
        c=TABLEAU[2],
    )


z = seazonality_df["depth"]
axes[0].plot(
    z,
    SURFACE_AMPLITUDE * np.exp(-z / CHARACTERISTIC_LENGTH),
    c="#222",
)

axes[1].plot(
    z,
    z / (CHARACTERISTIC_LENGTH * np.pi * 2) - SURFACE_PHASE,
    c="#222",
)

plt.xlim(10, 200)
axes[0].set_ylim(0, 0.1)
axes[1].set_ylim(-0.025, 0.4)
plt.xscale("log")

axes[0].set_ylabel(r"relative amplitude")
axes[1].set_ylabel(r"phase shift [cycles]")
plt.xlabel(r"depth $z$ [$\textrm{m}$]")

plt.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.05)

plt.show()
