import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.colors as mcolors
import pandas as pd
import numpy as np
import pint_csv

# --- generate paths ---
HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_RESULTS = HERE / "analysis" / "results"
SEAZONALITY = INPUT_FILE_RESULTS / "log_seazonality_argo.csv"

OUTPUT = HERE / "graphics" / "seazonality.pdf"

# --- import data ---
seazonality_df = pint_csv.pint_pandas_from_csv(SEAZONALITY)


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

FIGURE_WIDTH = 10
FIGURE_HEIGHT = 6

plt.style.use(STYLE_FILE)
plt.rcParams.update({"lines.marker": ""})

# --- make figure ---
fig, axes = plt.subplots(
    figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
    nrows=2,
    sharex=True,
    gridspec_kw={"hspace": 0, "wspace": 0},
)

axes[0].plot(
    seazonality_df["depth"],
    seazonality_df["total_amplitude"],
    c=TABLEAU[4],
    label=f"mean total amplitude",
)
axes[0].plot(
    seazonality_df["depth"],
    seazonality_df["total_amplitude"]
    + confidence * seazonality_df["total_amplitude_sem"],
    c=TABLEAU[4],
    label=f"uncertainty of amplitude",
    ls="--",
    lw=0.5,
)
axes[0].plot(
    seazonality_df["depth"],
    seazonality_df["total_amplitude"]
    - confidence * seazonality_df["total_amplitude_sem"],
    c=TABLEAU[4],
    ls="--",
    lw=0.5,
)

axes[1].plot(
    seazonality_df["depth"],
    phase_continous_rt / np.pi,
    label=f"mean phase",
    c=TABLEAU[2],
)

axes[1].plot(
    seazonality_df["depth"],
    (phase_continous_rt + confidence * seazonality_df["phase_sem"]) / np.pi,
    c=TABLEAU[2],
    ls="--",
    lw=0.5,
)
axes[1].plot(
    seazonality_df["depth"],
    (phase_continous_rt - confidence * seazonality_df["phase_sem"]) / np.pi,
    label=f"uncertainty of phase",
    c=TABLEAU[2],
    ls="--",
    lw=0.5,
)

axes[0].legend(loc=(0.1, 0.8))
axes[1].legend(loc=(0.05, 0.7))

plt.xlim(10, 2000)
axes[0].set_ylim(0, None)
axes[1].set_ylim(-0.05, 1.4)
plt.xscale("log")
# plt.gca().invert_yaxis()

axes[0].text(
    17, 0.2, r"time dependent $\log (\textrm{oxy})(t) = A(z) \sin (\tau - \delta)$"
)

axes[0].set_ylabel(r"total amplitude $A$ [$\log (\textrm{oxy})$]")
axes[1].set_ylabel(r"phase factor $\delta$ [$\pi$]")
plt.xlabel(r"depth $z$ [$\textrm{m}$]")

plt.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.05)
