import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.colors as mcolors
import pandas as pd
import _pint_csv as _pint_csv

# --- generate paths ---
times = {"jan": 0.0, "apr": 365 / 4, "jul": 365 / 2, "oct": 365 * (3 / 4)}

HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_ARGO_PAPA = HERE / "data" / "argo_papa.csv"
INPUT_FILE_RESULTS = HERE / "analysis" / "results"

TIME_RESULTS_PATH = {
    key: INPUT_FILE_RESULTS / f"{key}_argo.csv" for key in times.keys()
}
AVERAGE_OXYGEN_OUTPUT = INPUT_FILE_RESULTS / "average_days_argo.csv"

TO_SAVE = HERE / "graphics" / "argo_oxygen_concentration.pdf"

# --- import data ---
ARGO_OXYGEN = _pint_csv.pint_pandas_from_csv(INPUT_FILE_ARGO_PAPA)
TIME_RESULTS = {
    key: _pint_csv.pint_pandas_from_csv(path) for key, path in TIME_RESULTS_PATH.items()
}
AVERAGE_OXYGEN = _pint_csv.pint_pandas_from_csv(AVERAGE_OXYGEN_OUTPUT)

label_list = {"jan": "January", "apr": "April", "jul": "July", "oct": "October"}

# --- prepare style ---
STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

TABLEAU = list(mcolors.TABLEAU_COLORS)

FIGURE_WIDTH = 6 * (1.15)
FIGURE_HEIGHT = 2.5 * (1.15)

plt.style.use(STYLE_FILE)
plt.rcParams.update({"lines.marker": ""})

# --- make figure ---
fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

n = 0
for key, df in TIME_RESULTS.items():
    
    to_label = label_list[key]

    plt.plot(
        df["depth"].pint.m,
        df["oxygen"].pint.to("mmol/m^3").pint.m,
        c=TABLEAU[1 + n],
        lw=1,
        label=f"oxygen in {to_label}",
    )
    n += 1

plt.plot(
    AVERAGE_OXYGEN["depth"].pint.m,
    AVERAGE_OXYGEN["oxygen"].pint.to("mmol/m^3").pint.m,
    c='k',
    label=f"average over time",
    lw=2,
    zorder=99,
)

plt.plot(
    AVERAGE_OXYGEN["depth"].pint.m,
    AVERAGE_OXYGEN["oxygen"].pint.to("mmol/m^3").pint.m - AVERAGE_OXYGEN["oxygen_se"].pint.to("mmol/m^3").pint.m,
    c="k",
    label=f"uncertainty of average",
    lw=0.5,
    ls="--",
    zorder=99,
)

plt.plot(
    AVERAGE_OXYGEN["depth"].pint.m,
    AVERAGE_OXYGEN["oxygen"].pint.to("mmol/m^3").pint.m + AVERAGE_OXYGEN["oxygen_se"].pint.to("mmol/m^3").pint.m,
    c="k",
    lw=0.5,
    ls="--",
    zorder=99,
)

plt.scatter(
    ARGO_OXYGEN["depth"].pint.m,
    ARGO_OXYGEN["oxygen"].pint.to("mmol/m^3").pint.m,
    alpha=1.0,
    s=1,
    edgecolors="none",
    rasterized=True,
    zorder=0,
    c=TABLEAU[0]
)

plt.scatter(
    [-100],
    [-100],
    label="ARGO floats measurements",
    edgecolors="none",
)

plt.legend(loc=(0.6, 0.46))

plt.xlim(0, 2000)
plt.ylim(0, 340)
# plt.yscale("log")
# plt.gca().invert_yaxis()

plt.ylabel(r"oxygen $\textrm{O}_2$ [$\textrm{mmol\,O}_2/\textrm{m}^3$]")
plt.xlabel(r"depth $z$ [$\textrm{m}$]")

plt.savefig(TO_SAVE, bbox_inches="tight", pad_inches=0.05, dpi=700)
