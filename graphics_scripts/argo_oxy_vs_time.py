import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.colors as mcolors
import pandas as pd
import _pint_csv as _pint_csv

# --- generate paths ---
times = {"jan": 0.0, "apr": 365 / 4, "jul": 365 / 2, "oct": 365 * (3 / 4)}

HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_ARGO_ALOHA = HERE / "data" / "argo_papa.csv"
INPUT_FILE_RESULTS = HERE / "analysis" / "results"

TIME_RESULTS_PATH = {
    key: INPUT_FILE_RESULTS / f"{key}_argo.csv" for key in times.keys()
}
AVERAGE_OXYGEN_OUTPUT = INPUT_FILE_RESULTS / "average_days_argo.csv"

TO_SAVE = HERE / "graphics" / "argo_oxygen_time.pdf"

# --- import data ---
ARGO_OXYGEN = _pint_csv.pint_pandas_from_csv(INPUT_FILE_ARGO_ALOHA)
TIME_RESULTS = {
    key: _pint_csv.pint_pandas_from_csv(path) for key, path in TIME_RESULTS_PATH.items()
}
AVERAGE_OXYGEN = _pint_csv.pint_pandas_from_csv(AVERAGE_OXYGEN_OUTPUT)

# --- prepare style ---
STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

TABLEAU = list(mcolors.TABLEAU_COLORS)

FIGURE_WIDTH = 10
FIGURE_HEIGHT = 6

plt.style.use(STYLE_FILE)
plt.rcParams.update({"lines.marker": ""})

# --- make figure ---
fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

# n = 0
# for key, df in TIME_RESULTS.items():
#     plt.plot(
#         df["depth"].pint.m,
#         df["oxygen"].pint.m,
#         c=TABLEAU[1 + n],
#         lw=1,
#         label=f"oxygen during {key}",
#     )
#     n += 1

# plt.plot(
#     AVERAGE_OXYGEN["depth"].pint.m,
#     AVERAGE_OXYGEN["oxygen"].pint.m,
#     c='k',
#     label=f"average over time",
#     lw=3,
#     zorder=99,
# )

# plt.plot(
#     AVERAGE_OXYGEN["depth"].pint.m,
#     AVERAGE_OXYGEN["oxygen"].pint.m - AVERAGE_OXYGEN["oxygen_se"].pint.m,
#     c="k",
#     label=f"uncertainty of average",
#     lw=0.5,
#     ls="--",
#     zorder=99,
# )

# plt.plot(
#     AVERAGE_OXYGEN["depth"].pint.m,
#     AVERAGE_OXYGEN["oxygen"].pint.m + AVERAGE_OXYGEN["oxygen_se"].pint.m,
#     c="k",
#     lw=0.5,
#     ls="--",
#     zorder=99,
# )

width = 10
ARGO_OXYGEN["date"] = pd.to_datetime(ARGO_OXYGEN["date"], format="mixed")
ARGO_OXYGEN["day_of_year"] = ARGO_OXYGEN["date"].dt.dayofyear.astype("pint[day]")
n = 0
for sel_depth in [10, 100, 300, 500]:
    mask = (ARGO_OXYGEN["depth"].pint.m < sel_depth + width) & (
        sel_depth - width < ARGO_OXYGEN["depth"].pint.m
    )
    plot_df = ARGO_OXYGEN[mask]
    plt.scatter(
        plot_df["day_of_year"].pint.m,
        plot_df["oxygen"].pint.m,
        alpha=1.0,
        s=5,
        edgecolors="none",
        rasterized=True,
        label=f"depth {sel_depth} m",
        zorder=0,
        c=TABLEAU[n],
    )
    n += 1

plt.legend(loc=(0.7, 0.4))

plt.xlim(0, 365)
# plt.ylim(0, 340000)
plt.yscale("log")
# plt.gca().invert_yaxis()

plt.ylabel(r"oxygen concentration $O_2$ [$\mu\textrm{molO}_2/\textrm{m}^3$]")
plt.xlabel(r"depth $z$ [$\textrm{m}$]")

plt.savefig(TO_SAVE, bbox_inches="tight", pad_inches=0.05)
