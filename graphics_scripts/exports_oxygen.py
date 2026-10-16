import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.colors as mcolors
import pandas as pd
import _pint_csv as _pint_csv

tableau = list(mcolors.TABLEAU_COLORS)

HERE = Path(__file__).resolve().parent.parent

DATA_PATH = HERE / "data"
INPUT_FILE_RESULTS = HERE / "analysis" / "results"

ARGO_PAPA_PATH = DATA_PATH / "argo_papa.csv"
AVERAGE_OXYGEN_PATH = INPUT_FILE_RESULTS / "average_days_argo.csv"

AANDERA_PATH = DATA_PATH / "oxygen_exports_np_2018_aanderaa.csv"
SEABIRD_PATH = DATA_PATH / "oxygen_exports_np_2018_seabird.csv"
WINKLER_PATH = DATA_PATH / "oxygen_exports_np_2018_winkler.csv"

OUTPUT = HERE / "graphics" / "exports_oxygen_concentration.pdf"

times = {"jul": 365 / 2, "oct": 365 * (3 / 4)}
TIME_RESULTS_PATH = {
    key: INPUT_FILE_RESULTS / f"{key}_argo.csv" for key in times.keys()
}

# --- import data ---
ARGO_OXYGEN = _pint_csv.pint_pandas_from_csv(ARGO_PAPA_PATH)
AVERAGE_OXYGEN = _pint_csv.pint_pandas_from_csv(AVERAGE_OXYGEN_PATH)

TIME_RESULTS = {
    key: _pint_csv.pint_pandas_from_csv(path) for key, path in TIME_RESULTS_PATH.items()
}
label_list = {"jan": "January", "apr": "April", "jul": "July", "oct": "October"}

AANDERA = _pint_csv.pint_pandas_from_csv(AANDERA_PATH)
SEABIRD = _pint_csv.pint_pandas_from_csv(SEABIRD_PATH)
WINKLER = _pint_csv.pint_pandas_from_csv(WINKLER_PATH)

# --- prepare style ---

STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

TABLEAU = list(mcolors.TABLEAU_COLORS)

FIGURE_WIDTH = 6 * (1.15)
FIGURE_HEIGHT = 2.5 * (1.15)

plt.style.use(STYLE_FILE)
plt.rcParams.update({"lines.marker": ""})

# --- make figure ---

fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

plt.scatter(
    AANDERA["depth"].pint.to("m").pint.m,
    AANDERA["oxygen"].pint.to("mmol/m^3").pint.m,
    c=tableau[0],
    s=1,
    rasterized=True,
    edgecolors="none",
)

plt.scatter(
    SEABIRD["depth"].pint.to("m").pint.m,
    SEABIRD["oxygen"].pint.to("mmol/m^3").pint.m,
    c=tableau[1],
    s=1,
    rasterized=True,
    edgecolors="none",
)

plt.scatter(
    WINKLER["depth"].pint.to("m").pint.m,
    WINKLER["oxygen"].pint.to("mmol/m^3").pint.m,
    c=tableau[2],
    label="winkler survey",
    edgecolors="none",
)

mock_anderaa = plt.scatter(
    [0],
    [0],
    c=tableau[0],
    label=r"anderaa float",
    edgecolors="none",
)
mock_seabird = plt.scatter(
    [0],
    [0],
    c=tableau[1],
    label=r"seabird float",
    edgecolors="none",
)


plt.plot(
    AVERAGE_OXYGEN["depth"].pint.to("m").pint.m,
    AVERAGE_OXYGEN["oxygen"].pint.to("mmol/m^3").pint.m,
    c="k",
    label=r"ARGO based mean",
    lw=2,
    zorder=1,
)
n=0
for key, df in TIME_RESULTS.items():
    
    to_label = label_list[key]

    plt.plot(
        df["depth"].pint.m,
        df["oxygen"].pint.to("mmol/m^3").pint.m,
        c=TABLEAU[n + 3],
        lw=1,
        label=f"oxygen during {to_label}",
    )
    n += 1

plt.legend(loc=(0.6, 0.6))

plt.ylim(0, 330)
plt.xlim(0, 2000)

plt.ylabel(r"oxygen $\textrm{O}_2$ [$\textrm{mmol\,O}_2/\textrm{m}^3$]")
plt.xlabel(r"depth $z$ [$\textrm{m}$]")

plt.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.05)

# plt.show()
