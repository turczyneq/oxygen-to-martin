import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.colors as mcolors
import pandas as pd
import pint_csv

HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_ARGO_ALOHA = HERE / "data" / "argo_aloha.csv"
INPUT_FILE_ARGO_PAPA = HERE / "data" / "argo_papa.csv"
INPUT_FILE_ARGO_PAPSO = HERE / "data" / "argo_papso.csv"

STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

TABLEAU = list(mcolors.TABLEAU_COLORS)

STATIONS = {
    "aloha": INPUT_FILE_ARGO_ALOHA,
    "papa": INPUT_FILE_ARGO_PAPA,
    "papso": INPUT_FILE_ARGO_PAPSO,
}

FIGURE_WIDTH = 10
FIGURE_HEIGHT = 6

plt.style.use(STYLE_FILE)
plt.rcParams.update({"lines.marker": ""})

fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

n = 0
for key, station_path in STATIONS.items():

    station = pint_csv.pint_pandas_from_csv(station_path)

    plt.scatter(
        station["depth"].astype(float),
        station["oxygen"].astype(float),
        c=TABLEAU[n],
        s=2,
        rasterized=True,
        label=f"all data, station {key}",
    )

    station["bin"] = pd.qcut(station["depth"], q=70)
    average_station = pd.DataFrame()
    average_station = (
        station[["bin", "depth", "oxygen"]].groupby("bin", observed=False).agg("mean")
    )

    plt.plot(
        average_station["depth"].astype(float),
        average_station["oxygen"].astype(float),
        c=TABLEAU[-n-1],
        label=f"average, station {key}",
        lw=3,
        zorder=1,
    )

    n += 1

plt.legend(loc=(0.7, 0.4))

plt.xlim(5, 2000)
plt.ylim(0, 330000)
# plt.yscale("log")
# plt.gca().invert_yaxis()

plt.ylabel(r"oxygen concentration $O_2$ [$\mu\textrm{molO}_2/\textrm{m}^3$]")
plt.xlabel(r"depth $z$ [$\textrm{m}$]")

to_save = HERE / "graphics" / "argo_oxygen_concentration.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)
