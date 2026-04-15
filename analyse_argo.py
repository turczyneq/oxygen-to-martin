import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import groupby
import matplotlib.colors as mcolors
import pandas as pd

parent_dir = Path(__file__).parent
tableau = list(mcolors.TABLEAU_COLORS)

path_of_data = parent_dir / "data" / "argo_np_data.csv"

data = pd.read_csv(path_of_data)

to_average = data[['PRES_ADJUSTED', 'DOXY_ADJUSTED']]

def average_dense(df, sections=80):
    df = df.copy()
    df["bin"] = pd.qcut(df["PRES_ADJUSTED"], q=sections)

    stats = df.groupby("bin", observed=False).agg(
        ["mean", "sem"]
    )

    return stats

oxygen_df_averaged = average_dense(to_average, sections=200)

to_save = parent_dir / "data" / "averate_argo_np_oxygen.csv"
oxygen_df_averaged[['PRES_ADJUSTED', 'DOXY_ADJUSTED']].to_csv(to_save, index=False)

oxygen = data['DOXY_ADJUSTED']
pressure = data['PRES_ADJUSTED']

fontsize = 20
marker_size = 10
figure_aspect_ratio = 1

plt.rcParams.update(
    {
        "font.family": "serif",
        "text.usetex": True,
        "axes.labelsize": fontsize,
        "xtick.labelsize": fontsize,
        "ytick.labelsize": fontsize,
        "lines.markeredgecolor": "black",
        "lines.markersize": 4,
        "lines.markeredgewidth": 0.8,
    }
)
fig = plt.figure(figsize=(11.7, 11.7 * figure_aspect_ratio))

plt.scatter(
    oxygen,
    pressure,
    c=tableau[0],
    s=1,
    rasterized=True,
)

plt.plot(
    oxygen_df_averaged[('DOXY_ADJUSTED', 'mean')],
    oxygen_df_averaged[('PRES_ADJUSTED', 'mean')],
    c=tableau[3],
    label=r"mean concentration",
    lw=3,
    zorder=1,
)

plt.errorbar(
    oxygen_df_averaged[('DOXY_ADJUSTED', 'mean')],
    oxygen_df_averaged[('PRES_ADJUSTED', 'mean')],
    xerr=oxygen_df_averaged[('DOXY_ADJUSTED', 'sem')],
    yerr=oxygen_df_averaged[('PRES_ADJUSTED', 'sem')],
    c=tableau[3],
    # s=5,
    fmt="o",
    # ec="k",
    zorder=2,
)

# plt.legend(loc=(0.1, 0.8), frameon=False, fontsize=fontsize)

plt.ylim(5, 2200)
plt.xlim(0, 330)
# plt.yscale("log")
plt.gca().invert_yaxis()

plt.xlabel(r"oxygen concentration $O_2$ [$\mu\textrm{molO}_2/\textrm{L}$]")
plt.ylabel(r"depth $z$ [$\textrm{m}$]")

to_save = parent_dir / "graphics" / "argo_oxygen_concentration.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)