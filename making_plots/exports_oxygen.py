import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import groupby
import matplotlib.colors as mcolors
import pandas as pd

tableau = list(mcolors.TABLEAU_COLORS)

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent

oxygen_path_1 = oxygen_dir / "data" / "oxygen_exports_np_2018_aanderaa.csv"
oxygen_path_2 = oxygen_dir / "data" / "oxygen_exports_np_2018_seabird.csv"
oxygen_path_3 = oxygen_dir / "data" / "oxygen_exports_np_2018_winkler.csv"
mean_oxygen_path = oxygen_dir / "data" / "mean_oxygen_exports_np_2018.csv"

oxygen_1 = pd.read_csv(oxygen_path_1)
oxygen_2 = pd.read_csv(oxygen_path_2)
oxygen_3 = pd.read_csv(oxygen_path_3)
mean_oxygen = pd.read_csv(mean_oxygen_path)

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
    oxygen_1["oxygen_[umol/L]"],
    oxygen_1["depth_[m]"],
    c=tableau[0],
    s=1,
    rasterized=True,
)

plt.scatter(
    oxygen_2["oxygen_[umol/L]"],
    oxygen_2["depth_[m]"],
    c=tableau[1],
    s=1,
    rasterized=True,
)

mock_anderaa = plt.scatter(
    [0],
    [0],
    c=tableau[0],
    label=r"anderaa float",
)
mock_seabird = plt.scatter(
    [0],
    [0],
    c=tableau[1],
    label=r"seabird float",
)

plt.scatter(oxygen_3["oxygen_[umol/L]"], oxygen_3["depth_[m]"], c=tableau[2], label=r"winkler survey")

plt.plot(
    mean_oxygen["oxygen_[umol/L]"],
    mean_oxygen["depth_[m]"],
    c=tableau[3],
    label=r"mean concentration",
    lw=3,
    zorder=1,
)

plt.scatter(
    mean_oxygen["oxygen_[umol/L]"],
    mean_oxygen["depth_[m]"],
    c=tableau[3],
    s=5,
    marker="o",
    ec="k",
    zorder=2,
)

plt.legend(loc=(0.1, 0.8), frameon=False, fontsize=fontsize)

plt.ylim(20, 2200)
plt.xlim(0, 330)
plt.yscale("log")
plt.gca().invert_yaxis()

plt.xlabel(r"oxygen concentration $O_2$ [$\mu\textrm{molO}_2/\textrm{L}$]")
plt.ylabel(r"depth $z$ [$\textrm{m}$]")

to_save = oxygen_dir / "graphics" / "exports_oxygen_concentration.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

# plt.show()
