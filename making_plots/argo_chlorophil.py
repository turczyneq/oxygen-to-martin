import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.colors as mcolors
import pandas as pd
import json

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent
tableau = list(mcolors.TABLEAU_COLORS)

path_of_all_argo = oxygen_dir / "data" / "all_chlorophil_argo_np.csv"
oxygen_argo_all = pd.read_csv(path_of_all_argo)

path_of_average_argo = oxygen_dir / "data" / "mean_chlorophil_argo_np.csv"
oxygen_argo_averaged = pd.read_csv(path_of_average_argo)


path_to_physical_quant = oxygen_dir / "physical_values.json"
with open(path_to_physical_quant, "r") as file:
    physical_quantities = json.load(file)

chlorophil_activity = physical_quantities["chlorophil_activity"]["value"]
mg_to_umol_C = physical_quantities["mg_to_umol_C"]["value"]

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
    oxygen_argo_all["chlorophil_[mg/L]"],
    oxygen_argo_all["depth_[m]"],
    c=tableau[0],
    s=1,
    rasterized=True,
    label=r"all data of concentration",
)

plt.plot(
    oxygen_argo_averaged["chlorophil_[mg/L]"],
    oxygen_argo_averaged["depth_[m]"],
    c=tableau[3],
    lw=3,
    zorder=1,
)

plt.errorbar(
    oxygen_argo_averaged["chlorophil_[mg/L]"],
    oxygen_argo_averaged["depth_[m]"],
    xerr=oxygen_argo_averaged["sigma_chlorophil_[mg/L]"]
    * chlorophil_activity
    * mg_to_umol_C,
    yerr=oxygen_argo_averaged["sigma_depth_[m]"],
    c=tableau[3],
    # s=5,
    fmt="o",
    label=r"mean concentration",
    # ec="k",
    zorder=2,
)

plt.legend(loc=(0.5, 0.3), frameon=False, fontsize=fontsize)

plt.ylim(5, 2200)
# plt.xlim(0, 330)
plt.yscale("log")
plt.xscale("log")
plt.gca().invert_yaxis()

plt.xlabel(r"photosynthesis maximal activity \textit{Chl} [$\textrm{mg}/\textrm{L}$]")
plt.ylabel(r"depth $z$ [$\textrm{m}$]")

to_save = oxygen_dir / "graphics" / "argo_chlorophil_concentration.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)
