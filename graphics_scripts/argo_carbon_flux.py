import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.colors as mcolors
import pandas as pd
import numpy as np

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent
tableau = list(mcolors.TABLEAU_COLORS)

path_of_carbon_flux = oxygen_dir / "results" / "carbon_flux_no_phot_argo.csv"
carbon_flux = pd.read_csv(path_of_carbon_flux)

sediment_flux_path = oxygen_dir / "data" / "poc_flux_estapa_2020.csv"
sediment_flux = pd.read_csv(sediment_flux_path, delimiter=",")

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
    carbon_flux["carbon_flux_[umol/(m2 s)]"],
    carbon_flux["depth_[m]"],
    c=tableau[0],
    s=1,
    rasterized=True,
    label=r"all data of concentration",
)

plt.errorbar(
    sediment_flux["poc_flux_[mmolC/(m^2_s)]"] * 1e3,
    sediment_flux["depth_[m]"],
    xerr=sediment_flux["poc_flux_uncertainty_[mmolC/(m^2_s)]"] * 1e3,
    yerr=sediment_flux["depth_uncertainty_[m]"],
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
# plt.yscale("log")
plt.gca().invert_yaxis()

plt.xlabel(r"oxygen concentration $O_2$ [$\mu\textrm{molO}_2/\textrm{L}$]")
plt.ylabel(r"depth $z$ [$\textrm{m}$]")

to_save = oxygen_dir / "graphics" / "argo_flux.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)
