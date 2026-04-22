import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.colors as mcolors
import pandas as pd
import cmocean

parent_dir = Path(__file__).parent
tableau = list(mcolors.TABLEAU_COLORS)

path_of_data = parent_dir / "data" / "argo_np_data.csv"

all_argo_data = pd.read_csv(path_of_data)

all_argo_data["DATE"] = pd.to_datetime(all_argo_data["DATE"], format="ISO8601")

all_argo_data = all_argo_data.dropna()
all_argo_data = all_argo_data[all_argo_data['DOXY_ADJUSTED'] > 10]

def average_dense(df, sections=80):
    df = df.copy()
    df["bin"] = pd.qcut(df["PRES_ADJUSTED"], q=sections)

    stats = df.groupby("bin", observed=False).agg(["mean", "sem"])

    return stats

oxygen_by_months = [
    all_argo_data[all_argo_data["DATE"].dt.month == mont] for mont in range(1, 13)
]

average_oxygen_by_months = [
    average_dense(all_argo_data[all_argo_data["DATE"].dt.month == mont][['PRES_ADJUSTED', 'DOXY_ADJUSTED']]) for mont in range(1, 13)
]

fontsize = 20
marker_size = 10
figure_aspect_ratio = 1

cmap = cmocean.cm.thermal
colors = cmap(np.linspace(0, 1, 7))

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

for i, per_month in enumerate(average_oxygen_by_months):
    if i < 6:
        what_color = i
    else:
        what_color = 6 - (i % 6)
    plt.scatter(
        per_month["DOXY_ADJUSTED"],
        per_month["PRES_ADJUSTED"],
        color=colors[what_color],
        s=2,
        # label=f"{i+1}th month",
        rasterized=True,
    )

    plt.scatter(
        [-10],
        [-10],
        color=colors[what_color],
        s=10,
        label=f"{i+1}th month",
        rasterized=True,
    )

# plt.plot(
#     oxygen_df_averaged[('DOXY_ADJUSTED', 'mean')],
#     oxygen_df_averaged[('PRES_ADJUSTED', 'mean')],
#     c=tableau[3],
#     label=r"mean concentration",
#     lw=3,
#     zorder=1,
# )

# plt.errorbar(
#     oxygen_df_averaged[('DOXY_ADJUSTED', 'mean')],
#     oxygen_df_averaged[('PRES_ADJUSTED', 'mean')],
#     xerr=oxygen_df_averaged[('DOXY_ADJUSTED', 'sem')],
#     yerr=oxygen_df_averaged[('PRES_ADJUSTED', 'sem')],
#     c=tableau[3],
#     # s=5,
#     fmt="o",
#     # ec="k",
#     zorder=2,
# )

plt.legend(loc=(0.01, 0.7), frameon=False, ncols=2, fontsize=fontsize)

plt.ylim(5, 2200)
plt.xlim(0, 330)
plt.yscale("log")
plt.gca().invert_yaxis()

plt.xlabel(r"oxygen concentration $O_2$ [$\mu\textrm{molO}_2/\textrm{L}$]")
plt.ylabel(r"depth $z$ [$\textrm{m}$]")

to_save = parent_dir / "graphics" / "argo_seasonal_oxygen_concentration.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)
