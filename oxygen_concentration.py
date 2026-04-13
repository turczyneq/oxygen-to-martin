import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import groupby
import matplotlib.colors as mcolors
import pandas as pd

tableau = list(mcolors.TABLEAU_COLORS)

parent_dir = Path(__file__).parent

"""
The following data are from EXPORTS 2018 cruise from North Pacyfic, with three independent oxygen measurements. (https://seabass.gsfc.nasa.gov/cruise/EXPORTSNP).
To unify measurements depth is presented in meters (conversion factor 0.993 m/dPa) and oxygen concentration in umol/L (conversion factor 43.4859 umol/L / ml/L and 0.97371 umol/L / ml/kg).
"""

base_path = parent_dir / "data"
filnam = sorted(base_path.glob("*.sb"))


def process_file(file_path, skip_rows, col_indices, transform_func, to_save):
    results = []
    if not file_path.exists():
        return results

    with file_path.open("r") as f:
        for _ in range(skip_rows):
            next(f, None)

        for line in f:
            parts = [p.strip() for p in line.split(",")]

            try:
                actual_indices = [i if i >= 0 else len(parts) + i for i in col_indices]

                if all(0 <= i < len(parts) for i in actual_indices):
                    vals = [float(parts[i]) for i in actual_indices]
                    results.append(transform_func(vals))
            except ValueError:
                continue

    data = np.array(sorted(results, key=lambda x: x[0]))

    data = data[data[:, 0] > 0]
    data = data[data[:, 1] > 0]

    np.savetxt(
        to_save,
        data,
        delimiter=",",
        header="mean depht [m], mean oxygen concentration [umol/L]",
    )

    return None


oxygen_path_1 = parent_dir / "data" / "oxygen_exports_np_2018_1.csv"
oxygen_path_2 = parent_dir / "data" / "oxygen_exports_np_2018_2.csv"
oxygen_path_3 = parent_dir / "data" / "oxygen_exports_np_2018_3.csv"

imp1 = process_file(
    filnam[0],
    45,
    [4, -2],
    lambda v: [(v[0] * 10**4) / (1027 * 9.81), v[1]],
    oxygen_path_1,
)

imp2 = process_file(
    filnam[1],
    42,
    [4, -1],
    lambda v: [(v[0] * 10**4) / (1027 * 9.81), v[1] / 1.027],
    oxygen_path_2,
)

imp3 = process_file(
    filnam[2],
    39,
    [10, -3],
    lambda v: [v[0], (44.66 * v[1]) / 1.027],
    oxygen_path_3,
)


oxygen_1 = np.loadtxt(oxygen_path_1, delimiter=",", skiprows=1)
oxygen_2 = np.loadtxt(oxygen_path_2, delimiter=",", skiprows=1)
oxygen_3 = np.loadtxt(oxygen_path_3, delimiter=",", skiprows=1)

all_data_shallow = np.concatenate((oxygen_1, oxygen_2, oxygen_3), axis=0)
all_data_shallow = all_data_shallow[all_data_shallow[:, 0] < 200]
all_data_shallow = all_data_shallow[all_data_shallow[:, 0].argsort()]


def average_dense(data, sections=80):
    df = pd.DataFrame(data, columns=["x", "y"])

    df["bin"] = pd.cut(df["x"], bins=sections)

    stats = df.groupby("bin", observed=False).agg(
        ["mean", lambda x: x.std() / np.sqrt(len(x))]
    )

    return stats.to_numpy()


def average_sparse(dat, forcedsplit=20):
    data = dat[dat[:, 0].argsort()]
    x = data[:, 0]

    # Identify indices where relative change > 10%
    rel_diff = np.diff(x) / x[1:]
    jump_pts = np.where(rel_diff > 0.1)[0] + 1

    groups = np.split(data, jump_pts)

    final_blocks = []
    for g in groups:
        n = len(g)
        # If lenght of group is to big, split it to forcedsplit
        if n > 2 * forcedsplit:

            num_chunks = n // forcedsplit

            sub_splits = [
                g[i * forcedsplit : (i + 1) * forcedsplit]
                for i in range(num_chunks - 1)
            ]
            sub_splits.append(g[(num_chunks - 1) * forcedsplit :])
            final_blocks.extend(sub_splits)
        else:
            final_blocks.append(g)

    def summarize(block):
        # If amount in group is 1, leave it be
        if len(block) == 1:
            return [block[0, 0], 0, block[0, 1], 0]

        # compute mean and standard deviation of the mean
        means = np.mean(block, axis=0)
        sems = np.std(block, axis=0, ddof=1) / np.sqrt(len(block))
        return [means[0], sems[0], means[1], sems[1]]

    return np.array([summarize(b) for b in final_blocks])


shallow_oxygen = average_dense(all_data_shallow, sections=80)
deep_oxygen = average_sparse(oxygen_3[oxygen_3[:, 0] > 200])

mean_oxygen = np.concatenate((shallow_oxygen, deep_oxygen), axis=0)
mean_oxygen = mean_oxygen[mean_oxygen[:, 0].argsort()]

data_path = parent_dir / "data" / "mean_oxygen_exports_np_2018.csv"
np.savetxt(
    data_path,
    mean_oxygen,
    delimiter=",",
    header="mean depht [m], uncertainty of depth [m], mean oxygen concentration [umolO_2/L], uncertainty of oxygen concentration [umolO_2/L]",
)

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
    oxygen_1[:, 1],
    oxygen_1[:, 0],
    c=tableau[0],
    s=1,
    rasterized=True,
)

plt.scatter(
    oxygen_2[:, 1],
    oxygen_2[:, 0],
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

plt.scatter(oxygen_3[:, 1], oxygen_3[:, 0], c=tableau[2], label=r"winkler survey")

plt.plot(
    mean_oxygen[:, 2],
    mean_oxygen[:, 0],
    c=tableau[3],
    label=r"mean concentration",
    lw=3,
    zorder=1,
)

plt.scatter(
    mean_oxygen[:, 2],
    mean_oxygen[:, 0],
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

plt.xlabel(r"POC flux $\mathcal{F}_O$ [$\textrm{mmolC}/(\textrm{m}^2\textrm{s})$]")
plt.ylabel(r"depth $z$ [$\textrm{m}$]")

to_save = parent_dir / "graphics" / "concentration.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

# plt.show()
