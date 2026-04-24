import numpy as np
from pathlib import Path
import pandas as pd
import json

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent

path_to_physical_quant = oxygen_dir / "physical_values.json"

aanderaa_raw_path = oxygen_dir / "raw_data" / "aanderaa_2018.sb"
seabird_raw_path = oxygen_dir / "raw_data" / "seabird_2018.sb"
winkler_raw_path = oxygen_dir / "raw_data" / "winkler_2018.sb"

aanderaa_clean_path = oxygen_dir / "data" / "oxygen_exports_np_2018_aanderaa.csv"
seabird_clean_path = oxygen_dir / "data" / "oxygen_exports_np_2018_seabird.csv"
winkler_clean_path = oxygen_dir / "data" / "oxygen_exports_np_2018_winkler.csv"

mean_oxygen_path = oxygen_dir / "data" / "mean_oxygen_exports_np_2018.csv"

with open(path_to_physical_quant, "r") as file:
    physical_quantities = json.load(file)

g = physical_quantities["gravity_acceleration"]["value"]
density = physical_quantities["density"]["value"]
ml_to_umol = physical_quantities["ml_to_umol_O2"]["value"]
dbar_to_pascals = physical_quantities["dbar_to_pascals"]["value"]

def process_file(file_path, skip_rows, col_indices, transform_func, to_save):
    results = []
    if not file_path.exists():
        raise ValueError(f"file not found {file_path}")        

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

    df = pd.DataFrame(data, columns=["depth_[m]", "oxygen_[umol/L]"])
    df.to_csv(to_save, index=False)

    return None

imp_aanderaa = process_file(
    aanderaa_raw_path,
    45,
    [4, -1],
    lambda v: [(v[0] * dbar_to_pascals) / (density * g), v[1] * density * 10 ** (-3)],
    aanderaa_clean_path,
)

imp_seabird = process_file(
    seabird_raw_path,
    42,
    [4, -1],
    lambda v: [(v[0] * dbar_to_pascals) / (density * g), v[1] * density * 10 ** (-3)],
    seabird_clean_path,
)

imp_winkler = process_file(
    winkler_raw_path,
    39,
    [10, -3],
    lambda v: [v[0], (ml_to_umol * v[1]) * density * 10 ** (-3)],
    winkler_clean_path,
)


oxygen_aanderaa = np.loadtxt(aanderaa_clean_path, delimiter=",", skiprows=1)
oxygen_seabird = np.loadtxt(seabird_clean_path, delimiter=",", skiprows=1)
oxygen_winkler = np.loadtxt(winkler_clean_path, delimiter=",", skiprows=1)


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


all_data_shallow = np.concatenate(
    (oxygen_aanderaa, oxygen_seabird, oxygen_winkler), axis=0
)
all_data_shallow = all_data_shallow[all_data_shallow[:, 0] < 200]
all_data_shallow = all_data_shallow[all_data_shallow[:, 0].argsort()]

shallow_oxygen = average_dense(all_data_shallow, sections=80)
deep_oxygen = average_sparse(oxygen_winkler[oxygen_winkler[:, 0] > 200])

mean_oxygen = np.concatenate((shallow_oxygen, deep_oxygen), axis=0)
mean_oxygen = mean_oxygen[mean_oxygen[:, 0].argsort()]

mean_oxygen_df = pd.DataFrame(
    mean_oxygen,
    columns=[
        "depth_[m]",
        "oxygen_[umol/L]",
        "oxygen_[umol/L]",
        "sigma_oxygen_[umol/L]",
    ],
)

mean_oxygen_df.to_csv(mean_oxygen_path, index=False)
