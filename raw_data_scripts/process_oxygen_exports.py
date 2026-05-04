import numpy as np
from pathlib import Path
import pandas as pd
import json

import sb_to_pint
import pint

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

ureg = pint.get_application_registry()

water_density = physical_quantities["density"]["value"] * ureg(physical_quantities["density"]["units"])
g = ureg.g0 # standard_gravity

imp_aanderaa = sb_to_pint.pint_from_sb_path(aanderaa_raw_path)
imp_aanderaa["oxygen"] = imp_aanderaa["oxygen_kg"] * water_density
imp_aanderaa["depth"] = (imp_aanderaa["pressure"] / (water_density  * g)).pint.to('m')

raise NotImplementedError

imp_seabird = sb_to_pint.pint_from_sb_path(aanderaa_raw_path)
imp_seabird = imp_seabird[["depth","oxygen_kg"]]

imp_winkler = sb_to_pint.pint_from_sb_path(winkler_raw_path)
imp_winkler = imp_winkler[["depth","oxygen_kg"]]

pd.read_csv()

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
        "sigma_depth_[m]",
        "oxygen_[umol/L]",
        "sigma_oxygen_[umol/L]",
    ],
)

mean_oxygen_df.to_csv(mean_oxygen_path, index=False)
