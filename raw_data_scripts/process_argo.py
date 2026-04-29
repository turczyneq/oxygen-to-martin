"""
This scirpt processes ARGO data from raw file to a clean file.
"""

from oneargopy.OneArgo import Argo
from pathlib import Path
import pandas as pd
import json

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent

path_to_physical_quant = oxygen_dir / "physical_values.json"

to_read_path = oxygen_dir / "raw_data" / "argo_2026.csv"

to_save_all_cholorophi_path = oxygen_dir / "data" / "all_chlorophil_argo_np.csv"
to_save_all_oxygen_path = oxygen_dir / "data" / "all_oxygen_argo_np.csv"
to_save_mean_oxy = oxygen_dir / "data" / "mean_oxygen_argo_np.csv"
to_save_mean_chla = oxygen_dir / "data" / "mean_chlorophil_argo_np.csv"

with open(path_to_physical_quant, "r") as file:
    physical_quantities = json.load(file)

g = physical_quantities["gravity_acceleration"]["value"]
density = physical_quantities["density"]["value"]
dbar_to_pascals = physical_quantities["dbar_to_pascals"]["value"]
m3_to_L = physical_quantities["m^3_to_L"]["value"]
mili_to_micro = physical_quantities["mili_to_micro"]["value"]


float_data = pd.read_csv(to_read_path)

# convert pressure to depth, and save only depth, oxygen and date

all_oxygen_df = pd.DataFrame()

all_oxygen_df["date"] = float_data["DATE"]
all_oxygen_df["depth_[m]"] = (
    float_data["PRES_ADJUSTED"] * dbar_to_pascals / (g * density)
)
all_oxygen_df["oxygen_[umol/m^3]"] = float_data["DOXY_ADJUSTED"] * mili_to_micro

all_oxygen_df = all_oxygen_df[all_oxygen_df["oxygen_[umol/m^3]"].notna()]
all_oxygen_df = all_oxygen_df.sort_values(by="depth_[m]")

all_oxygen_df.to_csv(to_save_all_oxygen_path, index=False)

to_average = all_oxygen_df[["depth_[m]", "oxygen_[umol/m^3]"]]


def average_dense(df, sections=80):
    """
    Average data frame with given amount of sections and compute standard deviation of the mean

    Parameters
    ---------
    df: DataFrame
        data to average

    sections: int
        how many sections to average

    Returns
    --------
    DataFrame
        ["PRES_ADJUSTED", "DOXY_ADJUSTED"]
        [["mean", "sem"], ["mean", "sem"]]
    """

    df = df.copy()
    df["bin"] = pd.qcut(df["depth_[m]"], q=sections)

    stats = df.groupby("bin", observed=False).agg(["mean", "sem"])

    return stats


oxygen_df_averaged = average_dense(to_average, sections=200)

df_to_save = pd.DataFrame()

df_to_save["depth_[m]"] = oxygen_df_averaged[("depth_[m]", "mean")]
df_to_save["sigma_depth_[m]"] = oxygen_df_averaged[("depth_[m]", "sem")]
df_to_save["oxygen_[umol/m^3]"] = oxygen_df_averaged[("oxygen_[umol/m^3]", "mean")]
df_to_save["sigma_oxygen_[umol/m^3]"] = oxygen_df_averaged[("oxygen_[umol/m^3]", "sem")]


df_to_save.to_csv(to_save_mean_oxy, index=False)

# convert pressure to depht and save bin averaged chlorophyl data

chla_to_average = pd.DataFrame()

chla_to_average["date"] = float_data["DATE"]
chla_to_average["depth_[m]"] = (
    float_data["PRES_ADJUSTED"] * dbar_to_pascals / (g * density)
)
chla_to_average["chlorophil_[mg/m^3]"] = float_data["CHLA_ADJUSTED"]

chla_to_average = chla_to_average[chla_to_average["chlorophil_[mg/m^3]"].notna()]
chla_to_average = chla_to_average.sort_values(by="depth_[m]")


chla_to_average.to_csv(to_save_all_cholorophi_path, index=False)

chla_to_average = chla_to_average.drop(columns=["date"])

chla_averaged = average_dense(chla_to_average, sections=200)

chla_to_save = pd.DataFrame()

chla_to_save["depth_[m]"] = chla_averaged[("depth_[m]", "mean")]
chla_to_save["sigma_depth_[m]"] = chla_averaged[("depth_[m]", "sem")]
chla_to_save["chlorophil_[mg/m^3]"] = chla_averaged[("chlorophil_[mg/m^3]", "mean")]
chla_to_save["sigma_chlorophil_[mg/m^3]"] = chla_averaged[("chlorophil_[mg/m^3]", "sem")]

chla_to_save.to_csv(to_save_mean_chla, index=False)

print("Saved clean data")
