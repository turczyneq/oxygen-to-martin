from oneargopy.OneArgo import Argo
from pathlib import Path
import pandas as pd
import json

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent

path_to_physical_quant = oxygen_dir / "physical_values.json"
with open(path_to_physical_quant, "r") as file:
    physical_quantities = json.load(file)

g = physical_quantities["gravity_acceleration"]["value"]
density = physical_quantities["density"]["value"]
dbar_to_pascals = physical_quantities["dbar_to_pascals"]["value"]

# import and save ARGO float data

argo = Argo()

profiles_np = argo.select_profiles(
    lon_lim=[-145, -142], lat_lim=[49, 51], start_date="2018-01-01", type="bgc"
)

float_data = argo.load_float_data(profiles_np, ["PRES", "DOXY"])
to_save_etire_path = oxygen_dir / "data" / "all_data_argo_np.csv"
float_data.to_csv(to_save_etire_path, index=False)


# convert pressure to depth, and save only depth, oxygen and date

all_oxygen_df = pd.DataFrame()

all_oxygen_df["date"] = float_data["DATE"]
all_oxygen_df["depth_[m]"] = (
    float_data["PRES_ADJUSTED"] * dbar_to_pascals / (g * density)
)
all_oxygen_df["oxygen_[umol/L]"] = float_data["DOXY_ADJUSTED"]


to_save_all_oxygen_path = oxygen_dir / "data" / "all_oxygen_argo_np.csv"
all_oxygen_df.to_csv(to_save_all_oxygen_path, index=False)


# convert pressure to depht and save bin averaged data
to_average = float_data[["PRES_ADJUSTED", "DOXY_ADJUSTED"]]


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
    df["bin"] = pd.qcut(df["PRES_ADJUSTED"], q=sections)

    stats = df.groupby("bin", observed=False).agg(["mean", "sem"])

    return stats


oxygen_df_averaged = average_dense(to_average, sections=200)

df_to_save = pd.DataFrame()

df_to_save["depth_[m]"] = oxygen_df_averaged[("PRES_ADJUSTED", "mean")] / 1.027
df_to_save["sigma_depth_[m]"] = oxygen_df_averaged[("PRES_ADJUSTED", "sem")] / 1.027
df_to_save["oxygen_[umol/L]"] = oxygen_df_averaged[("DOXY_ADJUSTED", "mean")]
df_to_save["sigma_oxygen_[umol/L]"] = oxygen_df_averaged[("DOXY_ADJUSTED", "sem")]

to_save = oxygen_dir / "data" / "mean_oxygen_argo_np.csv"
df_to_save.to_csv(to_save, index=False)
