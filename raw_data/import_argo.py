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
m3_to_L = physical_quantities["m^3_to_L"]["value"]

# import and save ARGO float data

argo = Argo()

profiles_np = argo.select_profiles(
    lon_lim=[-145, -142], lat_lim=[49, 51], start_date="2018-01-01", type="bgc"
)

float_data = argo.load_float_data(profiles_np, ["PRES", "DOXY", "CHLA"])
to_save_etire_path = oxygen_dir / "data" / "all_data_argo_np.csv"
float_data.to_csv(to_save_etire_path, index=False)


# convert pressure to depth, and save only depth, oxygen and date

all_oxygen_df = pd.DataFrame()

all_oxygen_df["date"] = float_data["DATE"]
all_oxygen_df["depth_[m]"] = (
    float_data["PRES_ADJUSTED"] * dbar_to_pascals / (g * density)
)
all_oxygen_df["oxygen_[umol/L]"] = float_data["DOXY_ADJUSTED"]

all_oxygen_df = all_oxygen_df[all_oxygen_df["oxygen_[umol/L]"].notna()]
all_oxygen_df = all_oxygen_df.sort_values(by="depth_[m]")

to_save_all_oxygen_path = oxygen_dir / "data" / "all_oxygen_argo_np.csv"
all_oxygen_df.to_csv(to_save_all_oxygen_path, index=False)


# convert pressure to depht and save bin averaged oxygen data
to_average = all_oxygen_df[["depth_[m]", "oxygen_[umol/L]"]]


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
df_to_save["oxygen_[umol/L]"] = oxygen_df_averaged[("oxygen_[umol/L]", "mean")]
df_to_save["sigma_oxygen_[umol/L]"] = oxygen_df_averaged[("oxygen_[umol/L]", "sem")]

to_save = oxygen_dir / "data" / "mean_oxygen_argo_np.csv"
df_to_save.to_csv(to_save, index=False)

# convert pressure to depht and save bin averaged chlorophyl data

chla_to_average = pd.DataFrame()

chla_to_average["date"] = float_data["DATE"]
chla_to_average["depth_[m]"] = (
    float_data["PRES_ADJUSTED"] * dbar_to_pascals / (g * density)
)
chla_to_average["chlorophil_[mg/L]"] = float_data["CHLA_ADJUSTED"] / m3_to_L

chla_to_average = chla_to_average[chla_to_average["chlorophil_[mg/L]"].notna()]
chla_to_average = chla_to_average.sort_values(by="depth_[m]")

to_save_all_cholorophi_path = oxygen_dir / "data" / "all_chlorophil_argo_np.csv"
chla_to_average.to_csv(to_save_all_cholorophi_path, index=False)

chla_averaged = average_dense(chla_to_average, sections=200)

chla_to_save = pd.DataFrame()

chla_to_save["depth_[m]"] = chla_averaged[("depth_[m]", "mean")]
chla_to_save["sigma_depth_[m]"] = chla_averaged[("depth_[m]", "sem")]
chla_to_save["chlorophil_[mg/L]"] = chla_averaged[("chlorophil_[mg/L]", "mean")]
chla_to_save["sigma_chlorophil_[mg/L]"] = chla_averaged[("chlorophil_[mg/L]", "sem")]

to_save = oxygen_dir / "data" / "mean_chlorophil_argo_np.csv"
chla_to_save.to_csv(to_save, index=False)
