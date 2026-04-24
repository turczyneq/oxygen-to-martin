"""
This script downloads ARGO float data from the web and saves them to a file.
It takes a while to run.
"""

print("THIS SCRIPT TAKES A LONG TIME TO RUN")
print("ARE YOU SURE?")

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
to_save_etire_path = oxygen_dir / "raw_data" / "all_data_argo_np.csv"
float_data.to_csv(to_save_etire_path, index=False)

print("Saved float data")