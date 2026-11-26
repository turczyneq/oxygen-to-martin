"""
This script downloads ARGO float data from the web and saves them to a file.
It takes a while to run.
"""

print("THIS SCRIPT TAKES A LONG TIME TO RUN")
print("ARE YOU SURE?")
input()

from oneargopy.OneArgo import Argo
from pathlib import Path
import pandas as pd

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent

output_path_papa = oxygen_dir / "raw_data" / "argo_papa.csv"
output_path_aloha = oxygen_dir / "raw_data" / "argo_aloha.csv"
output_path_papso = oxygen_dir / "raw_data" / "argo_papso.csv"

# import and save ARGO float data

argo = Argo()

profiles_papa = argo.select_profiles(
    lon_lim=[-147, -143],
    lat_lim=[48, 52],
    start_date="1995-01-01",
    type="bgc",
)

# profiles_aloha = argo.select_profiles(
#     lon_lim=[-160, -156],
#     lat_lim=[20, 25],
#     start_date="1995-01-02",
#     type="bgc",
# )

# profiles_papso = argo.select_profiles(
#     lon_lim=[-19, -16],
#     lat_lim=[48, 52],
#     start_date="1995-01-02",
#     type="bgc",
# )

float_data_papa = argo.load_float_data(profiles_papa, ["TEMP", "PSAL", "PRES", "DOXY"])
float_data_papa.to_csv(output_path_papa, index=False)

print("Saved float data from PAPA station")

# float_data_aloha = argo.load_float_data(profiles_aloha, ["TEMP", "PSAL", "PRES", "DOXY"])
# float_data_aloha.to_csv(output_path_aloha, index=False)

# print("Saved float data from ALOHA station")

# float_data_aloha = argo.load_float_data(profiles_papso, ["TEMP", "PSAL", "PRES", "DOXY"])
# float_data_aloha.to_csv(output_path_papso, index=False)

# print("Saved float data from ALOHA station")
