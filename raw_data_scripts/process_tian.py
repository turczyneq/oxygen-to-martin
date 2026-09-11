from pathlib import Path
import pandas as pd
import geopandas as gpd
import json
import pint
import pint_pandas
import pint_csv

HERE = Path(__file__).parent.parent

INPUT_FILE_CONSTANTS = HERE / "physical_values.json"

INPUT_FILE = HERE / "raw_data" / "tian_2024.csv"

OUTPUT_FILE_LOCATION = HERE / "raw_data" / "poc_flux"

with open(INPUT_FILE_CONSTANTS, "r") as file:
    PHYSICAL_QUANTITIES = json.load(file)


def from_constants(name):
    return PHYSICAL_QUANTITIES[name]["value"]


ureg = pint.get_application_registry()

water_density = PHYSICAL_QUANTITIES["density"]["value"] * ureg(
    PHYSICAL_QUANTITIES["density"]["units"]
)
g = ureg.g0


carbon_flux_data = pd.read_csv(INPUT_FILE)

df_to_export = pd.DataFrame()

df_to_export["date [No Unit]"] = carbon_flux_data["Year"]
df_to_export["depth [m]"] = carbon_flux_data["Trap depth (m)"]
df_to_export["carbon_flux [mg/m^2/day]"] = carbon_flux_data["POC flux (mgC m-2d-1)"]
df_to_export["source [No Unit]"] = carbon_flux_data["References"]

df_to_export["type [No Unit]"] = "sediment"

df_to_export = pint_csv.to_pint_quantities(df_to_export)

save_path = OUTPUT_FILE_LOCATION / "poc_flux_tian_2024.csv"
pint_csv.pint_pandas_to_csv(df_to_export, save_path, index=False)
