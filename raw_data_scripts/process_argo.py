"""
This scirpt processes ARGO data from raw file to a clean file.
"""

from pathlib import Path
import pandas as pd
import json
from lat_lon_to_utm import degrees_to_utm
import pint
import pint_pandas
import pint_csv

HERE = Path(__file__).parent.parent

INPUT_FILE_CONSTANTS = HERE / "physical_values.json"

INPUT_FILE_PAPA = HERE / "raw_data" / "argo_papa.csv"
INPUT_FILE_ALOHA = HERE / "raw_data" / "argo_aloha.csv"
INPUT_FILE_PAPSO = HERE / "raw_data" / "argo_papso.csv"

OUTPUT_FILE_LOCATION = HERE / "data"

with open(INPUT_FILE_CONSTANTS, "r") as file:
    PHYSICAL_QUANTITIES = json.load(file)


def from_constants(name):
    return PHYSICAL_QUANTITIES[name]["value"]


ureg = pint.get_application_registry()

water_density = PHYSICAL_QUANTITIES["density"]["value"] * ureg(
    PHYSICAL_QUANTITIES["density"]["units"]
)
g = ureg.g0

STATIONS = {
    "aloha": {"file": INPUT_FILE_ALOHA, "utm_zone": 4, "lat": 22.75, "lon": -158},
    "papa": {"file": INPUT_FILE_PAPA, "utm_zone": 6, "lat": 50.1, "lon": -144.9},
    "papso": {"file": INPUT_FILE_PAPSO, "utm_zone": 28, "lat": 50, "lon": -17},
}

# convert pressure to depth, and save only depth, oxygen, date and location

for key, station in STATIONS.items():

    float_data = pd.read_csv(station["file"])

    all_oxygen_df = pd.DataFrame()

    all_oxygen_df["float_id [No Unit]"] = (
        float_data["WMOID"].astype(str) + "_" + float_data["CYCLE_NUMBER"].astype(str)
    )

    all_oxygen_df["eastings [m]"], all_oxygen_df["norhtings [m]"] = degrees_to_utm(
        lat_list=float_data["LATITUDE"],
        lon_list=float_data["LONGITUDE"],
        zone_number=station["utm_zone"],
    )

    all_oxygen_df["station_lat [No Unit]"] = station["lat"]
    all_oxygen_df["station_lon [No Unit]"] = station["lon"]

    station_easting, station_northing = degrees_to_utm(
        lat_list=[station["lat"]],
        lon_list=[station["lon"]],
        zone_number=station["utm_zone"],
    )

    all_oxygen_df["eastings_wrt_station [m]"] = (
        all_oxygen_df["eastings [m]"] - station_easting[0]
    )
    all_oxygen_df["norhtings_wrt_station [m]"] = (
        all_oxygen_df["norhtings [m]"] - station_northing[0]
    )

    all_oxygen_df["zone [No Unit]"] = station["utm_zone"]
    all_oxygen_df["date [No Unit]"] = float_data["DATE"]

    all_oxygen_df = pint_csv.to_pint_quantities(all_oxygen_df)

    all_oxygen_df["depth"] = (
        (float_data["PRES_ADJUSTED"].astype("pint[dbar]")) / (g * water_density)
    ).pint.to("m")

    all_oxygen_df["oxygen"] = (
        float_data["DOXY_ADJUSTED"].astype("pint[mmol/(m^3)]")
    ).pint.to("umol/(m^3)")

    all_oxygen_df = all_oxygen_df[all_oxygen_df["oxygen"].notna()]

    all_oxygen_df = all_oxygen_df[
        (
            (
                all_oxygen_df["eastings_wrt_station"] ** 2
                + all_oxygen_df["norhtings_wrt_station"] ** 2
            )
            ** (1 / 2)
        )
        < (100 * ureg("km"))
    ]

    # all_oxygen_df = all_oxygen_df.sort_values(by="depth")

    save_path = OUTPUT_FILE_LOCATION / f"argo_{key}.csv"
    pint_csv.pint_pandas_to_csv(all_oxygen_df, save_path, index=False)
