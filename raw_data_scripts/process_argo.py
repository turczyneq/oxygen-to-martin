"""
This scirpt processes ARGO data from raw file to a clean file.
"""

from pathlib import Path
import pandas as pd
import geopandas as gpd
import json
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
    "aloha": {"file": INPUT_FILE_ALOHA, "epsg_code": 32604, "lat": 22.75, "lon": -158},
    "papa": {"file": INPUT_FILE_PAPA, "epsg_code": 32606, "lat": 50.1, "lon": -144.9},
    "papso": {"file": INPUT_FILE_PAPSO, "epsg_code": 32628, "lat": 50, "lon": -17},
}

# convert pressure to depth, and save only depth, oxygen, date and location

for key, station in STATIONS.items():

    try:
        float_data = pd.read_csv(station["file"])
    except:
        raise ValueError(
            "no raw argo data, import it by running raw_data_scripts/download_argo.py"
        )

    # =================================================================
    # skip floats that don't know where they are or didn't measure oxy
    # =================================================================
    mask = float_data["POSITION_QC"] < 4
    float_data = float_data[mask]

    float_data = float_data[float_data["DOXY_ADJUSTED"].notna()]

    # =================================================================
    # get float id, northings, eastings and lat, lon, zone and date
    # =================================================================
    all_oxygen_df = pd.DataFrame()

    float_data["float_id"] = (
        float_data["WMOID"].astype(str) + "_" + float_data["CYCLE_NUMBER"].astype(str)
    )
    all_oxygen_df["float_id [No Unit]"] = float_data["float_id"]

    all_oxygen_gdf = gpd.GeoDataFrame(
        float_data,
        geometry=gpd.points_from_xy(float_data["LONGITUDE"], float_data["LATITUDE"]),
        crs="EPSG:4326",
    )
    coords = all_oxygen_gdf.to_crs(epsg=station["epsg_code"])

    all_oxygen_df["eastings [m]"], all_oxygen_df["northings [m]"] = (
        coords.geometry.x,
        coords.geometry.y,
    )
    station_loc_df = pd.DataFrame({"lat": [station["lat"]], "lon": [station["lon"]]})
    station_loc_gdf = gpd.GeoDataFrame(
        station_loc_df,
        geometry=gpd.points_from_xy(station_loc_df["lon"], station_loc_df["lat"]),
        crs="EPSG:4326",
    )
    coords_station = station_loc_gdf.to_crs(epsg=station["epsg_code"])
    station_easting, station_northing = (
        coords_station.geometry.x,
        coords_station.geometry.y,
    )

    all_oxygen_df["eastings_wrt_station [m]"] = (
        all_oxygen_df["eastings [m]"] - station_easting.iloc[0]
    )
    all_oxygen_df["northings_wrt_station [m]"] = (
        all_oxygen_df["northings [m]"] - station_northing.iloc[0]
    )

    all_oxygen_df["station_lat [No Unit]"] = station["lat"]
    all_oxygen_df["station_lon [No Unit]"] = station["lon"]
    all_oxygen_df["zone [No Unit]"] = station["epsg_code"]
    all_oxygen_df["date [No Unit]"] = float_data["DATE"]

    all_oxygen_df = pint_csv.to_pint_quantities(all_oxygen_df)

    # =================================================================
    # get depth TODO
    # =================================================================
    all_oxygen_df["depth"] = (
        (float_data["PRES_ADJUSTED"].astype("pint[dbar]")) / (g * water_density)
    ).pint.to("m")

    # =================================================================
    # take oxy and select circle with 100 km around station
    # =================================================================
    all_oxygen_df["oxygen"] = (
        float_data["DOXY_ADJUSTED"].astype("pint[mmol/(m^3)]")
    ).pint.to("umol/(m^3)")

    all_oxygen_df_500 = all_oxygen_df[
        (
            (
                all_oxygen_df["eastings_wrt_station"] ** 2
                + all_oxygen_df["northings_wrt_station"] ** 2
            )
            ** (1 / 2)
        )
        < (500 * ureg("km"))
    ]

    all_oxygen_df = all_oxygen_df[
        (
            (
                all_oxygen_df["eastings_wrt_station"] ** 2
                + all_oxygen_df["northings_wrt_station"] ** 2
            )
            ** (1 / 2)
        )
        < (100 * ureg("km"))
    ]

    # =================================================================
    # save
    # =================================================================
    save_path = OUTPUT_FILE_LOCATION / f"argo_{key}.csv"
    save_path_500 = OUTPUT_FILE_LOCATION / f"argo_{key}_500.csv"

    pint_csv.pint_pandas_to_csv(all_oxygen_df, save_path, index=False)
    pint_csv.pint_pandas_to_csv(all_oxygen_df_500, save_path_500, index=False)
