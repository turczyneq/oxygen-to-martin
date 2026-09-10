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

INPUT_FILE_PAPA = HERE / "raw_data" / "poc_flux_long.csv"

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
    "papa": {"file": INPUT_FILE_PAPA, "epsg_code": 32606, "lat": 50.1, "lon": -144.9},
}

for key, station in STATIONS.items():

    try:
        float_data = pd.read_csv(station["file"])
    except:
        raise ValueError("no raw data")

    float_data = float_data[float_data["Duration [days]"] < 100]

    all_gdf = gpd.GeoDataFrame(
        float_data,
        geometry=gpd.points_from_xy(float_data["Longitude"], float_data["Latitude"]),
        crs="EPSG:4326",
    )
    coords = all_gdf.to_crs(epsg=station["epsg_code"])

    all_gdf["eastings [m]"], all_gdf["northings [m]"] = (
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

    all_gdf["eastings_wrt_station [m]"] = (
        all_gdf["eastings [m]"] - station_easting.iloc[0]
    )
    all_gdf["northings_wrt_station [m]"] = (
        all_gdf["northings [m]"] - station_northing.iloc[0]
    )

    all_gdf["station_lat [No Unit]"] = station["lat"]
    all_gdf["station_lon [No Unit]"] = station["lon"]
    all_gdf["zone [No Unit]"] = station["epsg_code"]
    all_gdf["date_start [No Unit]"] = float_data["Date/Time (Deployed)"]
    all_gdf["date_end [No Unit]"] = float_data["Date/time end (Retrieved)"]
    all_gdf["depth [m]"] = all_gdf["Depth water [m] (Sediment trap deployment depth)"]

    all_gdf = all_gdf[
        [
            "POC flux [mg/m**2/day]",
            "eastings [m]",
            "northings [m]",
            "eastings_wrt_station [m]",
            "northings_wrt_station [m]",
            "station_lat [No Unit]",
            "station_lon [No Unit]",
            "zone [No Unit]",
            "date_start [No Unit]",
            "date_end [No Unit]",
            "depth [m]",
        ]
    ]

    all_gdf = pint_csv.to_pint_quantities(all_gdf)

    all_gdf = all_gdf[
        (
            (
                all_gdf["eastings_wrt_station"] ** 2
                + all_gdf["northings_wrt_station"] ** 2
            )
            ** (1 / 2)
        )
        < (500 * ureg("km"))
    ]

    # =================================================================
    # save
    # =================================================================
    save_path = OUTPUT_FILE_LOCATION / f"sediment_traps_{key}.csv"

    pint_csv.pint_pandas_to_csv(all_gdf, save_path, index=False)
