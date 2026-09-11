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

INPUT_FILE = HERE / "raw_data" / "mouw_2016.csv"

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
carbon_flux_data["Reference"] = carbon_flux_data["Reference"].ffill()

# -----
# set data for papa
# -----

crs_papa, epsg_papa, lat, lon = "EPSG:4326", 32606, 50.1, -144.9

# =================================================================
# get  northings and eastings
# =================================================================
carbon_flux_df = pd.DataFrame()

carbon_flux_gdf = gpd.GeoDataFrame(
    carbon_flux_data,
    geometry=gpd.points_from_xy(
        carbon_flux_data["Longitude"], carbon_flux_data["Latitude"]
    ),
    crs=crs_papa,
)
coords = carbon_flux_gdf.to_crs(epsg=epsg_papa)

carbon_flux_data["eastings [m]"], carbon_flux_data["northings [m]"] = (
    coords.geometry.x,
    coords.geometry.y,
)
station_loc_df = pd.DataFrame({"lat": [lat], "lon": [lon]})
station_loc_gdf = gpd.GeoDataFrame(
    station_loc_df,
    geometry=gpd.points_from_xy(station_loc_df["lon"], station_loc_df["lat"]),
    crs=crs_papa,
)
coords_station = station_loc_gdf.to_crs(epsg=epsg_papa)
station_easting, station_northing = (
    coords_station.geometry.x,
    coords_station.geometry.y,
)

carbon_flux_data["eastings_wrt_station [m]"] = (
    carbon_flux_data["eastings [m]"] - station_easting.iloc[0]
)
carbon_flux_data["northings_wrt_station [m]"] = (
    carbon_flux_data["northings [m]"] - station_northing.iloc[0]
)

# =================================================================
# select circle with 100 km around station
# =================================================================

carbon_flux_data = carbon_flux_data[
    (
        (
            carbon_flux_data["eastings_wrt_station [m]"] ** 2
            + carbon_flux_data["northings_wrt_station [m]"] ** 2
        )
        ** (1 / 2)
    )
    < (100e3)
]

# =================================================================
# take quantities
# =================================================================

papa_carbon_flux = pd.DataFrame()

papa_carbon_flux["date [No Unit]"] = carbon_flux_data["Date/Time (Deployed)"]
papa_carbon_flux["depth [m]"] = carbon_flux_data[
    "Depth water [m] (Sediment trap deployment depth)"
]
(
    papa_carbon_flux["eastings_wrt_station [m]"],
    papa_carbon_flux["northings_wrt_station [m]"],
    papa_carbon_flux["latitude [No Unit]"],
    papa_carbon_flux["longitude [No Unit]"],
) = (
    carbon_flux_data["eastings_wrt_station [m]"],
    carbon_flux_data["northings_wrt_station [m]"],
    carbon_flux_data["Latitude"],
    carbon_flux_data["Longitude"],
)
papa_carbon_flux["carbon_flux [mg/m^2/day]"] = carbon_flux_data["POC flux [mg/m**2/day]"]
papa_carbon_flux["carbon_flux_se [mg/m^2/day]"] = carbon_flux_data["POC flux std dev [±]"]

papa_carbon_flux["type [No Unit]"] = carbon_flux_data["Type (Data type)"]
papa_carbon_flux["source [No Unit]"] = carbon_flux_data["Reference"]

papa_carbon_flux = papa_carbon_flux[papa_carbon_flux["carbon_flux [mg/m^2/day]"].notna()]

papa_carbon_flux = pint_csv.to_pint_quantities(papa_carbon_flux)

# =================================================================
# save
# =================================================================
save_path = OUTPUT_FILE_LOCATION / "poc_flux_mouw_2016.csv"
pint_csv.pint_pandas_to_csv(papa_carbon_flux, save_path, index=False)
