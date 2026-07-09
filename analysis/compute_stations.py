from oxygen_model import OxygenDataStation

import pint_csv
from pathlib import Path
import json
import pint
import pandas as pd

import numpy as np

HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_ARGO_ALOHA = HERE / "data" / "argo_aloha.csv"
INPUT_FILE_ARGO_PAPA = HERE / "data" / "argo_papa.csv"
INPUT_FILE_ARGO_PAPSO = HERE / "data" / "argo_papso.csv"

INPUT_FILE_CONSTANTS = HERE / "physical_values.json"
STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

OUTPUT_FILE_LOC = HERE / "graphics"

STATIONS = {
    "aloha": INPUT_FILE_ARGO_ALOHA,
    "papa": INPUT_FILE_ARGO_PAPA,
    "papso": INPUT_FILE_ARGO_PAPSO,
}
DEPTH_BIN_SIZE_SHALLOW = 50
DEPTH_BIN_SIZE_DEEP = 100
DEPTH_BIN_TYPE_SWITCH = 900

TIME_BIN_SIZE = 30
BIN_SIZE_TRAPS = 50

# =========================
# Physical quantities
# =========================

ureg = pint.get_application_registry()

with open(INPUT_FILE_CONSTANTS, "r") as file:
    PHYSICAL_QUANTITIES = json.load(file)


def from_constants(name):
    return PHYSICAL_QUANTITIES[name]["value"]


MOLECULAR_WEIGHT = 12 * ureg("g/mol")
eddy_surface = from_constants("eddy_surface") * ureg("m^2/s")
eddy_quiescent = from_constants("eddy_quiescent") * ureg("m^2/s")
eddy_attenuation = from_constants("eddy_attenuation") * ureg("1/m")

# =========================
# Import and make fits of stations, and compute carbon flux
# =========================

oxygen_data = {
    station: OxygenDataStation(pint_csv.pint_pandas_from_csv(station_path))
    for station, station_path in STATIONS.items()
}

times = {
    "0": 0,
    "365 / 4": 365 / 4,
    "365 / 2": 365 / 2,
    "365 (3 / 4)": 365 * (3 / 4),
}

for station, station_model in oxygen_data.items():

    save_path_oxy_time = HERE / "analysis" / "results" / f"oxygen_prediction_time_argo_{station}.csv"
    save_path_oxy_avg = HERE / "analysis" / "results" / f"oxygen_prediction_avg_argo_{station}.csv"
    save_path_carbon_flux = HERE / "analysis" / "results" / f"carbon_flux_{station}.csv"
    zargs = np.linspace(0, station_model.max_depth, 2000)

    # ============================
    # WARNING! make_fit() with all adjustments is computationaly expensive
    # ============================
    # station_model.make_fit()

    predictions = []

    for label, t in times.items():
        df = station_model.get_depth_series(t, zargs)
        df["time"] = label
        predictions.append(df)

    oxy_prediction = pd.concat(predictions, ignore_index=True)
    average_oxy = station_model.get_average_depth_series(zargs)
    carbon_flux = station_model.compute_flux()

    pint_csv.pint_pandas_to_csv(oxy_prediction, save_path_oxy_time, index=False)
    pint_csv.pint_pandas_to_csv(average_oxy, save_path_oxy_avg, index=False)
    pint_csv.pint_pandas_to_csv(carbon_flux, save_path_carbon_flux, index=False)
