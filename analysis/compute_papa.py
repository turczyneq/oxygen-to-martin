import modeling_oxygen as oxy

import pint_csv
from pathlib import Path
import json
import pint
import pandas as pd

import numpy as np

HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_ARGO_PAPA = HERE / "data" / "argo_papa.csv"

INPUT_FILE_CONSTANTS = HERE / "physical_values.json"
STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

OUTPUT_FILE_LOC = HERE / "analysis" / "results"
AVERAGE_OXYGEN_OUTPUT = OUTPUT_FILE_LOC / "average_days_argo.csv"
CARBON_FLUX_OUTPUT = OUTPUT_FILE_LOC / f"carbon_flux_argo.csv"
SEAZONALITY_OUTPUT = OUTPUT_FILE_LOC / f"log_seazonality_argo.csv"
SEAZONAL_PREDICTION = OUTPUT_FILE_LOC / "seazonal_prediction.csv"

# =========================
# Physical quantities
# =========================

ureg = pint.get_application_registry()

with open(INPUT_FILE_CONSTANTS, "r") as file:
    PHYSICAL_QUANTITIES = json.load(file)


def from_constants(name):
    return PHYSICAL_QUANTITIES[name]["value"] * ureg(PHYSICAL_QUANTITIES[name]["units"])


MOLECULAR_WEIGHT = 12 * ureg("g/mol")
eddy_unit = ureg("m^2/s")
eddy_surface = from_constants("eddy_surface")
eddy_surface_sem = from_constants("eddy_surface_sem")
eddy_quiescent = from_constants("eddy_quiescent")
eddy_quiescent_sem = from_constants("eddy_quiescent_sem")
eddy_attenuation = from_constants("eddy_attenuation")

# =========================
# Import and make fits of argo, and compute carbon flux
# =========================

times = {"jan": 0.0, "apr": 365 / 4, "jul": 365 / 2, "oct": 365 * (3 / 4)}

papa_df_raw = pint_csv.pint_pandas_from_csv(INPUT_FILE_ARGO_PAPA)
papa_df, info_dict = oxy._prepare_data(papa_df_raw)

units_dict = {
    "oxygen": papa_df_raw["oxygen"].pint.units,
    "depth": papa_df_raw["depth"].pint.units,
}

papa_oxygen, X = oxy.make_fit(papa_df, info_dict)

zargs = np.linspace(0, 2000, 1500)
zargs_small = np.linspace(0, 2000, 500)
zargs_boot = np.logspace(np.log10(10), np.log10(2000), 300)
targs = np.linspace(0, 365, 365)
z_depths = np.array([15, 75, 225, 500])

# different_times = {}
# for key, t in times.items():
#     different_times[key] = oxy.get_depth_series_exponentiated(
#         papa_oxygen, X, info_dict, t, zargs
#     )
#     different_times[key] = oxy.assign_units(different_times[key], units_dict)

# seazonality = oxy.bootstrap_seasonality(papa_df_raw, zargs_boot)

sezonal_prediction = oxy.get_depth_series_exponentiated(
    papa_oxygen, X, info_dict, targs, z_depths
)
sezonal_prediction = oxy.assign_units(sezonal_prediction, units_dict)

average_depth = oxy.get_average_series(papa_oxygen, X, info_dict, zargs_small)
average_depth = oxy.assign_units(average_depth, units_dict)

carbon_flux = oxy.bootstrap_flux(papa_df_raw, info_dict, units_dict, how_many=1000)
# carbon_flux = oxy.compute_flux(papa_oxygen, X, info_dict, units_dict)

# for key, data in different_times.items():
#     to_save = OUTPUT_FILE_LOC / f"{key}_argo.csv"
#     pint_csv.pint_pandas_to_csv(data, to_save, index=False)

pint_csv.pint_pandas_to_csv(sezonal_prediction, SEAZONAL_PREDICTION, index=False)
pint_csv.pint_pandas_to_csv(average_depth, AVERAGE_OXYGEN_OUTPUT, index=False)
pint_csv.pint_pandas_to_csv(carbon_flux, CARBON_FLUX_OUTPUT, index=False)
# pint_csv.pint_pandas_to_csv(seazonality, SEAZONALITY_OUTPUT, index=False)
