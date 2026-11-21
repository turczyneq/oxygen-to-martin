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

OUTPUT_FILE_LOC = HERE / "analysis" / "results"
SENSITIVITY_ANALYSIS_SURFACE = OUTPUT_FILE_LOC / "vary_surface_diffusivity.csv"
SENSITIVITY_ANALYSIS_QUIESCENT = OUTPUT_FILE_LOC / "vary_quiescent_diffusivity.csv"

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

papa_df_raw = pint_csv.pint_pandas_from_csv(INPUT_FILE_ARGO_PAPA)
papa_df, info_dict = oxy._prepare_data(papa_df_raw)

units_dict = {
    "oxygen": papa_df_raw["oxygen"].pint.units,
    "depth": papa_df_raw["depth"].pint.units,
}

papa_oxygen, X = oxy.make_fit(papa_df, info_dict)

surface_list = np.logspace(np.log10(2e-4), np.log10(3e-3), 40)
ii = np.searchsorted(surface_list, float(eddy_surface / eddy_unit))
surface_list = np.insert(surface_list, ii, float(eddy_surface / eddy_unit))

test_surface_diffusivity = pd.DataFrame()
for eddy_surf in surface_list:
    temp = (
        oxy.compute_flux(
            papa_oxygen,
            X,
            info_dict,
            units_dict,
            eddy_surface=eddy_surf * eddy_unit,
            eddy_quiescent=eddy_quiescent,
            eddy_attenuation=eddy_attenuation,
        )
    )[["depth", "transfer_efficiency", "transfer_efficiency_sem_pure_oxy"]]
    temp["eddy_surface"] = eddy_surf
    test_surface_diffusivity = pd.concat(
        [test_surface_diffusivity, temp], ignore_index=True
    )
test_surface_diffusivity["eddy_surface"] = test_surface_diffusivity[
    "eddy_surface"
].astype(f"pint[m^2/s]")


deep_list = np.logspace(np.log10(2e-6), np.log10(8e-5), 40)
ii = np.searchsorted(deep_list, float(eddy_quiescent / eddy_unit))
deep_list = np.insert(deep_list, ii, float(eddy_quiescent / eddy_unit))

test_quiescent_diffusivity = pd.DataFrame()
for eddy_quiesc in deep_list:
    temp = (
        oxy.compute_flux(
            papa_oxygen,
            X,
            info_dict,
            units_dict,
            eddy_surface=eddy_surface,
            eddy_quiescent=eddy_quiesc * eddy_unit,
            eddy_attenuation=eddy_attenuation,
        )
    )[["depth", "transfer_efficiency", "transfer_efficiency_sem_pure_oxy"]]
    temp["eddy_surface"] = eddy_quiesc
    test_quiescent_diffusivity = pd.concat(
        [test_quiescent_diffusivity, temp], ignore_index=True
    )
test_quiescent_diffusivity["eddy_quiescent"] = test_quiescent_diffusivity[
    "eddy_surface"
].astype(f"pint[m^2/s]")


pint_csv.pint_pandas_to_csv(
    test_surface_diffusivity, SENSITIVITY_ANALYSIS_SURFACE, index=False
)
pint_csv.pint_pandas_to_csv(
    test_quiescent_diffusivity, SENSITIVITY_ANALYSIS_QUIESCENT, index=False
)
