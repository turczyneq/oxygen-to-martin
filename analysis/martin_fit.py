import modeling_oxygen as oxy

import pint_csv
from pathlib import Path
import json
import pint
import pandas as pd

import numpy as np

HERE = Path(__file__).resolve().parent.parent

INPUT_FILE = HERE / "analysis" / "results"
INPUT_FILE_CONSTANTS = HERE / "physical_values.json"

results_path = INPUT_FILE / "carbon_flux_argo.csv"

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
# compute typical martin
# =========================

carbon_df = pint_csv.pint_pandas_from_csv(results_path)
carbon_df = carbon_df[carbon_df["depth"] > 100 * ureg("m")]
carbon_df["log_flux"] = np.log(carbon_df["carbon_flux"].pint.m)
carbon_df["log_depth"] = np.log(carbon_df["depth"].pint.m)

def fit_martin(z_max):
    temp = carbon_df[carbon_df["depth"] < z_max * ureg("m")].copy()
    euphotic = temp.iloc[0]

    temp["log_from_euph"] = temp["log_depth"] - euphotic["log_depth"]
    temp["fit_flux"] = temp["log_flux"] - euphotic["log_flux"]

    temp = oxy.sm.OLS(temp["fit_flux"], temp["log_from_euph"]).fit()

    b=temp.params["log_from_euph"]
    sigma = np.sqrt(temp.cov_params()["log_from_euph"]["log_from_euph"])
    R2 = temp.rsquared_adj
    print(f"for z_max = {z_max}: b = {b}, sigma = {sigma} and R^2 = {R2}")


for z in [400, 500, 600, 5000]:
    fit_martin(z)