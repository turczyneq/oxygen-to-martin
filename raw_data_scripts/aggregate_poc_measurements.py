import pint_csv
from pathlib import Path
import json
import pint
import pandas as pd
import numpy as np

# --- generate paths ---
HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_THORIUM_EXPORTS = (
    HERE / "raw_data" / "poc_flux" / "poc_flux_buesseler_2020.csv"
)
INPUT_FILE_SEDIMENT_EXPORTS = (
    HERE / "raw_data" / "poc_flux" / "poc_flux_estapa_2021.csv"
)
INPUT_FILE_MOUW = HERE / "raw_data" / "poc_flux" / "poc_flux_mouw_2016.csv"
INPUT_FILE_TIAN = HERE / "raw_data" / "poc_flux" / "poc_flux_tian_2024.csv"
INPUT_FILE_FLOAT_WONG = HERE / "raw_data" / "poc_flux" / "poc_flux_wong_2002.csv"
INPUT_FILE_MOORE_WONG = HERE / "raw_data" / "poc_flux" / "poc_flux_wong_1999_moored.csv"
INPUT_FILE_SEDIMENT_MACKINSON = (
    HERE / "raw_data" / "poc_flux" / "poc_flux_mackinson_sediments_2015.csv"
)
INPUT_FILE_TH_MACKINSON = (
    HERE / "raw_data" / "poc_flux" / "poc_flux_mackinson_thorium_2015.csv"
)
INPUT_FILE_TH_LUO = (
    HERE / "raw_data" / "poc_flux" / "poc_flux_luo_2013.csv"
)

INPUT_FILE_CONSTANTS = HERE / "physical_values.json"

OUTPUT = HERE / "data" / "poc_fluxes.csv"

# --- physical quantities
ureg = pint.get_application_registry()

with open(INPUT_FILE_CONSTANTS, "r") as file:
    PHYSICAL_QUANTITIES = json.load(file)


def from_constants(name):
    return PHYSICAL_QUANTITIES[name]["value"]


MOLECULAR_WEIGHT = 12 * ureg("g/mol")

# ----------- import data ---------------

thorium_exports = pint_csv.pint_pandas_from_csv(INPUT_FILE_THORIUM_EXPORTS)
sediment_exports = pint_csv.pint_pandas_from_csv(INPUT_FILE_SEDIMENT_EXPORTS)
sediment_wong = pint_csv.pint_pandas_from_csv(INPUT_FILE_FLOAT_WONG)
sediment_moore_wong = pint_csv.pint_pandas_from_csv(INPUT_FILE_MOORE_WONG)
mouw = pint_csv.pint_pandas_from_csv(INPUT_FILE_MOUW)
tian = pint_csv.pint_pandas_from_csv(INPUT_FILE_TIAN)
mackinson_th = pint_csv.pint_pandas_from_csv(INPUT_FILE_TH_MACKINSON)
mackinson_sed = pint_csv.pint_pandas_from_csv(INPUT_FILE_SEDIMENT_MACKINSON)
luo = pint_csv.pint_pandas_from_csv(INPUT_FILE_TH_LUO)

for df in [mouw, tian, sediment_moore_wong, sediment_wong, luo]:
    df["carbon_flux"] = (
        df["carbon_flux"].astype("pint[mg/m^2/day]") / MOLECULAR_WEIGHT
    ).pint.to("mmol/m^2/day")
    if "carbon_flux_se" in df.columns:
        df["carbon_flux_se"] = (
            df["carbon_flux_se"].astype("pint[mg/m^2/day]") / MOLECULAR_WEIGHT
        ).pint.to("mmol/m^2/day")

thorium_exports["date"] = "2018"
thorium_exports["type"] = "th234"
thorium_exports["reference"] = "Buesseler et al. 2020"
thorium_exports["measurement_author"] = "Buesseler et al. 2020"

sediment_exports["date"] = "2018"
sediment_exports["type"] = "sediment"
sediment_exports["reference"] = "Estapa et al. 2021"
sediment_exports["measurement_author"] = "Estapa et al. 2021"

sediment_wong["type"] = "sediment"
sediment_wong["date"] = "1997"
sediment_wong["reference"] = "Wong et al. 2002"
sediment_wong["measurement_author"] = "Wong et al. 2002"

sediment_moore_wong["type"] = "sediment"
sediment_moore_wong["reference"] = "Wong et al. 1999"
sediment_moore_wong["measurement_author"] = "Wong et al. 1999"

mouw["reference"] = "Mouw et al. 2016"
mouw["type"] = mouw["type"].str.replace('sediment_trap','sediment')
mouw = mouw.rename(columns={"source": "measurement_author"})

tian["reference"] = "Tian et al. 2024"
tian = tian.rename(columns={"source": "measurement_author"})

mackinson_th["type"] = "th234"
mackinson_th["reference"] = "Mackinson et al. 2015"
mackinson_th["measurement_author"] = "Mackinson et al. 2015"

mackinson_sed["type"] = "sediment"
mackinson_sed["reference"] = "Mackinson et al. 2015"
mackinson_sed["measurement_author"] = "Mackinson et al. 2015"

all_flux_df = pd.concat(
    [
        thorium_exports,
        sediment_exports,
        sediment_wong,
        sediment_moore_wong,
        mouw,
        tian,
        mackinson_sed,
        mackinson_th,
        luo,
    ],
)

pint_csv.pint_pandas_to_csv(all_flux_df, OUTPUT)