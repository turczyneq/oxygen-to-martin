import pint_csv
from pathlib import Path
import pandas as pd
import pint

# --- generate paths ---
HERE = Path(__file__).resolve().parent.parent
RAW_DATA = HERE / "raw_data"
OUTPUT_PATH = HERE / "data" / "poc_flux_wong_1999.csv"

# --- get physical quantities ---
ureg = pint.get_application_registry()

MOLECULAR_WEIGHT = 12 * ureg("g/mol")

# --- import data ---
mean_df = pint_csv.pint_pandas_from_csv(RAW_DATA / "wong_1999_mean.csv")
se_df = pint_csv.pint_pandas_from_csv(RAW_DATA / "wong_1999_se.csv")

# --- transform to data style dataframe ---
final_df = pd.DataFrame()
final_df["depth"] = mean_df["depth"]
final_df["carbon_flux"] = mean_df["carbon_flux"]

final_df["carbon_flux_se"] = se_df["carbon_flux_mean_plus_se"] - mean_df["carbon_flux"]

# --- change units ---
final_df["carbon_flux"] = (final_df["carbon_flux"] / MOLECULAR_WEIGHT).pint.to(
    "mmol/m^2/s"
)
final_df["carbon_flux_se"] = (final_df["carbon_flux_se"] / MOLECULAR_WEIGHT).pint.to(
    "mmol/m^2/s"
)

# --- export to data ---
pint_csv.pint_pandas_to_csv(final_df, OUTPUT_PATH, index=False)
