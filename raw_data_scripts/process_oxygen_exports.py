import numpy as np
from pathlib import Path
import pandas as pd
import json
import pint_csv

import sb_to_pint
import pint

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent

path_to_physical_quant = oxygen_dir / "physical_values.json"

aanderaa_raw_path = oxygen_dir / "raw_data" / "aanderaa_2018.sb"
seabird_raw_path = oxygen_dir / "raw_data" / "seabird_2018.sb"
winkler_raw_path = oxygen_dir / "raw_data" / "winkler_2018.sb"

aanderaa_clean_path = oxygen_dir / "data" / "oxygen_exports_np_2018_aanderaa.csv"
seabird_clean_path = oxygen_dir / "data" / "oxygen_exports_np_2018_seabird.csv"
winkler_clean_path = oxygen_dir / "data" / "oxygen_exports_np_2018_winkler.csv"

mean_oxygen_path = oxygen_dir / "data" / "mean_oxygen_exports_np_2018.csv"

with open(path_to_physical_quant, "r") as file:
    physical_quantities = json.load(file)

ureg = pint.get_application_registry()


def from_constants(name):
    return physical_quantities[name]["value"] * ureg(physical_quantities[name]["units"])


water_density = from_constants("density")
ml_to_umol_O2 = from_constants("ml_to_umol_O2")

g = ureg.g0  # standard_gravity

imp_aanderaa = sb_to_pint.pint_from_sb_path(aanderaa_raw_path)
imp_aanderaa["oxygen"] = imp_aanderaa["oxygen_kg"] * water_density
imp_aanderaa["depth"] = (imp_aanderaa["pressure"] / (water_density * g)).pint.to("m")

imp_winkler = sb_to_pint.pint_from_sb_path(winkler_raw_path)
imp_winkler["oxygen"] = imp_winkler["oxygen"] * ml_to_umol_O2
cols = ["year", "month", "day", "hour", "minute", "second"]
plain_df = imp_winkler[cols].pint.dequantify().droplevel("unit", axis=1)
imp_winkler["date"] = pd.to_datetime(plain_df).dt.strftime("%Y%m%d")

imp_seabird = sb_to_pint.pint_from_sb_path(seabird_raw_path)
imp_seabird["oxygen"] = imp_seabird["oxygen"] * ml_to_umol_O2
imp_seabird["depth"] = (imp_seabird["pressure"] / (water_density * g)).pint.to("m")

aanderaa = imp_aanderaa[["date", "depth", "oxygen"]]
winkler = imp_winkler[["date","depth", "oxygen"]]
seabird = imp_seabird[["date","depth", "oxygen"]]

pint_csv.pint_pandas_to_csv(aanderaa, aanderaa_clean_path)
pint_csv.pint_pandas_to_csv(winkler, winkler_clean_path)
pint_csv.pint_pandas_to_csv(seabird, seabird_clean_path)
