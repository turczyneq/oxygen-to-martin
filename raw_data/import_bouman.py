import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.colors as mcolors
import pandas as pd
import json

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent
tableau = list(mcolors.TABLEAU_COLORS)

path_to_physical_quant = oxygen_dir / "physical_values.json"
with open(path_to_physical_quant, "r") as file:
    physical_quantities = json.load(file)

g = physical_quantities["gravity_acceleration"]["value"]
density = physical_quantities["density"]["value"]
dbar_to_pascals = physical_quantities["dbar_to_pascals"]["value"]


bouman_data_path = parent_dir / "bouman_2017.tab"
bouman_data = pd.read_csv(bouman_data_path, sep="\t", skiprows=57)

mean_maximal_activity = bouman_data["PBmax [mg C/mg Chl a/h]"].agg("mean")

print(f"mean maximal activity of chlorophil is {mean_maximal_activity} [mg C/mg Chl a/h]")

print(f"in seconds {mean_maximal_activity / 3600} [mg C/mg Chl a/s]")