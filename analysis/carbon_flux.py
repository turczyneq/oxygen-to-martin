import numpy as np
from pathlib import Path
import pandas as pd
import json

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent

argo_chlorophil_path = oxygen_dir / "data" / "mean_chlorophil_argo_np.csv"
argo_oxygen_path = oxygen_dir / "data" / "mean_oxygen_argo_np.csv"
path_to_physical_quant = oxygen_dir / "physical_values.json"

reference_data_path = oxygen_dir / "data" / "poc_flux_estapa_2020.csv"

argo_result_path = oxygen_dir / "data" / "full_analysis_argo.csv"
argo_carbon_flux_path = oxygen_dir / "data" / "carbon_flux_argo.csv"

with open(path_to_physical_quant, "r") as file:
    physical_quantities = json.load(file)

mg_to_umol_C = physical_quantities["mg_to_umol_C"]["value"]
dbar_to_pascals = physical_quantities["dbar_to_pascals"]["value"]
m3_to_L = physical_quantities["m^3_to_L"]["value"]
hour_to_second = physical_quantities["hr_to_s"]["value"]

sunlight_attenuation = physical_quantities["sunlight_attenuation"]["value"]
sunlight_constant = physical_quantities["sunlight_constant"]["value"]
mW_per_cm2_to_umol_per_m2_s = physical_quantities["mW_per_cm^2_to_umol_per_s_m^2"][
    "value"
]

photosynthesis_alpha = physical_quantities["photosynthesis_alpha"]["value"]
photosynthesis_max = physical_quantities["photosynthesis_max"]["value"]
dark_respiration = physical_quantities["photosynthesis_dark_respiration"]["value"]

eddy_surface = physical_quantities["eddy_surface"]["value"]
eddy_quiescent = physical_quantities["eddy_quiescent"]["value"]
eddy_attenuation = physical_quantities["eddy_attenuation"]["value"]

photosynthesis_df = pd.read_csv(argo_chlorophil_path)
oxygen_df = pd.read_csv(argo_oxygen_path)
reference_data_df = pd.read_csv(reference_data_path)


def depth_to_sunlight(z):
    return (
        sunlight_constant
        * np.exp(-z * sunlight_attenuation)
        * mW_per_cm2_to_umol_per_m2_s
    )


photosynthesis_df["sunlight_[umol_phot/(m^2_s)]"] = photosynthesis_df[
    "depth_[m]"
].apply(depth_to_sunlight)


def sunlight_and_chlorophil_to_oxygen_production(row):
    sunlight = row["sunlight_[umol_phot/(m^2_s)]"]
    chlorophil = row["chlorophil_[mg/m^3]"]

    return (
        (
            photosynthesis_max
            * np.tanh(photosynthesis_alpha * sunlight / photosynthesis_max)
            - dark_respiration
        )
        * chlorophil
        / hour_to_second
    )


photosynthesis_df["oxygen_production_[umol/(m^3_s)]"] = photosynthesis_df.apply(
    sunlight_and_chlorophil_to_oxygen_production, axis=1
)

dz = photosynthesis_df["depth_[m]"].diff()
ox = photosynthesis_df["oxygen_production_[umol/(m^3_s)]"]
photosynthesis_df["oxygen_production_accumulated_[umol/(m^2_s)]"] = ox.mul(dz).cumsum()

dz = oxygen_df["depth_[m]"].diff()
oxygen_df["oxygen_gradient_[umol/m^4]"] = (
    oxygen_df["oxygen_[umol/m^3]"].diff().mul(1 / dz)
)

photosynthesis_df = photosynthesis_df.set_index("depth_[m]")
oxygen_df = oxygen_df.set_index("depth_[m]")

# union of both depth indexes
idx = photosynthesis_df.index.union(oxygen_df.index)

# reindex both to the union
photosynthesis_df = photosynthesis_df.reindex(idx)
oxygen_df = oxygen_df.reindex(idx)

oxygen_flows_df = pd.merge(
    photosynthesis_df, oxygen_df, left_index=True, right_index=True, how="outer"
)
oxygen_flows_df = (
    oxygen_flows_df.sort_index()
    .interpolate(method="index")
    .ffill()
    .bfill()
    .reset_index()
)


def eddy_diffusivity_from_depth(z):
    return eddy_surface * np.exp(-eddy_attenuation * z) + eddy_quiescent


oxygen_flows_df["eddy_diffusivity_[m^2/s]"] = oxygen_flows_df["depth_[m]"].apply(
    eddy_diffusivity_from_depth
)

oxygen_flows_df = oxygen_flows_df.dropna()

surface_row = oxygen_flows_df.iloc[0]


def carbon_flux(row):
    return (
        surface_row["eddy_diffusivity_[m^2/s]"]
        * surface_row["oxygen_gradient_[umol/m^4]"]
        - row["eddy_diffusivity_[m^2/s]"] * row["oxygen_gradient_[umol/m^4]"]
        - row["oxygen_production_accumulated_[umol/(m^2_s)]"]
    )


oxygen_flows_df["carbon_flux_[umol/(m^2_s)]"] = oxygen_flows_df.apply(
    carbon_flux, axis=1
)

oxygen_flows_df[
    [
        "depth_[m]",
        "chlorophil_[mg/m^3]",
        "sunlight_[umol_phot/(m^2_s)]",
        "oxygen_production_[umol/(m^3_s)]",
        "oxygen_production_accumulated_[umol/(m^2_s)]",
        "oxygen_[umol/m^3]",
        "oxygen_gradient_[umol/m^4]",
        "eddy_diffusivity_[m^2/s]",
        "carbon_flux_[umol/(m^2_s)]",
    ]
].to_csv(argo_result_path, index=False)

oxygen_flows_df[["depth_[m]", "carbon_flux_[umol/(m^2_s)]"]].to_csv(
    argo_carbon_flux_path, index=False
)
