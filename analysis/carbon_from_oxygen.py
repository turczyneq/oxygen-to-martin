import numpy as np
from pathlib import Path
import pandas as pd
import json
import pint
import pint_pandas

ureg = pint.get_application_registry()

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent

argo_oxygen_path = oxygen_dir / "data" / "mean_oxygen_argo_np.csv"
path_to_physical_quant = oxygen_dir / "physical_values.json"

reference_data_path = oxygen_dir / "data" / "poc_flux_estapa_2020.csv"
reference_data_thorium_path = oxygen_dir / "data" / "poc_flux_thorium.csv"

with open(path_to_physical_quant, "r") as file:
    physical_quantities = json.load(file)


def from_constants(name):
    return physical_quantities[name]["value"] * ureg(physical_quantities[name]["units"])


eddy_surface = from_constants("eddy_surface")
eddy_quiescent = from_constants("eddy_quiescent")
eddy_attenuation = from_constants("eddy_attenuation")

oxygen_df_raw = pd.read_csv(argo_oxygen_path)
reference_data_df_raw = pd.read_csv(reference_data_path)
reference_data_thorium_df_raw = pd.read_csv(reference_data_thorium_path)

oxygen_df = pd.DataFrame()
oxygen_df["depth"] = oxygen_df_raw["depth_[m]"].astype("pint[m]")
oxygen_df["oxygen"] = oxygen_df_raw["oxygen_[umol/m^3]"].astype("pint[umol/m^3]")

reference_data = pd.DataFrame()
reference_data["depth"] = reference_data_df_raw["depth_[m]"].astype("pint[m]")
reference_data["carbon_flux"] = reference_data_df_raw[
    "poc_flux_[mmolC/(m^2_s)]"
].astype("pint[mmol/(m^2 * s)]")
reference_data["carbon_flux_sigma"] = reference_data_df_raw[
    "poc_flux_uncertainty_[mmolC/(m^2_s)]"
].astype("pint[mmol/(m^2 * s)]")

reference_data_thorium = pd.DataFrame()
reference_data_thorium["depth"] = reference_data_thorium_df_raw["depth_[m]"].astype("pint[m]")
reference_data_thorium["carbon_flux"] = reference_data_thorium_df_raw[
    "poc_flux_[mmolC/(m^2_day)]"
].astype("pint[mmol/(m^2 * day)]")

oxygen_df["oxygen_gradient"] = oxygen_df.oxygen.diff() * (1 / oxygen_df.depth.diff())


def window_average(series):
    return (
        series.pint.magnitude.rolling(window=10, center=True)
        .mean()
        .astype(f"pint[{series.pint.units}]")
    )


oxygen_df["oxygen_gradient"] = window_average(oxygen_df["oxygen_gradient"])


def eddy_diffusivity_from_depth(z):
    return eddy_surface * np.exp(-eddy_attenuation * z) + eddy_quiescent


oxygen_df["eddy_diffusivity"] = oxygen_df["depth"].apply(eddy_diffusivity_from_depth)

oxygen_df = oxygen_df.dropna()

surface_row = oxygen_df.iloc[0]

oxygen_df["carbon_flux"] = (
    surface_row["eddy_diffusivity"] * surface_row["oxygen_gradient"]
    - oxygen_df["eddy_diffusivity"] * oxygen_df["oxygen_gradient"]
)

molecular_weight = 12 * ureg("g/mol")
oxygen_df["carbon_flux_mass"] = oxygen_df["carbon_flux"] * molecular_weight
reference_data["carbon_flux_mass"] = reference_data["carbon_flux"] * molecular_weight
reference_data["carbon_flux_mass_sigma"] = (
    reference_data["carbon_flux_sigma"] * molecular_weight
)

reference_data_thorium["carbon_flux_mass"] = reference_data_thorium["carbon_flux"] * molecular_weight

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    x_units = "m"
    y_units = "g / (m^2 yr)"

    with ureg.context("chemistry", mw=12 * ureg("g/mol")):

        plt.plot(
            oxygen_df.depth.pint.to(x_units).pint.m,
            oxygen_df.carbon_flux_mass.pint.to(y_units).pint.m,
            label="oxygen data",
        )
        plt.errorbar(
            reference_data.depth.pint.to(x_units).pint.m,
            reference_data.carbon_flux_mass.pint.to(y_units).pint.m,
            yerr=reference_data.carbon_flux_mass_sigma.pint.to(y_units).pint.m,
            color="C1",
            ls="none",
            marker="o",
            capsize=5,
            label="sediment trap data",
        )

        # plt.scatter(
        #     reference_data_thorium.depth.pint.to(x_units).pint.m,
        #     0.5 * reference_data_thorium.carbon_flux_mass.pint.to(y_units).pint.m,            
        #     color="C2",            
        #     label="thorium data / 2",
        # )

        plt.legend(frameon=False)

        plt.xlabel(f"depth [${x_units}$]")
        plt.ylabel(f"carbon flux [${y_units}$]")

        plt.xlim(0,1000)

        plt.show()
