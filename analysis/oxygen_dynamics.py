import numpy as np
from pathlib import Path
import matplotlib.colors as mcolors
import pandas as pd
from scipy.optimize import curve_fit
from scipy.integrate import quad
import json

tableau = list(mcolors.TABLEAU_COLORS)

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent

path_to_physical_quant = oxygen_dir / "physical_values.json"
with open(path_to_physical_quant, "r") as file:
    physical_quantities = json.load(file)

mg_to_umol_C = physical_quantities["mg_to_umol_C"]["value"]
dbar_to_pascals = physical_quantities["dbar_to_pascals"]["value"]
chlorophil_activity = physical_quantities["chlorophil_activity"]["value"]
m3_to_L = physical_quantities["m^3_to_L"]["value"]


def approximate_chlorophil(depth, z_top, z_bott, exponent, top_val):
    choices = [top_val, top_val * np.exp(exponent * (z_top - depth)), 0]

    conditions = [depth < z_top, (z_top <= depth) & (depth < z_bott), depth >= z_bott]

    return np.select(conditions, choices)


argo_chlorophil_path = oxygen_dir / "data" / "mean_chlorophil_argo_np.csv"
argo_chlorophil = pd.read_csv(argo_chlorophil_path)

mean_chlor = (
    argo_chlorophil["chlorophil_[mg/L]"][argo_chlorophil["depth_[m]"] < 60]
).agg("mean")

lower_bounds = [0, 50, -5, 0]
upper_bounds = [100, 500, 5, mean_chlor * 10]

fit_values, fit_errors = curve_fit(
    approximate_chlorophil,
    argo_chlorophil["depth_[m]"].values,
    argo_chlorophil["chlorophil_[mg/L]"].values,
    p0=[50, 200, 1, mean_chlor],
    bounds=(lower_bounds, upper_bounds),
)


def chlorophil(z):
    return approximate_chlorophil(
        z, fit_values[0], fit_values[1], fit_values[2], fit_values[3]
    )


def oxygen_production(z):
    return chlorophil(z) * chlorophil_activity * mg_to_umol_C


def oxygen_production_int(z_top, depth):

    integral, integral_error = quad(oxygen_production, z_top, depth)

    return integral, integral_error


def derivative(df, which=1):
    """
    computes derivative of a given data, by fitting a polynomial

    Parameters
    ---------
    df: DataFrame
        data to compute derivative

    Returns
    --------
    tuple
        float - average depth, float - aproximate derivative, float - derivative error
    """

    depths, values = df["depth_[m]"].values, df["oxygen_[umol/L]"].values

    if len(depths) % 2 == 0:
        raise ValueError("Give odd pionts per derivative estimate")

    mid_idx = (len(depths)) // 2
    z = depths[mid_idx]
    x = depths - z

    coeffs, cov = np.polyfit(x, values, deg=2, cov=True)

    deriv_estimate = which * coeffs[which]

    errors = np.sqrt(np.diag(cov))
    deriv_error = which * errors[which]

    return pd.Series(
        [deriv_estimate, deriv_error],
        index=["oxygen_derivative_[umol/L_m]", "oxygen_derivative_error_[umol/L_m]"],
    )


def eddy_diffusion(depth):
    top_depth = 50
    exponent = 1 / 4.4
    quiescent = 11 * 10 ** (-6)
    top_diff = 10 ** (-3)
    choices = [
        quiescent * (1 - np.exp(-exponent * (depth)))
        + top_diff * np.exp(-exponent * (depth)),
        quiescent,
    ]

    conditions = [depth < top_depth, depth >= top_depth]

    return np.select(conditions, choices)


argo_oxygen_path = oxygen_dir / "data" / "mean_oxygen_argo_np.csv"
argo_oxygen = pd.read_csv(argo_oxygen_path)

step_size = 9 // 2

derivatives = pd.DataFrame(
    [
        derivative(argo_oxygen[num - step_size : num + step_size + 1], which=2)
        for num in range(step_size, len(argo_oxygen) - step_size)
    ]
)

final_df = (
    argo_oxygen.iloc[step_size:-step_size].reset_index(drop=True).join(derivatives)
)

final_df["photosynthesis_[umol/L s]"] = oxygen_production(final_df["depth_[m]"])
final_df["oxygen_derivative_[umol/L_s]"] = (
    eddy_diffusion(500) * final_df["oxygen_derivative_[umol/L_m]"]
)

final_dir = oxygen_dir / "sandbox" / "test.csv"
final_df.to_csv(final_dir)
