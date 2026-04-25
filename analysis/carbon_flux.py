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


def oxygen_production_int(z_top, depth):

    def chlorophil(z):
        return approximate_chlorophil(
            z, fit_values[0], fit_values[1], fit_values[2], fit_values[3]
        )

    def oxygen_production(z):
        return chlorophil(z) * chlorophil_activity * mg_to_umol_C

    integral, integral_error = quad(oxygen_production, z_top, depth)

    return integral


def derivative(df):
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

    deriv_estimate = coeffs[1]

    errors = np.sqrt(np.diag(cov))
    deriv_error = errors[1]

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


def compute_carbon_flux(
    data,
    points_per_der=7,
    if_photosynthesis=True,
    # eddy_diffusion=11 * 10 ** (-6),
):
    """
    Estimates carbon attenuation curve from oxygen data and fits carbon flux at given depth from refference flux

    Parameters
    ---------
    TODO
        oxygen concentration data in the form of [[depth, oxygen concentration],...]

    refference_flux: float
        carbon flux from which to generate the curve

    refference_depth: float
        depth of the starting point

    refference_flux_error: float, optional
        error of flux at starting point

    points_per_der: int, optional
        how many points to compute local derivative, by fitting

    eddy_diffusion: float, optional
        value of constant, average eddy diffusion

    Returns
    --------
    tuple
        np.array - array of depth, np.array - array of carbon fluxes, np.array - array of errors of estimates
    """
    step_size = points_per_der // 2

    derivatives = pd.DataFrame(
        [
            derivative(data[num - step_size : num + step_size + 1])
            for num in range(step_size, len(data) - step_size)
        ]
    )

    # add computed derivatives and their errors, drop firsts and last elements without derivatives

    final_df = data.iloc[step_size:-step_size].reset_index(drop=True).join(derivatives)

    refference_row = final_df.iloc[0]

    if if_photosynthesis:
        if_phot = 1
    else:
        if_phot = 0

    def compute_flux(row):
        """
        compute flux from the oxygen and chlorophic concentration
        """
        # print(
        #     refference_row["oxygen_derivative_[umol/L_m]"],
        #     row["oxygen_derivative_[umol/L_m]"],
        #     oxygen_production_int(refference_row["depth_[m]"], row["depth_[m]"])[0],
        # )

        return (
            eddy_diffusion(refference_row["depth_[m]"])
            * refference_row["oxygen_derivative_[umol/L_m]"]
            - eddy_diffusion(row["depth_[m]"]) * row["oxygen_derivative_[umol/L_m]"]
            - if_phot
            * oxygen_production_int(refference_row["depth_[m]"], row["depth_[m]"])
        ) / m3_to_L

    final_df["carbon_flux_[umol/(m2 s)]"] = final_df.apply(compute_flux, axis=1)

    return final_df


argo_oxygen_path = oxygen_dir / "data" / "mean_oxygen_argo_np.csv"
argo_oxygen = pd.read_csv(argo_oxygen_path)

carbon_flux = compute_carbon_flux(argo_oxygen)

argo_oxygen_path = oxygen_dir / "data" / "mean_oxygen_argo_np.csv"
argo_oxygen = pd.read_csv(argo_oxygen_path)

carbon_flux_no_phot = compute_carbon_flux(argo_oxygen, if_photosynthesis=False)

argo_flux_path = oxygen_dir / "results" / "carbon_flux_no_phot_argo.csv"
carbon_flux_no_phot.to_csv(argo_flux_path)

# def carbon_flux_fitted(
#     data,
#     refference_depth,
#     refference_flux,
#     refference_flux_error=0,
#     points_per_der=7,
#     eddy_diffusion=11 * 10 ** (-6),
# ):
#     """
#     Estimates carbon attenuation curve from oxygen data and fits carbon flux at given depth from refference flux

#     Parameters
#     ---------
#     data: np.array
#         oxygen concentration data in the form of [[depth, oxygen concentration],...]

#     refference_flux: float
#         carbon flux from which to generate the curve

#     refference_depth: float
#         depth of the starting point

#     refference_flux_error: float, optional
#         error of flux at starting point

#     points_per_der: int, optional
#         how many points to compute local derivative, by fitting

#     eddy_diffusion: float, optional
#         value of constant, average eddy diffusion

#     Returns
#     --------
#     tuple
#         np.array - array of depth, np.array - array of carbon fluxes, np.array - array of errors of estimates
#     """
#     step_size = points_per_der // 2

#     derivatives = np.array(
#         [
#             derivative(data[num - step_size : num + step_size + 1])
#             for num in range(step_size, len(data) - step_size)
#         ]
#     )

#     z_vals, derivatives, error_derivative = derivatives.T

#     beginning_derivative = derivatives[z_vals > refference_depth][0]
#     error_beg_derivative = derivatives[z_vals > refference_depth][0]

#     flux = refference_flux - eddy_diffusion * (derivatives - beginning_derivative)

#     carbon_flux_error = np.sqrt(
#         refference_flux_error**2
#         + eddy_diffusion**2 * (error_derivative**2 + error_beg_derivative**2)
#     )

#     return z_vals, flux, carbon_flux_error


# argo_path = oxygen_dir / "data" / "mean_oxygen_argo_np.csv"
# oxygen_argo = np.loadtxt(argo_path, delimiter=",", skiprows=1)
# oxygen_argo = oxygen_argo[~np.isnan(oxygen_argo[:, 1])]

# exports_path = oxygen_dir / "data" / "mean_oxygen_exports.csv"
# oxygen_exports = np.loadtxt(exports_path, delimiter=",", skiprows=1)
# oxygen_exports = oxygen_exports[~np.isnan(oxygen_exports[:, 1])]

# sediment_flux_path = oxygen_dir / "data" / "poc_flux_estapa_2020.csv"
# sediment_flux = np.loadtxt(sediment_flux_path, delimiter=",", skiprows=1)


# def averaging_over_sediment_traps(oxygen_conc, martin_curve):

#     fluxes = [
#         carbon_flux_fitted(
#             oxygen_conc, martin_curve[n, 1], martin_curve[n, 0], martin_curve[n, 2]
#         )
#         for n in range(len(martin_curve))
#     ]

#     average_flux = np.zeros_like(fluxes[0][0])
#     average_flux_sd = np.zeros_like(fluxes[0][0])
#     for flx in fluxes:
#         average_flux += flx[1]
#         average_flux_sd += flx[2] ** 2
#     average_flux = average_flux / (len(fluxes) + 1)
#     average_flux_sd = np.sqrt(average_flux_sd) / (len(fluxes) + 1)

#     return oxygen_conc[:, 0], average_flux, average_flux_sd

# argo_flux = averaging_over_sediment_traps(oxygen_argo, sediment_flux)
# exports_flux = averaging_over_sediment_traps(oxygen_exports, sediment_flux)

# argo_flux_path = oxygen_dir / "data" / "mean_oxygen_argo_np.csv"

# fontsize = 20
# marker_size = 10
# figure_aspect_ratio = 1

# plt.rcParams.update(
#     {
#         "font.family": "serif",
#         "text.usetex": True,
#         "axes.labelsize": fontsize,
#         "xtick.labelsize": fontsize,
#         "ytick.labelsize": fontsize,
#         "lines.markeredgecolor": "black",
#         "lines.markersize": 4,
#         "lines.markeredgewidth": 0.8,
#     }
# )
# fig = plt.figure(figsize=(11.7, 11.7 * figure_aspect_ratio))

# # plt.plot(
# #     carbon_flux,
# #     derivatives[:, 0],
# #     c=tableau[0],
# #     lw=1,
# #     label=r"oxygen method",
# # )

# for i, flx in enumerate(fluxes):
#     plt.errorbar(
#         10**5 * flx[1],
#         flx[0],
#         xerr=10**5 * flx[2],
#         c="0.8",
#         ms=5,
#         ls="-",
#         # label=f"oxygen method, with resp. to point {i}",
#         fmt="o",
#     )

# plt.errorbar(
#     [-10],
#     [-10],
#     xerr=1,
#     c="0.8",
#     ms=5,
#     ls="-",
#     label=f"oxygen method, for one sediment trap",
#     fmt="o",
# )

# plt.errorbar(
#     10**5 * average_flux,
#     fluxes[0][0],
#     xerr=10**5 * average_flux_sd,
#     c=tableau[1],
#     ms=5,
#     ls="-",
#     label=f"oxygen method, averaged",
#     fmt="o",
# )

# plt.errorbar(
#     10**5 * sediment_flux[:, 2],
#     sediment_flux[:, 0],
#     xerr=10**5 * sediment_flux[:, 3],
#     c=tableau[0],
#     label=r"sediment traps",
#     fmt="o",
#     ms=10,
# )

# plt.plot([0, 0], [-10, 2000], ls="--", c="0.3")

# plt.legend(loc=(0.43, 0.1), frameon=False, fontsize=fontsize)

# plt.ylim(0, 1050)
# plt.xlim(-1, 3.5)
# # plt.yscale("log")
# plt.gca().invert_yaxis()

# plt.xlabel(
#     r"POC flux $\mathcal{F}_O$ [$10^{-5}\times\textrm{mmolC}/(\textrm{m}^2\textrm{s})$]"
# )
# plt.ylabel(r"depth $z$ [$\textrm{m}$]")

# to_save = oxygen_dir / "graphics" / "argo_flux.pdf"
# plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

# # plt.show()
