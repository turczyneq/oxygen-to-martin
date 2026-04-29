import numpy as np
from pathlib import Path
import pandas as pd
import json
from scipy.interpolate import UnivariateSpline

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent

argo_chlorophil_path = oxygen_dir / "data" / "mean_chlorophil_argo_np.csv"
argo_oxygen_path = oxygen_dir / "data" / "mean_oxygen_argo_np.csv"
path_to_physical_quant = oxygen_dir / "physical_values.json"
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


oxygen_spline = UnivariateSpline(
    oxygen_df["depth_[m]"], oxygen_df["oxygen_[umol/m^3]"], s=1e9
)
oxygen_df["oxygen_gradient_[umol/m^4]"] = oxygen_spline.derivative(n=1)(
    oxygen_df["depth_[m]"]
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

raise NotImplementedError


def derivative(oxygen_flows_df):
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

    depths, values = (
        oxygen_flows_df["depth_[m]"].values,
        oxygen_flows_df["oxygen_[umol/L]"].values,
    )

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


carbon_flux = compute_carbon_flux(oxygen_df)

argo_oxygen_path = oxygen_dir / "data" / "mean_oxygen_argo_np.csv"
oxygen_df = pd.read_csv(argo_oxygen_path)

carbon_flux_no_phot = compute_carbon_flux(oxygen_df, if_photosynthesis=False)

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
