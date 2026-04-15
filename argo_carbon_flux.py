import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.colors as mcolors
import pandas as pd

tableau = list(mcolors.TABLEAU_COLORS)

parent_dir = Path(__file__).parent

"""
The following data are from EXPORTS 2018 cruise from North Pacyfic, with three independent oxygen measurements. (https://seabass.gsfc.nasa.gov/cruise/EXPORTSNP).
To unify measurements depth is presented in meters (conversion factor 0.993 m/dPa) and oxygen concentration in umol/L. The averaging process is done in oxygen_concentration.py
"""

oxygen_path = parent_dir / "data" / "average_argo_np_oxygen.csv"
oxygen_df = pd.read_csv(oxygen_path, header=[0, 1])

oxygen = np.column_stack(
    (
        0.993 * oxygen_df[("PRES_ADJUSTED", "mean")].to_numpy(),
        oxygen_df[("DOXY_ADJUSTED", "mean")].to_numpy(),
    )
)
oxygen = oxygen[~np.isnan(oxygen[:, 1])]

sediment_flux_path = parent_dir / "data" / "poc_flux_estapa_2020.csv"
sediment_flux = np.loadtxt(sediment_flux_path, delimiter=",", skiprows=1)


def derivative(data):

    depths, values = data[:, 0], data[:, 1]

    if len(depths) % 2 == 0:
        raise ValueError("Give odd pionts per derivative estimate")

    mid_idx = (len(depths) - 1) // 2
    z = depths[mid_idx]
    x = depths - z

    coeffs, cov = np.polyfit(x, values, 2, cov=True)

    deriv_estimate = coeffs[1]

    errors = np.sqrt(np.diag(cov))
    deriv_error = errors[1]

    return np.array([z, deriv_estimate, deriv_error])


def carbon_flux(
    data,
    refference_flux,
    where_begin=-1,
    points_per_der=7,
    eddy_diffusion=11 * 10 ** (-6),
):
    step_size = points_per_der // 2

    derivatives = np.array(
        [
            derivative(data[num - step_size : num + step_size + 1])
            for num in range(step_size, len(data) - step_size)
        ]
    )

    flux = refference_flux[where_begin, 2] - eddy_diffusion * (
        derivatives[:, 1]
        - derivatives[derivatives[:, 0] > refference_flux[where_begin, 0], 1][0]
    )

    carbon_flux_error = np.sqrt(
        refference_flux[where_begin, 3] ** 2
        + eddy_diffusion**2
        * (
            derivatives[:, 2] ** 2
            + derivatives[derivatives[:, 0] > refference_flux[where_begin, 0]][0, 2]
            ** 2
        )
    )

    return derivatives[:, 0], flux, carbon_flux_error


fluxes = [
    carbon_flux(oxygen, sediment_flux, where_begin=n) for n in range(len(sediment_flux))
]

average_flux = np.zeros_like(fluxes[0][0])
average_flux_sd = np.zeros_like(fluxes[0][0])
for flx in fluxes:
    average_flux += flx[1]
    average_flux_sd += flx[2] ** 2
average_flux = average_flux / (len(fluxes) + 1)
average_flux_sd = np.sqrt(average_flux_sd) / (len(fluxes) + 1)

fontsize = 20
marker_size = 10
figure_aspect_ratio = 1

plt.rcParams.update(
    {
        "font.family": "serif",
        "text.usetex": True,
        "axes.labelsize": fontsize,
        "xtick.labelsize": fontsize,
        "ytick.labelsize": fontsize,
        "lines.markeredgecolor": "black",
        "lines.markersize": 4,
        "lines.markeredgewidth": 0.8,
    }
)
fig = plt.figure(figsize=(11.7, 11.7 * figure_aspect_ratio))

# plt.plot(
#     carbon_flux,
#     derivatives[:, 0],
#     c=tableau[0],
#     lw=1,
#     label=r"oxygen method",
# )

for i, flx in enumerate(fluxes):
    plt.errorbar(
        10**5 * flx[1],
        flx[0],
        xerr=10**5 * flx[2],
        c="0.8",
        ms=5,
        ls="-",
        # label=f"oxygen method, with resp. to point {i}",
        fmt="o",
    )

plt.errorbar(
    [-10],
    [-10],
    xerr=1,
    c="0.8",
    ms=5,
    ls="-",
    label=f"oxygen method, for one sediment trap",
    fmt="o",
)

plt.errorbar(
    10**5 * average_flux,
    fluxes[0][0],
    xerr=10**5 * average_flux_sd,
    c=tableau[1],
    ms=5,
    ls="-",
    label=f"oxygen method, averaged",
    fmt="o",
)

plt.errorbar(
    10**5 * sediment_flux[:, 2],
    sediment_flux[:, 0],
    xerr=10**5 * sediment_flux[:, 3],
    c=tableau[0],
    label=r"sediment traps",
    fmt="o",
    ms=10,
)

plt.plot([0, 0], [-10, 2000], ls="--", c="0.3")

plt.legend(loc=(0.43, 0.1), frameon=False, fontsize=fontsize)

plt.ylim(0, 1050)
plt.xlim(-1, 3.5)
# plt.yscale("log")
plt.gca().invert_yaxis()

plt.xlabel(
    r"POC flux $\mathcal{F}_O$ [$10^{-5}\times\textrm{mmolC}/(\textrm{m}^2\textrm{s})$]"
)
plt.ylabel(r"depth $z$ [$\textrm{m}$]")

to_save = parent_dir / "graphics" / "argo_flux.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

# plt.show()
