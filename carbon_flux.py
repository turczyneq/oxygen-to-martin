import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.colors as mcolors

tableau = list(mcolors.TABLEAU_COLORS)

parent_dir = Path(__file__).parent

"""
The following data are from EXPORTS 2018 cruise from North Pacyfic, with three independent oxygen measurements. (https://seabass.gsfc.nasa.gov/cruise/EXPORTSNP).
To unify measurements depth is presented in meters (conversion factor 0.993 m/dPa) and oxygen concentration in umol/L (conversion factor 43.4859 umol/L / ml/L and 0.97371 umol/L / ml/kg). The averaging process is done in oxygen_concentration.py
"""

oxygen_path = parent_dir / "data" / "mean_oxygen_exports_np_2018.csv"
oxygen = np.loadtxt(oxygen_path, delimiter=",", skiprows=1)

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


points_per_der = 7
step_size = points_per_der // 2

derivatives = np.array(
    [
        derivative(oxygen[num - step_size : num + step_size + 1, [0, 2]])
        for num in range(step_size, len(oxygen) - step_size)
    ]
)

eddy_diffusion = 11 * 10 ** (-6)

carbon_flux = sediment_flux[-1, 2] - eddy_diffusion * (
    derivatives[:, 1] - derivatives[derivatives[:, 0] > 500, 1][0]
)

carbon_flux_error = np.sqrt(
    sediment_flux[-1, 3] ** 2
    + eddy_diffusion**2
    * (derivatives[:, 2] ** 2 + derivatives[derivatives[:, 0] > 500][0, 2] ** 2)
)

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

plt.errorbar(
    10**5 * carbon_flux,
    derivatives[:, 0],
    xerr=10**5 * carbon_flux_error,
    c=tableau[0],
    ms=5,
    ls="-",
    label=r"oxygen method",
    fmt="o",
)

plt.errorbar(
    10**5 * sediment_flux[:, 2],
    sediment_flux[:, 0],
    xerr=10**5 * sediment_flux[:, 3],
    c=tableau[1],
    label=r"sediment traps",
    fmt="o",
    ms=10,
)

plt.plot([0, 0], [-10, 2000], ls="--", c='0.3')

plt.legend(loc=(0.7, 0.2), frameon=False, fontsize=fontsize)

plt.ylim(0, 1050)
plt.xlim(-1, 3.5)
# plt.yscale("log")
plt.gca().invert_yaxis()

plt.xlabel(
    r"POC flux $\mathcal{F}_O$ [$10^{-5}\times\textrm{mmolC}/(\textrm{m}^2\textrm{s})$]"
)
plt.ylabel(r"depth $z$ [$\textrm{m}$]")

to_save = parent_dir / "graphics" / "flux.pdf"
plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

# plt.show()
