import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import json
import pint_csv

# =========================
# Paths
# =========================

HERE = Path(__file__).resolve().parent.parent

OUTPUT_FILE = HERE / "graphics" / "oxygen_gradient.pdf"

INPUT_FILE_ARGO = HERE / "data" / "argo_papa.csv"
INPUT_FILE_CONSTANTS = HERE / "physical_values.json"

INPUT_FILE_SEDIMENT_REFERENCE = HERE / "data" / "poc_flux_estapa_2020.csv"
INPUT_FILE_SEDIMENT_RAW = HERE / "raw_data" / "estapa_2021.csv"

INPUT_FILE_SEDIMENT_LONG = HERE / "raw_data" / "poc_flux_long.csv"

STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

BIN_SIZE = 15  # meters

# =========================
# Figure settings
# =========================

FIGURE_WIDTH = 10
FIGURE_HEIGHT = 6

plt.style.use(STYLE_FILE)
plt.rcParams.update({"lines.marker": ""})

# =========================
# Load data
# =========================

df_reference = pd.read_csv(INPUT_FILE_SEDIMENT_REFERENCE)

# ---

df_reference_raw = pd.read_csv(INPUT_FILE_SEDIMENT_RAW).drop(0)

df_reference_raw["corrected_poc_flux"] = df_reference_raw["corrected_poc_flux"].astype(
    float
)
df_reference_raw["corrected_poc_flux_sigma"] = df_reference_raw[
    "corrected_poc_flux_sigma"
].astype(float)
df_reference_raw["depth_[m]"] = df_reference_raw["depth"].astype(float)
df_reference_raw["poc_flux_[mmolC/(m^2_s)]"] = df_reference_raw[
    "corrected_poc_flux"
] / (24 * 3600)
df_reference_raw["poc_flux_sigma_[mmolC/(m^2_s)]"] = df_reference_raw[
    "corrected_poc_flux_sigma"
] / (24 * 3600)

# ---

df_long = pd.read_csv(INPUT_FILE_SEDIMENT_LONG)
df_long = df_long.rename(
    columns={
        "Depth water [m] (Sediment trap deployment depth)": "depth_[m]",
        "POC flux [mg/m**2/day]": "poc_flux_[mg/(m^2_day)]",
    }
)
df_long = df_long[
    (df_long["Latitude"] < 51)
    & (49 < df_long["Latitude"])
    & (-150 < df_long["Longitude"])
    & (df_long["Longitude"] < -140)
    & (df_long["Reference"] != "Timothy et al. 2013, pers. comm.")
]
df_long["poc_flux_[mmolC/(m^2_s)]"] = df_long["poc_flux_[mg/(m^2_day)]"] * (
    1 / ((12) * (24 * 3600))
)

df_long_mean = (
    df_long.groupby("depth_[m]")["poc_flux_[mmolC/(m^2_s)]"].mean().reset_index()
)
df_long_mean["poc_flux_sigma_[mmolC/(m^2_s)]"] = (
    df_long.groupby("depth_[m]")["poc_flux_[mmolC/(m^2_s)]"].sem().reset_index()
)["poc_flux_[mmolC/(m^2_s)]"]


df_argo = pd.read_csv(INPUT_FILE_ARGO)

df_argo["depth_bin"] = BIN_SIZE * ((df_argo["depth [m]"] / BIN_SIZE).round())
df_averaged = df_argo.groupby("depth_bin")[
    ["depth [m]", "oxygen [µmol/m^3]", "depth_bin"]
].apply("mean")
df_errors = df_argo.groupby("depth_bin")[
    ["depth [m]", "oxygen [µmol/m^3]", "depth_bin"]
].apply("sem")

with open(INPUT_FILE_CONSTANTS, "r") as file:
    physical_quantities = json.load(file)


def from_constants(name):
    return physical_quantities[name][
        "value"
    ]  # * ureg(physical_quantities[name]["units"])


eddy_surface = from_constants("eddy_surface")
eddy_quiescent = from_constants("eddy_quiescent")
eddy_attenuation = from_constants("eddy_attenuation")


df_averaged["eddy_diffusivity_[m^2/s]"] = (
    eddy_surface * np.exp(-eddy_attenuation * df_averaged["depth [m]"]) + eddy_quiescent
)

# =========================
# Plot
# =========================

legend_handles = []

fig, (ax) = plt.subplots(
    ncols=1, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT), constrained_layout=True, sharey=True
)


dz = df_averaged["depth [m]"].diff()
doxy = (df_averaged["oxygen [µmol/m^3]"]).diff()
doxy_sigma = 0.5 * (
    df_errors["oxygen [µmol/m^3]"].shift(-1) + df_errors["oxygen [µmol/m^3]"]
)

eddy = 0.5 * (
    df_averaged["eddy_diffusivity_[m^2/s]"].shift(-1)
    + df_averaged["eddy_diffusivity_[m^2/s]"]
)

m = -(doxy / dz) * eddy
m = m - m.iloc[1]
m = (
    m * (12 * 3600 * 24 * 365) / 1e6
)  # 12 - mol/gram, 3600*24*365 - s/year, 1e6 umol/ mol

sigma = (doxy_sigma / dz) * eddy
sigma = sigma
sigma = (
    sigma * (12 * 3600 * 24 * 365) / 1e6
)  # 12 - mol/gram, 3600*24*365 - s/year, 1e6 umol/ mol


ax.plot(df_averaged["depth [m]"], m, color="#eee", zorder=-99)

scale = (12 * 3600 * 24 * 365) / 1e3
handle_estapa = ax.errorbar(
    df_reference["depth_[m]"],
    df_reference["poc_flux_[mmolC/(m^2_s)]"] * scale,
    yerr=df_reference["poc_flux_uncertainty_[mmolC/(m^2_s)]"] * scale,
    color="C3",
    ls="none",
    marker="o",    
    capsize=5,
    zorder=99,
    label=r"Sediment traps (Estapa \textit{et al}, 2021)",
)

legend_handles.append(handle_estapa)

for src in [
    "Buesseler and Boyd, 2009",
    "Lutz et al. 2007",
    # "Henson et al. 2011", - one point at 100 m only
]:
    subset = df_long[df_long["Reference"] == src]
    subset = (
        subset.groupby("depth_[m]")["poc_flux_[mmolC/(m^2_s)]"].mean().reset_index()
    )
    name = src.replace("et al",r"\textit{et al}")
    handle = ax.scatter(
        np.clip(subset["depth_[m]"], a_min=None, a_max=990),
        subset["poc_flux_[mmolC/(m^2_s)]"] * scale,
        marker="o",
        label=f"Sediment traps ({name})",
        edgecolors="black",
        s=4**2,
        lw=0.8,
    )
    legend_handles.append(handle)

oxygen_handle = ax.scatter(
    df_averaged["depth [m]"],
    m,
    color="#666",
    label="Oxygen method",
    marker="o",
    edgecolors="none",
    s=3**2,
    lw=0.8,
    zorder=-99,
)

legend_handles.append(oxygen_handle)

axis_scale_factor = (12 * 3600 * 24 * 365) / 1e9
secondary_ax = ax.secondary_yaxis(
    "right",
    functions=(lambda x: x / axis_scale_factor, lambda x: x * axis_scale_factor),
)
secondary_ax.set_ylabel(r"POC flux [nmol / m\textsuperscript{2} s]")

ax.set_xlabel("depth [m]")
ax.set_ylabel(r"POC flux [g / m\textsuperscript{2} year]")
ax.set_xlim([0, 1000])
ax.set_ylim([0, 12])


ax.legend(handles=legend_handles,loc="upper right")

# for i in range(len(left_handles.legend_handles)):
#     left_handles.legend_handles[i]._sizes = [5**2]
# for i in range(len(right_handles.legend_handles)):
#     right_handles.legend_handles[i]._sizes = [5**2]

# ax_left.set_xlim([0, 440])
# ax_right.set_xlim([0, 440])

fig.set_constrained_layout_pads(wspace=0)

plt.savefig(OUTPUT_FILE, dpi=300)

if __name__ == "__main__":
    plt.show()

plt.close(fig)
print(f"Saved {OUTPUT_FILE}")
