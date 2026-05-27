import pint_csv
from pathlib import Path
import json
import pint
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_ARGO_ALOHA = HERE / "data" / "argo_aloha.csv"
INPUT_FILE_ARGO_PAPA = HERE / "data" / "argo_papa.csv"

INPUT_FILE_SEDIMENT_LONG = HERE / "raw_data" / "poc_flux_long.csv"

INPUT_FILE_CONSTANTS = HERE / "physical_values.json"
STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

STATIONS = {
    "aloha": INPUT_FILE_ARGO_ALOHA,
    "papa": INPUT_FILE_ARGO_PAPA,
}
BIN_SIZE = 30

ureg = pint.get_application_registry()

# physical values

with open(INPUT_FILE_CONSTANTS, "r") as file:
    PHYSICAL_QUANTITIES = json.load(file)


def from_constants(name):
    return PHYSICAL_QUANTITIES[name]["value"]


MOLECULAR_WEIGHT = 12 * ureg("g/mol")
eddy_surface = 0 * ureg("m^2/s")  # from_constants("eddy_surface")
eddy_quiescent = from_constants("eddy_quiescent") * ureg("m^2/s")
eddy_attenuation = from_constants("eddy_attenuation") * ureg("1/m")


df_long = pd.read_csv(INPUT_FILE_SEDIMENT_LONG)
df_long = df_long.rename(
    columns={
        "Depth water [m] (Sediment trap deployment depth)": "depth",
        "POC flux [mg/m**2/day]": "carbon_flux",
    }
)

df_long["depth"] = df_long["depth"].astype("pint[m]")
df_long["carbon_flux"] = (
    df_long["carbon_flux"].astype("pint[mg/m^2/day]") / MOLECULAR_WEIGHT
).pint.to("mmol/m^2/s")

df_long = df_long[df_long["carbon_flux"].notna()]

# compute gradient

results = {}
for key, station_path in STATIONS.items():

    station = (pint_csv.pint_pandas_from_csv(station_path)).sort_values(by="depth")
    station["bin"] = BIN_SIZE * ((station["depth"] / BIN_SIZE).pint.m.round())

    average_station = pd.DataFrame()
    average_station = (
        station[["bin", "depth", "oxygen"]].groupby("bin", observed=False).agg("mean")
    )

    average_station["eddy_diffusivity"] = (
        eddy_surface * np.exp(-eddy_attenuation * average_station["depth"])
        + eddy_quiescent
    )

    z = 0.5 * (average_station["depth"].shift(1) + average_station["depth"])
    kappa = eddy_surface * np.exp(-eddy_attenuation * z) + eddy_quiescent

    dz = average_station["depth"].diff()
    doxy = average_station["oxygen"].diff()

    carbon_flux = -kappa * doxy / dz

    to_plot = pd.DataFrame()

    to_plot["depth"] = z
    to_plot["carbon_flux"] = carbon_flux
    to_plot = to_plot[to_plot["carbon_flux"].notna()]
    to_plot["carbon_flux"] = to_plot["carbon_flux"] - to_plot["carbon_flux"].iloc[0]

    lat = station["station_lat"].iloc[0]
    lon = station["station_lon"].iloc[0]

    df_long["bin"] = BIN_SIZE * ((df_long["depth"] / BIN_SIZE).pint.m.round())

    station_sediment = df_long[
        (df_long["Latitude"] < lat + 2)
        & (lat - 2 < df_long["Latitude"])
        & (lon - 2 < df_long["Longitude"])
        & (df_long["Longitude"] < lat - 2)
        # & (df_long["Reference"] != "Timothy et al. 2013, pers. comm.")
    ]

    station_sediment = station_sediment.groupby("bin")[["depth", "carbon_flux"]].mean().reset_index()

    results[key] = {"oxy": to_plot.copy(), "sed": station_sediment.copy()}


plt.style.use(STYLE_FILE)
plt.figure()

df = results["papa"]["sed"]

plt.scatter(
    df["depth"].pint.to("m").pint.m,
    df["carbon_flux"].pint.to("nmol/m**2/s").pint.m,
    # label=f"reference {grpname}",
)

# for key, station in results.items():
#     # plt.scatter(
#     #     station["oxy"]["depth"].pint.to('m').pint.m,
#     #     station["oxy"]["carbon_flux"].pint.to('mmol/m**2/s').pint.m,
#     #     label=f"station {key}, oxygen",
#     # )

#     plt.scatter(
#         station["sed"]["depth"].pint.to('m').pint.m,
#         station["sed"]["carbon_flux"].pint.to('nmol/m**2/s').pint.m,
#         label=f"station {key}, sediment",
#     )

plt.xlim(0, 1000)

plt.xlabel("depth")
plt.ylabel(r"poc flux [nmol/$\textrm{m}^2$ s]")
plt.legend()

plt.show()
