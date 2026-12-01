import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.colors as mcolors
import matplotlib as mpl
import pandas as pd
import _pint_csv as _pint_csv
import numpy as np
import pint

tableau = list(mcolors.TABLEAU_COLORS)

HERE = Path(__file__).resolve().parent.parent

DATA_PATH = HERE / "data"
INPUT_FILE_RESULTS = HERE / "analysis" / "results"

ARGO_PAPA_PATH = DATA_PATH / "argo_papa.csv"
AVERAGE_OXYGEN_PATH = INPUT_FILE_RESULTS / "average_days_argo.csv"

AANDERA_PATH = DATA_PATH / "oxygen_exports_np_2018_aanderaa.csv"
SEABIRD_PATH = DATA_PATH / "oxygen_exports_np_2018_seabird.csv"
WINKLER_PATH = DATA_PATH / "oxygen_exports_np_2018_winkler.csv"

# OUTPUT = HERE / "graphics" / "exports_oxygen_concentration.pdf"

times = {"jul": 365 / 2, "oct": 365 * (3 / 4)}
TIME_RESULTS_PATH = {
    key: INPUT_FILE_RESULTS / f"{key}_argo.csv" for key in times.keys()
}

# --- import data ---
ARGO_OXYGEN = _pint_csv.pint_pandas_from_csv(ARGO_PAPA_PATH)
AVERAGE_OXYGEN = _pint_csv.pint_pandas_from_csv(AVERAGE_OXYGEN_PATH)

TIME_RESULTS = {
    key: _pint_csv.pint_pandas_from_csv(path) for key, path in TIME_RESULTS_PATH.items()
}
label_list = {"jan": "January", "apr": "April", "jul": "July", "oct": "October"}

AANDERA = _pint_csv.pint_pandas_from_csv(AANDERA_PATH)
SEABIRD = _pint_csv.pint_pandas_from_csv(SEABIRD_PATH)
WINKLER = _pint_csv.pint_pandas_from_csv(WINKLER_PATH)
AANDERA["day"] = pd.to_datetime(AANDERA["date"], format="%Y%m%d").dt.day
SEABIRD["day"] = pd.to_datetime(SEABIRD["date"], format="%Y%m%d").dt.day
WINKLER["day"] = pd.to_datetime(WINKLER["date"], format="%Y%m%d").dt.day

# --- generate paths ---
times = {"jan": 0.0, "apr": 365 / 4, "jul": 365 / 2, "oct": 365 * (3 / 4)}

HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_ARGO_PAPA = HERE / "data" / "argo_papa.csv"
INPUT_FILE_RESULTS = HERE / "analysis" / "results"

INPUT_FILE_SEAZONALITY_PREDICTION = INPUT_FILE_RESULTS / "log_seazonality_argo.csv"
TIME_RESULTS_PATH = {
    key: INPUT_FILE_RESULTS / f"{key}_argo.csv" for key in times.keys()
}
AVERAGE_OXYGEN_OUTPUT = INPUT_FILE_RESULTS / "average_days_argo.csv"

TO_SAVE = HERE / "graphics" / "exports_teo_vs_exp.pdf"

# --- import data ---
ureg = pint.get_application_registry()

ARGO_OXYGEN = _pint_csv.pint_pandas_from_csv(INPUT_FILE_ARGO_PAPA)
SEAZONALITY_PREDICTION = _pint_csv.pint_pandas_from_csv(
    INPUT_FILE_SEAZONALITY_PREDICTION
)
# TIME_RESULTS = {
#     key: _pint_csv.pint_pandas_from_csv(path) for key, path in TIME_RESULTS_PATH.items()
# }
AVERAGE_OXYGEN = _pint_csv.pint_pandas_from_csv(AVERAGE_OXYGEN_OUTPUT)

label_list = {"jan": "January", "apr": "April", "jul": "July", "oct": "October"}

width = 5


def time_series_depth_vec(z_series, t_series):
    z = np.asarray(z_series.pint.m)[:, None]  # Shape: (N, 1)
    t = np.asarray(t_series)  # Shape: (N,)

    # Reference arrays as 1D row vectors: Shape (1, M)
    ref_oxy_z = np.asarray(AVERAGE_OXYGEN["depth"].pint.m)[None, :]
    ref_oxy_val = np.asarray(AVERAGE_OXYGEN["oxygen"].pint.m)

    ref_sea_z = np.asarray(SEAZONALITY_PREDICTION["depth"])[None, :]
    cos_amp = np.asarray(SEAZONALITY_PREDICTION["cos_amplitude"])
    sin_amp = np.asarray(SEAZONALITY_PREDICTION["sin_amplitude"])

    # 2D boolean masks: Shape (N, M)
    avg_mask = (ref_oxy_z < z + width) & (z - width < ref_oxy_z)
    sea_mask = (ref_sea_z < z + width * 0.5) & (z - width * 0.5 < ref_sea_z)

    # Masked means along axis 1 (suppresses warning if a depth has 0 matches)
    with np.errstate(invalid="ignore"):
        avg_oxy = np.where(avg_mask, ref_oxy_val, np.nan)
        avg_oxy_mean = np.nanmean(avg_oxy, axis=1)

        cos_mean = np.nanmean(np.where(sea_mask, cos_amp, np.nan), axis=1)
        sin_mean = np.nanmean(np.where(sea_mask, sin_amp, np.nan), axis=1)

    angle = t * 2 * np.pi / 365
    return avg_oxy_mean * np.exp(cos_mean * np.cos(angle) + sin_mean * np.sin(angle))


AANDERA["pred"] = time_series_depth_vec(AANDERA["depth"], AANDERA["day"])
WINKLER["pred"] = time_series_depth_vec(WINKLER["depth"], WINKLER["day"])
SEABIRD["pred"] = time_series_depth_vec(SEABIRD["depth"], SEABIRD["day"])


# --- prepare style ---
STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

TABLEAU = list(mcolors.TABLEAU_COLORS)
TABLEAU20 = mpl.colormaps["tab20"].colors

plt.style.use(STYLE_FILE)
plt.rcParams.update({"lines.marker": ""})

# plt.figure()

# ARGO_OXYGEN["date"] = pd.to_datetime(ARGO_OXYGEN["date"], format="ISO8601")
# ARGO_OXYGEN["year"] = ARGO_OXYGEN["date"].dt.year

# plt.hist(ARGO_OXYGEN["year"], 20)

# plt.show()
# plt.close()

xargs = np.linspace(0, 350)

FIGURE_WIDTH = 5 * 0.75
FIGURE_HEIGHT = 5 * 0.75
fig, axes = plt.subplots(
    # ncols=2,
    # nrows=1,
    figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
    # constrained_layout=True,
    # width_ratios=(2, 1),
    # sharey=True,
)

# ax_main, ax_extra = axes

for df in [AANDERA, WINKLER, SEABIRD]:
    plt.scatter(
        df["pred"] * 1e-3,
        df["oxygen"].pint.to("mmol/m^3").pint.m,
        # c="k",
        lw=1,
        zorder=0,
        rasterized=True,
        c=TABLEAU[0],
        alpha=0.05,
        edgecolors="none",
    )

plt.xlabel(r"ARGO model at given depth and day $\left[\textrm{mmol\,O}_2/\textrm{m}^3\right]$")
plt.ylabel(r"EXPORTS measurements $\left[\textrm{mmol\,O}_2/\textrm{m}^3\right]$")

plt.plot(xargs, xargs, ls="--", c="k", lw=1)

plt.xlim(0, 340)
plt.ylim(0, 340)

# plt.ylabel(r"oxygen concentration [$\textrm{mmol\,O}_2/\textrm{m}^3$]")
# plt.xlabel(r"depth [$\textrm{m}$]")

plt.savefig(TO_SAVE, bbox_inches="tight", pad_inches=0.05, dpi=700)

# plt.show()
