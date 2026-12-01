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

# # --- prepare style ---

# STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

# TABLEAU = list(mcolors.TABLEAU_COLORS)

# FIGURE_WIDTH = 6 * (1.15)
# FIGURE_HEIGHT = 2.5 * (1.15)

# plt.style.use(STYLE_FILE)
# plt.rcParams.update({"lines.marker": ""})

# # --- make figure ---

# fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

# plt.scatter(
#     AANDERA["depth"].pint.to("m").pint.m,
#     AANDERA["oxygen"].pint.to("mmol/m^3").pint.m,
#     c=tableau[0],
#     s=1,
#     rasterized=True,
#     edgecolors="none",
# )

# plt.scatter(
#     SEABIRD["depth"].pint.to("m").pint.m,
#     SEABIRD["oxygen"].pint.to("mmol/m^3").pint.m,
#     c=tableau[1],
#     s=1,
#     rasterized=True,
#     edgecolors="none",
# )

# plt.scatter(
#     WINKLER["depth"].pint.to("m").pint.m,
#     WINKLER["oxygen"].pint.to("mmol/m^3").pint.m,
#     c=tableau[2],
#     label="winkler survey",
#     edgecolors="none",
# )

# mock_anderaa = plt.scatter(
#     [0],
#     [0],
#     c=tableau[0],
#     label=r"anderaa float",
#     edgecolors="none",
# )
# mock_seabird = plt.scatter(
#     [0],
#     [0],
#     c=tableau[1],
#     label=r"seabird float",
#     edgecolors="none",
# )


# plt.plot(
#     AVERAGE_OXYGEN["depth"].pint.to("m").pint.m,
#     AVERAGE_OXYGEN["oxygen"].pint.to("mmol/m^3").pint.m,
#     c="k",
#     label=r"ARGO based mean",
#     lw=2,
#     zorder=1,
# )
# # n=0
# # for key, df in TIME_RESULTS.items():
    
# #     to_label = label_list[key]

# #     plt.plot(
# #         df["depth"].pint.m,
# #         df["oxygen"].pint.to("mmol/m^3").pint.m,
# #         c=TABLEAU[n + 3],
# #         lw=1,
# #         label=f"oxygen during {to_label}",
# #     )
# #     n += 1

# plt.legend(loc=(0.6, 0.6))

# plt.ylim(0, 330)
# plt.xlim(0, 1000)

# plt.ylabel(r"oxygen $\textrm{O}_2$ [$\textrm{mmol\,O}_2/\textrm{m}^3$]")
# plt.xlabel(r"depth $z$ [$\textrm{m}$]")

# plt.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.05)

# # plt.show()


# import matplotlib.pyplot as plt
# from pathlib import Path
# import matplotlib.colors as mcolors
# import matplotlib as mpl
# import pandas as pd
# import _pint_csv as _pint_csv
# import numpy as np
# import pint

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

TO_SAVE = HERE / "graphics" / "exports_oxygen_concentration.pdf"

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

(pred_leg,) = plt.plot(
    AVERAGE_OXYGEN["depth"].pint.m,
    AVERAGE_OXYGEN["oxygen"].pint.to("mmol/m^3").pint.m,
    c="k",
    label=f"deseasoned model",
    lw=1,
    zorder=99,
)

# small_points_color = TABLEAU[0]
small_points_color = "#444"

plt.scatter(
    AANDERA["depth"].pint.m,
    AANDERA["oxygen"].pint.to("mmol/m^3").pint.m,
    alpha=0.05,
    s=1,
    edgecolors="none",
    rasterized=True,
    zorder=0,
    c=small_points_color,
)

plt.scatter(
    WINKLER["depth"].pint.m,
    WINKLER["oxygen"].pint.to("mmol/m^3").pint.m,
    alpha=0.05,
    s=1,
    edgecolors="none",
    rasterized=True,
    zorder=0,
    c=small_points_color,
)

plt.scatter(
    SEABIRD["depth"].pint.m,
    SEABIRD["oxygen"].pint.to("mmol/m^3").pint.m,
    alpha=0.05,
    s=1,
    edgecolors="none",
    rasterized=True,
    zorder=0,
    c=small_points_color,
)

argo_leg = plt.scatter(
    [], [], label="EXPORTS measurements", edgecolors="none", c=small_points_color
)

plt.legend(
    loc="upper right",
    handlelength=1.0,
    handles=(pred_leg, argo_leg),
)

plt.xlim(0, 1000)
plt.ylim(0, 340)

plt.ylabel(r"oxygen concentration [$\textrm{mmol\,O}_2/\textrm{m}^3$]")
plt.xlabel(r"depth [$\textrm{m}$]")

# width = 5  # meters
# ARGO_OXYGEN["date"] = pd.to_datetime(ARGO_OXYGEN["date"], format="mixed")
# ARGO_OXYGEN["day_of_year"] = ARGO_OXYGEN["date"].dt.dayofyear.astype("pint[day]")

# for n, sel_depth in enumerate([20, 80, 140, 300, 500]):

#     avg_mask = (AVERAGE_OXYGEN["depth"].pint.m < sel_depth + width) & (
#         sel_depth - width < AVERAGE_OXYGEN["depth"].pint.m
#     )
#     avg_oxy = AVERAGE_OXYGEN["oxygen"][avg_mask].pint.m.mean()
#     mask = (ARGO_OXYGEN["depth"].pint.m < sel_depth + width) & (
#         sel_depth - width < ARGO_OXYGEN["depth"].pint.m
#     )
#     plot_df = ARGO_OXYGEN[mask]

#     ax_extra.scatter(
#         plot_df["day_of_year"].pint.m,
#         plot_df["oxygen"].pint.to("mmol/m^3").pint.m,
#         alpha=0.4,
#         s=2,
#         edgecolors="none",
#         rasterized=True,
#         color=TABLEAU20[2 * n + 1],
#         zorder=20 - 2 * n,
#     )

#     ax_main.scatter(
#         plot_df["depth"].pint.m,
#         plot_df["oxygen"].pint.to("mmol/m^3").pint.m,
#         alpha=0.4,
#         s=1,
#         edgecolors="none",
#         rasterized=True,
#         color=TABLEAU20[2 * n + 1],
#         zorder=20 - 2 * n,
#     )

#     seazon_map = (SEAZONALITY_PREDICTION["depth"] < sel_depth + width * 0.5) & (
#         sel_depth - width * 0.5 < SEAZONALITY_PREDICTION["depth"]
#     )
#     seazon_df = SEAZONALITY_PREDICTION[seazon_map].mean()

#     def time_series_depth(t):
#         return avg_oxy * np.exp(
#             seazon_df["cos_amplitude"] * np.cos(t * 2 * np.pi / 365)
#             + seazon_df["sin_amplitude"] * np.sin(t * 2 * np.pi / 365)
#         )

#     time_series = time_series_depth(np.linspace(0, 365, 365))

#     ax_extra.plot(
#         np.linspace(0, 365, 365),
#         time_series * 1e-3,
#         lw=1,
#         color=TABLEAU20[2 * n],
#         zorder=21,
#     )

# # ax_extra.set_xlim(0, 365)
# # ax_extra.set_xlabel(r"day of year $t$ [$\textrm{day}$]")


# month_boundaries = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365]
# month_centres = [(month_boundaries[i] + month_boundaries[i + 1]) / 2 for i in range(12)]
# month_labels = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
# ax_extra.set_xlim(0, 365)
# ax_extra.set_xticks(month_boundaries)
# ax_extra.set_xticklabels([])

# # Labels at month centres
# ax_extra.set_xticks(month_centres, minor=True)
# ax_extra.set_xticklabels(month_labels, minor=True)

# ax_extra.tick_params(axis="x", which="major", length=5)
# ax_extra.tick_params(axis="x", which="minor", length=0, pad=5)

plt.savefig(TO_SAVE, bbox_inches="tight", pad_inches=0.05, dpi=700)

plt.show()
