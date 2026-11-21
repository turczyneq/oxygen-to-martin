import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.colors as mcolors
import matplotlib as mpl
import pandas as pd
import _pint_csv as _pint_csv
import numpy as np
import pint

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

TO_SAVE = HERE / "graphics" / "argo_oxygen_and_shallow.pdf"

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

FIGURE_WIDTH = 6 * (1.15)
FIGURE_HEIGHT = 2.5 * (1.15)

plt.style.use(STYLE_FILE)
plt.rcParams.update({"lines.marker": ""})

# --- make figure ---
fig, axes = plt.subplots(
    # 1,
    # 2,
    figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
    # width_ratios=(2, 1),
)

# n = 0
# for key, df in TIME_RESULTS.items():

#     to_label = label_list[key]

#     axes.plot(
#         df["depth"].pint.m,
#         df["oxygen"].pint.to("mmol/m^3").pint.m,
#         c=TABLEAU[1 + n],
#         lw=1,
#         label=f"oxygen in {to_label}",
#     )
#     n += 1

(pred_leg,) = axes.plot(
    AVERAGE_OXYGEN["depth"].pint.m,
    AVERAGE_OXYGEN["oxygen"].pint.to("mmol/m^3").pint.m,
    c="k",
    label=f"average over time",
    lw=1,
    zorder=99,
)

# axes.plot(
#     AVERAGE_OXYGEN["depth"].pint.m,
#     AVERAGE_OXYGEN["oxygen"].pint.to("mmol/m^3").pint.m
#     - AVERAGE_OXYGEN["oxygen_se"].pint.to("mmol/m^3").pint.m,
#     c="k",
#     label=f"uncertainty of average",
#     lw=0.5,
#     ls="--",
#     zorder=99,
# )

# axes.plot(
#     AVERAGE_OXYGEN["depth"].pint.m,
#     AVERAGE_OXYGEN["oxygen"].pint.to("mmol/m^3").pint.m
#     + AVERAGE_OXYGEN["oxygen_se"].pint.to("mmol/m^3").pint.m,
#     c="k",
#     lw=0.5,
#     ls="--",
#     zorder=99,
# )

axes.scatter(
    ARGO_OXYGEN["depth"].pint.m,
    ARGO_OXYGEN["oxygen"].pint.to("mmol/m^3").pint.m,
    alpha=0.05,
    s=1,
    edgecolors="none",
    rasterized=True,
    zorder=0,
    c=TABLEAU[0],
)

argo_leg = axes.scatter(
    [],
    [],
    label="ARGO floats measurements",
    edgecolors="none",
)

axes.legend(loc=(0.0, 0.0), handlelength=1.0, handles=(pred_leg, argo_leg))

axes.set_xlim(0, 1000)
axes.set_ylim(0, 340)
# axes.set_yscale("log")
# axes.set_gca().invert_yaxis()

axes.set_ylabel(r"oxygen $\textrm{O}_2$ [$\textrm{mmol\,O}_2/\textrm{m}^3$]")
axes.set_xlabel(r"depth $z$ [$\textrm{m}$]")

ax_ins = axes.inset_axes([0.45, 0.35, 0.4, 0.65])

width = 5
ARGO_OXYGEN["date"] = pd.to_datetime(ARGO_OXYGEN["date"], format="mixed")
ARGO_OXYGEN["day_of_year"] = ARGO_OXYGEN["date"].dt.dayofyear.astype("pint[day]")

argo_leg = ()
pred_leg = ()
n = 0
for sel_depth in [15, 75, 225, 500]:

    avg_mask = (AVERAGE_OXYGEN["depth"].pint.m < sel_depth + width) & (
        sel_depth - width < AVERAGE_OXYGEN["depth"].pint.m
    )

    avg_oxy = AVERAGE_OXYGEN["oxygen"][avg_mask].pint.m.mean()

    mask = (ARGO_OXYGEN["depth"].pint.m < sel_depth + width) & (
        sel_depth - width < ARGO_OXYGEN["depth"].pint.m
    )
    plot_df = ARGO_OXYGEN[mask]
    ax_ins.scatter(
        plot_df["day_of_year"].pint.m,
        plot_df["oxygen"].pint.to("mmol/m^3").pint.m,
        alpha=0.4,
        s=2,
        edgecolors="none",
        rasterized=True,
        color=TABLEAU20[2 * n + 1],
        zorder=20 - 2 * n,
    )

    seazon_map = (SEAZONALITY_PREDICTION["depth"] < sel_depth + width * 0.5) & (
        sel_depth - width * 0.5 < SEAZONALITY_PREDICTION["depth"]
    )
    seazon_df = SEAZONALITY_PREDICTION[seazon_map].mean()

    def time_series_depth(t):
        return avg_oxy * np.exp(
            seazon_df["cos_amplitude"] * np.cos(t * 2 * np.pi / 365)
            + seazon_df["sin_amplitude"] * np.sin(t * 2 * np.pi / 365)
        )

    time_series = time_series_depth(np.linspace(0, 365, 365))

    ax_ins.plot(
        np.linspace(0, 365, 365),
        time_series * 1e-3,
        lw=1,
        color=TABLEAU20[2 * n],
        zorder=21 - 2 * n,
    )

    argo_leg += (
        ax_ins.scatter(
            [],
            [],
            s=2,
            edgecolors="none",
            color=TABLEAU20[2 * n + 1],
            label=rf"$z={sel_depth}$ m",
        ),
    )

    pred_leg += (
        (
            ax_ins.plot(
                [],
                [],
                lw=1,
                color=TABLEAU20[2 * n],
                zorder=21 - 2 * n,
                label=rf"$z={sel_depth}$ m",
            )
        )[0],
    )

    n += 1

leg_1 = ax_ins.legend(loc=(1.0, 0.45), handles=argo_leg, handlelength=0.8)
leg_2 = ax_ins.legend(loc=(1.0, -0.05), handles=pred_leg, handlelength=0.8)

ax_ins.text(
    1.01,
    0.88,
    r"ARGO $\textrm{O}_2$ at",
    transform=ax_ins.transAxes,
)
ax_ins.text(
    1.01,
    0.38,
    "prediction at",
    transform=ax_ins.transAxes,
)

ax_ins.add_artist(leg_1)
ax_ins.add_artist(leg_2)

ax_ins.set_xlim(0, 365)
# ax_ins.set_ylim(250, 330)
# ax_ins.set_yscale("log")
# ax_ins.set_gca().invert_yaxis()

ax_ins.set_ylabel(r"oxygen $\textrm{O}_2$ [$\textrm{mmol\,O}_2/\textrm{m}^3$]")
ax_ins.set_xlabel(r"day of year $t$ [$\textrm{day}$]")

plt.savefig(TO_SAVE, bbox_inches="tight", pad_inches=0.05, dpi=700)
