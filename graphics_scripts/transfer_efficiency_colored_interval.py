import _pint_csv as _pint_csv
from pathlib import Path
import json

import pint
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# ============================================================
# Paths
# ============================================================

HERE = Path(__file__).resolve().parent.parent

SENSITIVITY_ANALYSIS_SURFACE = (
    HERE / "analysis" / "results" / "vary_surface_diffusivity.csv"
)
SENSITIVITY_ANALYSIS_QUIESCENT = (
    HERE / "analysis" / "results" / "vary_quiescent_diffusivity.csv"
)

INPUT_FILE_CONSTANTS = HERE / "physical_values.json"
STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

OUTPUT_FILE_LOC = HERE / "graphics"
OUTPUT_FILE_LOC.mkdir(parents=True, exist_ok=True)


# ============================================================
# Physical quantities
# ============================================================

ureg = pint.get_application_registry()

with open(INPUT_FILE_CONSTANTS, "r") as file:
    PHYSICAL_QUANTITIES = json.load(file)


def from_constants(name):
    """Return a physical quantity with its associated units."""
    return PHYSICAL_QUANTITIES[name]["value"] * ureg(PHYSICAL_QUANTITIES[name]["units"])


MOLECULAR_WEIGHT = 12 * ureg("g/mol")
eddy_unit = ureg("m^2/s")

eddy_surface = from_constants("eddy_surface")
eddy_surface_sem = from_constants("eddy_surface_sem")

eddy_quiescent = from_constants("eddy_quiescent")
eddy_quiescent_sem = from_constants("eddy_quiescent_sem")

eddy_attenuation = from_constants("eddy_attenuation")

sigma_1_to_95CI = 1.96


# ============================================================
# Plot settings
# ============================================================

FIGURE_WIDTH = 7 * 1.15
FIGURE_HEIGHT = 2.5 * 1.15

N_INTERPOLATION_POINTS = 500

plt.style.use(STYLE_FILE)

TABLEAU = list(mcolors.TABLEAU_COLORS.values())

COLOR_FULL = "gray"
COLOR_INTERVAL = TABLEAU[0]
COLOR_HANDLE = "black"
COLOR_REFERENCE = "#ccc"


# ============================================================
# Load sensitivity analysis
# ============================================================

vary_surface = _pint_csv.pint_pandas_from_csv(SENSITIVITY_ANALYSIS_SURFACE)

vary_quiescent = _pint_csv.pint_pandas_from_csv(SENSITIVITY_ANALYSIS_QUIESCENT)


def extract_transfer_efficiency(df, parameter):
    """
    Extract transfer efficiency and its SEM at the first depth > 500 m.

    Returns
    -------
    data : ndarray, shape (n, 3)
        Columns are:
        0: eddy diffusivity in m^2/s
        1: transfer efficiency
        2: transfer efficiency SEM
    """
    index = df.loc[df["depth"] > 500 * ureg.m, "depth"].iloc[0]

    rows = []

    for key, group in df.groupby(parameter):
        depth_data = group.loc[group["depth"] == index]

        if depth_data.empty:
            continue

        rows.append(
            [
                float(key / eddy_unit),
                float(depth_data["transfer_efficiency"].iloc[0]),
                float(depth_data["transfer_efficiency_sem_pure_oxy"].iloc[0]),
            ]
        )

    data = np.asarray(rows, dtype=float)

    # Ensure interpolation is performed on sorted x coordinates.
    data = data[np.argsort(data[:, 0])]

    return data


te_500m_vary_surface = extract_transfer_efficiency(
    vary_surface,
    "eddy_surface",
)

te_500m_vary_quiescent = extract_transfer_efficiency(
    vary_quiescent,
    "eddy_quiescent",
)


# ============================================================
# Interpolation
# ============================================================


def interpolate_data(data, x_min, x_max, n_points=500):
    """
    Interpolate transfer efficiency and SEM onto a logarithmic x-grid.

    The interpolated grid includes the requested plot boundaries.
    """
    x = data[:, 0]
    y = data[:, 1]
    y_sem = data[:, 2]

    if np.any(x <= 0):
        raise ValueError(
            "All diffusivity values must be positive for logarithmic interpolation."
        )

    # Clip the interpolation domain to the available data.
    x_min = max(x_min, x.min())
    x_max = min(x_max, x.max())

    if x_min >= x_max:
        raise ValueError("The requested interpolation range does not overlap the data.")

    # 500 evenly spaced points in log-space.
    x_interp = np.geomspace(x_min, x_max, n_points)

    # Interpolate y and SEM against log(x), consistent with log-space sampling.
    log_x = np.log(x)
    log_x_interp = np.log(x_interp)

    y_interp = np.interp(
        log_x_interp,
        log_x,
        y,
    )

    y_sem_interp = np.interp(
        log_x_interp,
        log_x,
        y_sem,
    )

    return x_interp, y_interp, y_sem_interp


# ============================================================
# Plotting helpers
# ============================================================


def make_handle(
    ax,
    eddy_value,
    eddy_sem,
    height=5,
    handle=2,
):
    """Draw an SEM handle using the exact physical interval boundaries."""
    x_low = float((eddy_value - eddy_sem) / eddy_unit)
    x_high = float((eddy_value + eddy_sem) / eddy_unit)

    ax.plot(
        [x_low, x_high],
        [height, height],
        color=COLOR_HANDLE,
        lw=1,
        zorder=5,
    )

    ax.plot(
        [x_low, x_low],
        [height - handle, height + handle],
        color=COLOR_HANDLE,
        lw=1,
        zorder=5,
    )

    ax.plot(
        [x_high, x_high],
        [height - handle, height + handle],
        color=COLOR_HANDLE,
        lw=1,
        zorder=5,
    )


def plot_sensitivity(
    ax,
    data,
    eddy_value,
    eddy_sem,
    x_limits,
    xlabel,
    xticks,
    xticklabels,
):
    """
    Plot the complete sensitivity curve in gray and highlight the
    exact SEM interval in Tableau color.

    All curves and confidence bands use a shared 500-point
    interpolated grid.
    """
    # --------------------------------------------------------
    # Interpolate the entire plot range before plotting.
    # --------------------------------------------------------

    x_min, x_max = x_limits

    x, y, y_sem = interpolate_data(
        data,
        x_min,
        x_max,
        n_points=N_INTERPOLATION_POINTS,
    )

    y_percent = 100 * y
    ci_percent = 100 * y_sem * sigma_1_to_95CI

    # --------------------------------------------------------
    # Full dataset: gray curve and confidence interval.
    # --------------------------------------------------------

    ax.fill_between(
        x,
        y_percent + ci_percent,
        y_percent - ci_percent,
        color=COLOR_FULL,
        alpha=0.2,
        zorder=0,
        lw=0,
        # label="95% CI from model",
    )

    ax.plot(
        x,
        y_percent,
        color=COLOR_FULL,
        lw=1.5,
        zorder=1,
        label="oxygen model",
    )

    # --------------------------------------------------------
    # Exact SEM interval.
    # --------------------------------------------------------

    x_low = float((eddy_value - eddy_sem) / eddy_unit)
    x_high = float((eddy_value + eddy_sem) / eddy_unit)

    # Clip the highlighted interval to the visible plot range.
    x_low_visible = max(x_low, x_min)
    x_high_visible = min(x_high, x_max)

    if x_low_visible < x_high_visible:
        # Include both interval boundaries exactly.
        # The interval uses the same interpolated curve as the full plot.
        interval_mask = (x > x_low_visible) & (x < x_high_visible)

        x_interval = np.concatenate(
            (
                [x_low_visible],
                x[interval_mask],
                [x_high_visible],
            )
        )

        # Remove any duplicate coordinates and keep them sorted.
        x_interval = np.unique(x_interval)

        # Interpolate the curve and SEM at the interval coordinates.
        log_x_interval = np.log(x_interval)
        log_x = np.log(x)

        y_interval = np.interp(
            log_x_interval,
            log_x,
            y,
        )

        y_sem_interval = np.interp(
            log_x_interval,
            log_x,
            y_sem,
        )

        y_interval_percent = 100 * y_interval
        ci_interval_percent = 100 * y_sem_interval * sigma_1_to_95CI

        # Colored confidence interval.
        ax.fill_between(
            x_interval,
            y_interval_percent + ci_interval_percent,
            y_interval_percent - ci_interval_percent,
            color=COLOR_INTERVAL,
            alpha=0.4,
            zorder=2,
            lw=0,
            label="literature range",
        )

        # Colored curve.
        ax.plot(
            x_interval,
            y_interval_percent,
            color=COLOR_INTERVAL,
            lw=1.5,
            zorder=3,
        )

    # --------------------------------------------------------
    # Reference line and SEM handle.
    # --------------------------------------------------------

    x_central = float(eddy_value / eddy_unit)

    ax.axvline(
        x_central,
        color=COLOR_REFERENCE,
        ls="-",
        lw=0.5,
        zorder=0,
    )

    make_handle(
        ax,
        eddy_value,
        eddy_sem,
        height=5,
        handle=2,
    )

    # --------------------------------------------------------
    # Axis formatting.
    # --------------------------------------------------------

    ax.set_xscale("log")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, 100)

    ax.set_xlabel(xlabel)
    ax.set_xticks(xticks, labels=xticklabels)
    ax.minorticks_off()


# ============================================================
# Figure
# ============================================================

fig, axes = plt.subplots(
    ncols=2,
    figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
    sharey=True,
    gridspec_kw={
        "hspace": 0,
        "wspace": 0.1,
    },
)


# ============================================================
# Surface diffusivity
# ============================================================

surf_low_lim = te_500m_vary_surface[0, 0]
surf_up_lim = te_500m_vary_surface[-1, 0]

custom_ticks_surf = [2e-4, 5e-4, 1e-3, 2e-3]
custom_labels_surf = [
    r"$0.2$",
    r"$0.5$",
    r"$1$",
    r"$2$",
]

plot_sensitivity(
    ax=axes[0],
    data=te_500m_vary_surface,
    eddy_value=eddy_surface,
    eddy_sem=eddy_surface_sem,
    x_limits=(surf_low_lim, surf_up_lim),
    xlabel=r"$K_\mathrm{surface}$ [$10^{-3}\;\mathrm{m}^2$/s]",
    xticks=custom_ticks_surf,
    xticklabels=custom_labels_surf,
)

axes[0].set_ylabel(r"$\mathrm{TE}(z = 500 \mathrm{m})$  [\%]")

axes[0].legend(
    # loc=(0.01, 0.7),
    loc="upper left",
    labelspacing=0.5,
    # frameon=True,
    # framealpha=0.9,
    # edgecolor="none",
)


# ============================================================
# Quiescent diffusivity
# ============================================================

quie_low_lim = te_500m_vary_quiescent[0, 0]
quie_up_lim = te_500m_vary_quiescent[-1, 0]

custom_ticks_quie = [2e-6, 5e-6, 1e-5, 2e-5, 5e-5]
custom_labels_quie = [
    r"$0.2$",
    r"$0.5$",
    r"$1$",
    r"$2$",
    r"$5$",
]

plot_sensitivity(
    ax=axes[1],
    data=te_500m_vary_quiescent,
    eddy_value=eddy_quiescent,
    eddy_sem=eddy_quiescent_sem,
    x_limits=(quie_low_lim, quie_up_lim),
    xlabel=r"$K_\mathrm{deep}$ [$10^{-5}\;\mathrm{m}^2$/s]",
    xticks=custom_ticks_quie,
    xticklabels=custom_labels_quie,
)

axes[1].set_ylabel(r"$\mathrm{TE}(z = 500 \mathrm{m})$  [\%]")


# ============================================================
# Save figure
# ============================================================

to_save = OUTPUT_FILE_LOC / "vary_eddy.pdf"

plt.savefig(
    to_save,
    bbox_inches="tight",
    pad_inches=0.05,
)

plt.show()
