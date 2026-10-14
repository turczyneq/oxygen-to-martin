import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import datetime

# =========================
# Paths
# =========================
HERE = pathlib.Path(__file__).resolve().parent
ARGO_DATA = HERE / ".." / "data" / "argo_papa_500.csv"

STYLE_FILE = HERE / ".." / "styles" / "oxygen.mplstyle"

OUTPUT_DIR = HERE / ".." / "graphics"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "argo_data_sources.pdf"

# =========================
# Figure settings
# =========================
FIG_WIDTH = 6 * (1.05)
FIG_HEIGHT = 2 * (1.05)
FONT_SIZE = 9

plt.style.use(STYLE_FILE)
plt.rcParams.update({"lines.marker": ""})  # no default markers

# =========================
# Load data
# =========================

df_raw = pd.read_csv(ARGO_DATA)

df_raw = df_raw.rename(
    columns={
        "eastings_wrt_station [m]": "e",
        "northings_wrt_station [m]": "n",
        "date [No Unit]": "date_string",
        "depth [m]": "z",
    }
)[["e", "n", "z", "date_string"]]
df_raw["date"] = pd.to_datetime(df_raw["date_string"], format="ISO8601")

# =========================
# Create figure
# =========================
fig, axs = plt.subplots(
    1,
    2,
    figsize=(FIG_WIDTH, FIG_HEIGHT),
    width_ratios=(1, 2),
    constrained_layout=True,
)

ax_left, ax_right = axs

# =
# Plot
# =

df_raw["dist"] = np.sqrt(df_raw.e**2 + df_raw.n**2)
df = df_raw.query("dist < 100_000")

ax_left.scatter(
    df_raw.e / 1000,
    df_raw.n / 1000,
    edgecolors="none",
    s=2,
    c="C1",
    rasterized=True,
)
ax_left.scatter(
    df.e / 1000,
    df.n / 1000,
    edgecolors="none",
    s=2,
    label="pts",
    c="C0",
    rasterized=True,
)
ax_left.scatter(
    [0],
    [0],
    edgecolors="none",
    label="station",
    c="k",
)

ax_right.scatter(
    df.date,
    df.z,
    edgecolors="none",
    s=2,
    rasterized=True,
)

from matplotlib.patches import Circle

circle = Circle((0, 0), radius=100, fill=False)
ax_left.add_patch(circle)

ticks = [-100, 0, 100]
box = 150

ax_right.set_ylim([None, 2000])
ax_right.invert_yaxis()  # ocean style
ax_right.set_xlabel("date")
ax_right.set_ylabel("depth $z$ [m]")
ax_left.set_aspect("equal")
ax_left.set_xticks(ticks)
ax_left.set_yticks(ticks)
ax_left.set_xlim([-box, box])
ax_left.set_ylim([-box, box])
ax_left.set_xlabel("eastings $x$ [km]")
ax_left.set_ylabel("northings $y$ [km]")

LABEL_X = -0.15
LABEL_Y = 1.0
for ax, label in [
    (ax_left, "a)"),
    (ax_right, "b)"),
]:
    ax.text(
        LABEL_X,
        LABEL_Y,
        label,
        transform=ax.transAxes,
        fontsize=FONT_SIZE,
        zorder=999,
    )

plt.savefig(OUTPUT_FILE, bbox_inches="tight", pad_inches=0.01, dpi=700)

# if __name__ == "__main__":
#     plt.show()
