import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import datetime

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature

import cartopy.geodesic as cgeo
import shapely.geometry as sgeom

# =========================
# Paths
# =========================
HERE = pathlib.Path(__file__).resolve().parent
ARGO_DATA = HERE / ".." / "data" / "argo_papa_500.csv"

STYLE_FILE = HERE / ".." / "styles" / "oxygen.mplstyle"

OUTPUT_DIR = HERE / ".." / "graphics"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "papa_argo_data_sources.pdf"

# =========================
# Figure settings
# =========================
FIG_WIDTH = 6 * (1.26)
FIG_HEIGHT = 2 * (1.26) * (2 / 3.5)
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
# Load globe projection
# =========================

globe_proj = ccrs.Orthographic(central_longitude=-145, central_latitude=40)

# =========================
# Create figure
# =========================
fig, axes = plt.subplots(
    1,
    3,
    figsize=(FIG_WIDTH, FIG_HEIGHT),
    width_ratios=(1, 1, 2),
    # constrained_layout=True,
)

axes[0].remove()
axes[0] = fig.add_subplot(1, 3, 1, projection=globe_proj)

ax_globe, ax_left, ax_right = axes

ax_globe.set_extent([-158, -132, 40, 60], crs=ccrs.PlateCarree())

ax_globe.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#e6f0f7")
ax_globe.add_feature(
    cfeature.LAND.with_scale("50m"),
    facecolor="#f2efe9",
    edgecolor="black",
    linewidth=0.6,
)
ax_globe.add_feature(
    cfeature.BORDERS.with_scale("50m"),
    linestyle=":",
    linewidth=0.5,
    edgecolor="#555555",
)

circle_points = cgeo.Geodesic().circle(
    lon=-145.0,
    lat=50.0,
    radius=100_000,
    n_samples=100,
)
geom = sgeom.Polygon(circle_points)
ax_globe.add_geometries(
    [geom],
    crs=ccrs.PlateCarree(),
    facecolor="none",
    edgecolor="k",
    linewidth=0.8,
    zorder=10,
)


local_proj = ccrs.AzimuthalEquidistant(central_longitude=-145.0, central_latitude=50.0)
box_m = 150000
ax_globe.plot(
    [-box_m, box_m, box_m, -box_m, -box_m],
    [-box_m, -box_m, box_m, box_m, -box_m],
    color="k",
    linewidth=0.5,
    zorder=10,
    transform=local_proj,
)

gl = ax_globe.gridlines(
    crs=ccrs.PlateCarree(),
    draw_labels=True,
    linewidth=0.5,
    color="gray",
    alpha=0.6,
    linestyle="--",
)
gl.top_labels = False
gl.right_labels = False
gl.ylocator = mticker.MultipleLocator(4)

ax_globe.plot(
    -145, 50.0, marker="o", color="k", markersize=1, transform=ccrs.PlateCarree()
)
ax_globe.text(-155.5, 45.8, "Station PAPA", transform=ccrs.PlateCarree())

# =
# Argo data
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
    df.z * 1e-3,
    edgecolors="none",
    s=2,
    rasterized=True,
)

from matplotlib.patches import Circle

circle = Circle((0, 0), radius=100, fill=False)
ax_left.add_patch(circle)

ticks = [-100, 0, 100]
ticks_years = [2006, 2010, 2014, 2018, 2022, 2026]
tick_locations = pd.to_datetime([f"{year}-01-01" for year in ticks_years])
box = 150

ax_right.set_ylim([None, 2])
ax_right.invert_yaxis()  # ocean style
ax_right.set_xlabel("date")
ax_right.set_ylabel("depth [km]")
ax_right.set_xticks(tick_locations)
ax_right.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax_left.set_aspect("equal")
ax_left.set_xticks(ticks, labels=[-1, 0, 1])
ax_left.set_yticks(ticks, labels=[-1, 0, 1])
ax_left.set_xlim([-box, box])
ax_left.set_ylim([-box, box])
ax_left.set_xlabel("eastings [100 km]")
ax_left.set_ylabel("northings [100 km]")

LABEL_X = -0.13
LABEL_Y = 1.0
for ax, label in [
    (ax_globe, "a)"),
    (ax_left, "b)"),
    (ax_right, "c)"),
]:
    ax.text(
        LABEL_X,
        LABEL_Y,
        label,
        transform=ax.transAxes,
        fontsize=FONT_SIZE,
        zorder=999,
    )

plt.savefig(OUTPUT_FILE, bbox_inches="tight", pad_inches=0.05, dpi=700)

# if __name__ == "__main__":
#     plt.show()
