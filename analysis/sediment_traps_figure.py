import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# Paths
# =========================

HERE = Path(__file__).resolve().parent.parent

OUTPUT_FILE = HERE / "graphics" / "oxygen_compare.pdf"

INPUT_FILE_AANDERAA = HERE / "data" / "oxygen_exports_np_2018_aanderaa.csv"
INPUT_FILE_SEABIRD = HERE / "data" / "oxygen_exports_np_2018_seabird.csv"
INPUT_FILE_WINKLER = HERE / "data" / "oxygen_exports_np_2018_winkler.csv"

INPUT_FILE_ARGO = HERE / "data" / "all_oxygen_argo_np.csv"

STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

# =========================
# Figure settings
# =========================

FIGURE_WIDTH = 3.3
FIGURE_HEIGHT = 5

plt.style.use(STYLE_FILE)
plt.rcParams.update({"lines.marker": ""})

# =========================
# Load data
# =========================

df_a = pd.read_csv(INPUT_FILE_AANDERAA)
df_s = pd.read_csv(INPUT_FILE_SEABIRD)
df_w = pd.read_csv(INPUT_FILE_WINKLER)

df_argo = pd.read_csv(INPUT_FILE_ARGO)

df_a["PI"] = "Aandera"
df_s["PI"] = "Seabird"
df_w["PI"] = "Winkler"

df = pd.concat([df_a, df_s, df_w])


df_argo["depth_bin"] = 10 * ((df_argo["depth_[m]"] / 10).round())
df_averaged = df_argo.groupby("depth_bin")[
    ["depth_[m]", "oxygen_[umol/m^3]", "depth_bin"]
].apply("mean")
df_errors = df_argo.groupby("depth_bin")[
    ["depth_[m]", "oxygen_[umol/m^3]", "depth_bin"]
].apply("sem")

# =========================
# Plot
# =========================

fig, (ax_left, ax_right) = plt.subplots(
    ncols=2, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT), constrained_layout=True, sharey=True
)

ax_left.scatter(
    df_a["oxygen_[umol/L]"],
    df_a["depth_[m]"],
    s=0.1,
    color="C0",
    rasterized=True,
    label=r"Aanderaa \textit{et al}",
)

ax_left.scatter(
    df_s["oxygen_[umol/L]"],
    df_s["depth_[m]"],
    s=0.1,
    color="C2",
    rasterized=True,
    label=r"Seabird \textit{et al}",
)

ax_left.scatter(
    df_w["oxygen_[umol/L]"],
    df_w["depth_[m]"],
    s=0.1,
    color="C1",
    rasterized=True,
    label=r"Winkler \textit{et al}",
)


ax_left.axhline(
    1000,
    ls="--",
    color="#444",
)

ax_right.scatter(
    1e-3 * df_argo["oxygen_[umol/m^3]"],
    df_argo["depth_[m]"],
    s=0.1,
    color="#ccc",
    rasterized=True,
    label="ARGO",
)

m = 1e-3 * df_averaged["oxygen_[umol/m^3]"]
e = 1e-3 * df_errors["oxygen_[umol/m^3]"]
ax_right.plot(m, df_averaged["depth_[m]"], color="#000", label="ARGO, avg.")
ax_left.plot(m, df_averaged["depth_[m]"], color="#000", label="ARGO, avg.")

ax_left.set_ylim([0, 500])
ax_left.yaxis.set_inverted(True)

ax_left.set_ylabel("depth [m]")
ax_left.set_xlabel(r"oxygen [mmol/m\textsuperscript{3}]")


ax_right.set_xlabel(r"oxygen [mmol/m\textsuperscript{3}]")

left_handles = ax_left.legend(loc="lower right")
right_handles = ax_right.legend(loc="lower right")

for i in range(len(left_handles.legend_handles)):
    left_handles.legend_handles[i]._sizes = [5**2]
for i in range(len(right_handles.legend_handles)):
    right_handles.legend_handles[i]._sizes = [5**2]

ax_left.set_xlim([0, 440])
ax_right.set_xlim([0, 440])

fig.set_constrained_layout_pads(wspace=0)

plt.savefig(OUTPUT_FILE, dpi=300)

if __name__ == "__main__":
    plt.show()

plt.close(fig)
print(f"Saved {OUTPUT_FILE}")
