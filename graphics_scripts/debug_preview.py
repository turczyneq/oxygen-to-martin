import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import re

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent
all_data_files = (oxygen_dir / "data").glob("*.csv")

output_directory = oxygen_dir / "graphics" / "debug_plots"
output_directory.mkdir(parents=True, exist_ok=True)

def figheight(num):
    if num < 5:
        to_ret = 15
    else:
        to_ret = 3 * num
    return to_ret

fontsize = 12
plt.rcParams.update(
    {
        "font.family": "serif",
        "axes.labelsize": fontsize,
        "xtick.labelsize": fontsize,
        "ytick.labelsize": fontsize,
    }
)

unitless_columns = ["date"]
special_columns = ["depth_[m]", "index"]

for file in all_data_files:
    print("Debugging:")
    print(file.name)

    try:
        df = pd.read_csv(file)

        if len(set(df.columns).intersection(special_columns)) == 0:
            print("Warn: no special column found in dataframe. Using index as x-axis")
            df["index"] = df.index

        i = 0
        while special_columns[i] not in df.columns:
            i += 1

        x_column = special_columns[i]

        y_columns = [c for c in df.columns if c not in special_columns]

        fig, axes = plt.subplots(figsize=(15, figheight(len(y_columns))), nrows=len(y_columns), sharex=True)
        if len(y_columns) == 1:
            axes = [axes]

        rasterize = False
        if len(df) > 500:
            rasterize = True

        for c, ax in zip(y_columns, axes):

            ax.scatter(
                df[x_column],
                df[c],
                rasterized=rasterize,
            )

            if c not in unitless_columns:
                y_match = re.match(r"(.*)_[[](.*)[]]", c)
                y_name, y_units = (y_match[1], y_match[2])
                ax.set_ylabel(y_name + " " + y_units)

            if x_column not in unitless_columns and ax == axes[-1]:
                x_match = re.match(r"(.*)_[[](.*)[]]", x_column)
                x_name, x_units = (x_match[1], x_match[2])
                ax.set_xlabel(x_name + " " + x_units)

        plt.tight_layout()
        plt.savefig(output_directory / (file.stem + ".pdf"), dpi = 300)

    except Exception as e:
        print(f"Error while debugging: {file.name}")
        print(e)

# plt.scatter(
#     oxygen_argo_all["oxygen_[umol/L]"],
#     oxygen_argo_all["depth_[m]"],
#     c=tableau[0],
#     s=1,
#     rasterized=True,
#     label=r"all data of concentration"
# )

# plt.plot(
#     oxygen_argo_averaged["oxygen_[umol/L]"],
#     oxygen_argo_averaged["depth_[m]"],
#     c=tableau[3],
#     lw=3,
#     zorder=1,
# )

# plt.errorbar(
#     oxygen_argo_averaged["oxygen_[umol/L]"],
#     oxygen_argo_averaged["depth_[m]"],
#     xerr=oxygen_argo_averaged["sigma_oxygen_[umol/L]"],
#     yerr=oxygen_argo_averaged["sigma_depth_[m]"],
#     c=tableau[3],
#     # s=5,
#     fmt="o",
#     label=r"mean concentration",
#     # ec="k",
#     zorder=2,
# )

# plt.legend(loc=(0.5, 0.3), frameon=False, fontsize=fontsize)

# plt.ylim(5, 2200)
# plt.xlim(0, 330)
# # plt.yscale("log")
# plt.gca().invert_yaxis()

# plt.xlabel(r"oxygen concentration $O_2$ [$\mu\textrm{molO}_2/\textrm{L}$]")
# plt.ylabel(r"depth $z$ [$\textrm{m}$]")

# to_save = oxygen_dir / "graphics" / "argo_oxygen_concentration.pdf"
# plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)
