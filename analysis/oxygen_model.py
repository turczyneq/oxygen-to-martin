import pint_csv
from pathlib import Path
import json
import pint
import pandas as pd

import numpy as np

import statsmodels.api as sm

HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_ARGO_ALOHA = HERE / "data" / "argo_aloha.csv"
INPUT_FILE_ARGO_PAPA = HERE / "data" / "argo_papa.csv"
INPUT_FILE_ARGO_PAPSO = HERE / "data" / "argo_papso.csv"

INPUT_FILE_SEDIMENT_PAPA = HERE / "data" / "poc_flux_estapa_2020.csv"
INPUT_FILE_SEDIMENT_PAPSO = HERE / "data" / "poc_flux_giering_2014.csv"
INPUT_FILE_SEDIMENT_LONG = HERE / "raw_data" / "poc_flux_long.csv"

INPUT_FILE_CONSTANTS = HERE / "physical_values.json"
STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

OUTPUT_FILE_LOC = HERE / "graphics"

STATIONS = {
    "aloha": INPUT_FILE_ARGO_ALOHA,
    "papa": INPUT_FILE_ARGO_PAPA,
    "papso": INPUT_FILE_ARGO_PAPSO,
}
DEPTH_BIN_SIZE_SHALLOW = 100
DEPTH_BIN_SIZE_DEEP = 200
DEPTH_BIN_TYPE_SWITCH = 900

TIME_BIN_SIZE = 30
BIN_SIZE_TRAPS = 50


# =========================
# Physical quantities
# =========================

ureg = pint.get_application_registry()

with open(INPUT_FILE_CONSTANTS, "r") as file:
    PHYSICAL_QUANTITIES = json.load(file)


def from_constants(name):
    return PHYSICAL_QUANTITIES[name]["value"]


MOLECULAR_WEIGHT = 12 * ureg("g/mol")
eddy_surface = from_constants("eddy_surface") * ureg("m^2/s")
eddy_quiescent = from_constants("eddy_quiescent") * ureg("m^2/s")
eddy_attenuation = from_constants("eddy_attenuation") * ureg("1/m")

# =========================
# Load long data
# =========================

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

# =========================
# Make a class that analyses the oxygen
# =========================


class OxygenDataStation:
    """
    TODO TODO TODO make a single matrix builder!!!
    """

    def __init__(
        self,
        df_full,
        depth_type_switch=DEPTH_BIN_TYPE_SWITCH,
        depth_bin_size_shallow=DEPTH_BIN_SIZE_SHALLOW,
        depth_bin_size_deep=DEPTH_BIN_SIZE_DEEP,
    ):
        """
        Initialize the model, generate the depth bins and change date into days from the beggining of year
        """
        self.df = df_full.copy()
        self.depth_type_switch = depth_type_switch
        self.depth_bin_size_shallow = depth_bin_size_shallow
        self.depth_bin_size_deep = depth_bin_size_deep
        self.adjust_seasonality = False
        self.adjust_float_id = False
        self.adjust_horizontal = False
        self.oxygen_units = self.df["oxygen"].pint.units
        self.depth_units = self.df["depth"].pint.units

        self._prepare_data()
        self._compute_depth_bins()

        print(
            "Dependence only on z and t done, to adjust for other run station.make_fit()\nWARNING! station.make_fit() is computationally intesive"
        )
        self.X = self.create_X_matrix(
            adjust_seasonality=True, adjust_float_id=False, adjust_horizontal=False
        )
        self.y = pd.DataFrame({"oxygen": self.df["oxygen"].pint.m * 1.0e-5})
        self.model = sm.OLS(self.y, self.X).fit()

    def _prepare_data(self):
        """
        get dates, all float ids and max depth
        """
        self.df["date"] = pd.to_datetime(self.df["date"], format="mixed")
        self.df["day_of_year"] = self.df["date"].dt.dayofyear.astype("pint[day]")
        self.max_depth = np.max(self.df["depth"].pint.m)
        self.df['wmo_id'] = self.df["float_id"].str.split('_').str[0]
        self.floats_ids = self.df["wmo_id"].unique()

    def _compute_depth_bins(self):
        """
        create a depth bins list unique to a site
        """
        shallow_depths = self.df["depth"][
            self.df["depth"].pint.m <= self.depth_type_switch
        ]
        deep_depths = self.df["depth"][self.df["depth"].pint.m > self.depth_type_switch]

        shallow_bins = DEPTH_BIN_SIZE_SHALLOW * (
            (shallow_depths / DEPTH_BIN_SIZE_SHALLOW).pint.m.round()
        )
        deep_bins = DEPTH_BIN_SIZE_DEEP * (
            (deep_depths / DEPTH_BIN_SIZE_DEEP).pint.m.round()
        )
        self.depth_bins_list = np.array(
            sorted(shallow_bins.unique())[:-1] + sorted(deep_bins.unique())
        )

    def create_X_matrix(
        self,
        adjust_seasonality=True,
        adjust_float_id=True,
        adjust_horizontal=True,
    ):
        X_matrix = pd.DataFrame()
        n_bins = len(self.depth_bins_list) - 1

        self.adjust_seasonality = adjust_seasonality
        self.adjust_float_id = adjust_float_id
        self.adjust_horizontal = adjust_horizontal

        # ===========================
        # fit a curve for depth
        # ===========================

        depth_dict = {"intercept": np.ones_like(self.df["depth"].pint.m)}

        for n, depth_bin in enumerate(self.depth_bins_list[:-1]):
            depth_dict[f"depth_coeff_{n}"] = self.df["depth"].pint.m - depth_bin
            depth_dict[f"depth_coeff_{n}"] = np.maximum(
                depth_dict[f"depth_coeff_{n}"], 0
            )
            depth_dict[f"depth_coeff_{n}"] = (
                np.minimum(
                    depth_dict[f"depth_coeff_{n}"],
                    self.depth_bins_list[n + 1] - depth_bin,
                )
                / self.depth_bin_size_deep
            )

        X_matrix = pd.DataFrame(depth_dict)

        # ===========================
        # adjust for seazonality
        # ===========================

        if adjust_seasonality:

            sin_dict = {
                "intercept_sin": np.sin(
                    (2 * np.pi / 365) * self.df["day_of_year"].pint.m
                )
            }
            cos_dict = {
                "intercept_cos": np.cos(
                    (2 * np.pi / 365) * self.df["day_of_year"].pint.m
                )
            }

            for n in range(n_bins):
                cos_dict[f"depth_coeff_cos_{n}"] = (
                    cos_dict["intercept_cos"] * depth_dict[f"depth_coeff_{n}"]
                )

                sin_dict[f"depth_coeff_sin_{n}"] = (
                    sin_dict["intercept_sin"] * depth_dict[f"depth_coeff_{n}"]
                )

            X_matrix = pd.concat(
                [
                    X_matrix,
                    pd.DataFrame(cos_dict),
                    pd.DataFrame(sin_dict),
                ],
                axis=1,
            )
        # ===========================
        # adjust for float id
        # ===========================

        if adjust_float_id:
            float_df = pd.get_dummies(self.df["wmo_id"], drop_first=True) * 1.0

            X_matrix = pd.concat(
                [X_matrix, float_df],
                axis=1,
            )

        # ===========================
        # adjust for northing/southing
        # ===========================

        if adjust_horizontal:

            horizontal_dict = {
                "intercept_north": self.df["norhtings_wrt_station"].pint.m,
                "intercept_east": self.df["eastings_wrt_station"].pint.m,
            }

            for n in range(n_bins):
                horizontal_dict[f"depth_coeff_north_{n}"] = (
                    horizontal_dict["intercept_north"] * depth_dict[f"depth_coeff_{n}"]
                )

            for n in range(n_bins):
                horizontal_dict[f"depth_coeff_east_{n}"] = (
                    horizontal_dict["intercept_east"] * depth_dict[f"depth_coeff_{n}"]
                )

            X_matrix = pd.concat(
                [
                    X_matrix,
                    pd.DataFrame(horizontal_dict),
                ],
                axis=1,
            )

        self.X = X_matrix

        return X_matrix

    def make_fit(self, print_summary=True, **kwargs):

        self.X = self.create_X_matrix(**kwargs)
        self.model = sm.OLS(self.y, self.X).fit()

        if print_summary:
            print(self.model.summary())

    def _get_depth_series(self, t, zargs):
        series_given_t = pd.DataFrame()
        n_bins = len(self.depth_bins_list) - 1

        for n, depth_bin in enumerate(self.depth_bins_list[:-1]):
            series_given_t[f"depth_coeff_{n}"] = zargs - depth_bin
            series_given_t[f"depth_coeff_{n}"] = np.maximum(
                series_given_t[f"depth_coeff_{n}"], 0
            )
            series_given_t[f"depth_coeff_{n}"] = (
                np.minimum(
                    series_given_t[f"depth_coeff_{n}"],
                    self.depth_bins_list[n + 1] - depth_bin,
                )
            ) / self.depth_bin_size_deep

        series_given_t["intercept"] = 1.0

        if self.adjust_seasonality:
            series_given_t["intercept_sin"] = np.sin((2 * np.pi / 365) * t)
            series_given_t["intercept_cos"] = np.cos((2 * np.pi / 365) * t)
            cos_dict = {
                f"depth_coeff_cos_{n}": (
                    series_given_t["intercept_cos"] * series_given_t[f"depth_coeff_{n}"]
                )
                for n in range(n_bins)
            }
            sin_dict = {
                f"depth_coeff_sin_{n}": (
                    series_given_t["intercept_sin"] * series_given_t[f"depth_coeff_{n}"]
                )
                for n in range(n_bins)
            }

            series_given_t = pd.concat(
                [
                    series_given_t,
                    pd.DataFrame(cos_dict),
                    pd.DataFrame(sin_dict),
                ],
                axis=1,
            )

        if self.adjust_float_id:
            float_dict = {
                # float_id: self.X[float_id].mean() * df_plot_avg_time["intercept"]
                float_id: 0 * series_given_t["intercept"]
                for float_id in self.floats_ids
            }

            series_given_t = pd.concat(
                [
                    series_given_t,
                    pd.DataFrame(float_dict),
                ],
                axis=1,
            )

        if self.adjust_horizontal:
            horizontal_dict = {
                "intercept_north": series_given_t["intercept"] * 0,
                "intercept_east": series_given_t["intercept"] * 0,
            }

            for n in range(n_bins):
                horizontal_dict[f"depth_coeff_north_{n}"] = (
                    horizontal_dict["intercept_north"]
                    * series_given_t[f"depth_coeff_{n}"]
                )

                horizontal_dict[f"depth_coeff_east_{n}"] = (
                    horizontal_dict["intercept_east"]
                    * series_given_t[f"depth_coeff_{n}"]
                )

            series_given_t = pd.concat(
                [
                    series_given_t,
                    pd.DataFrame(horizontal_dict),
                ],
                axis=1,
            )

        return self.model.get_prediction(series_given_t[self.X.columns]).summary_frame()

    def _get_days_series(self, z, targs):
        series_given_z = pd.DataFrame()
        n_bins = len(self.depth_bins_list) - 1

        for n, depth_bin in enumerate(self.depth_bins_list[:-1]):
            series_given_z[f"depth_coeff_{n}"] = z * np.ones_like(targs) - depth_bin
            series_given_z[f"depth_coeff_{n}"] = np.maximum(
                series_given_z[f"depth_coeff_{n}"], 0
            )
            series_given_z[f"depth_coeff_{n}"] = (
                np.minimum(
                    series_given_z[f"depth_coeff_{n}"],
                    self.depth_bins_list[n + 1] - depth_bin,
                )
            ) / self.depth_bin_size_deep

        series_given_z["intercept"] = 1.0

        if self.adjust_seasonality:
            series_given_z["intercept_sin"] = np.sin((2 * np.pi / 365) * targs)
            series_given_z["intercept_cos"] = np.cos((2 * np.pi / 365) * targs)
            cos_dict = {
                f"depth_coeff_cos_{n}": (
                    series_given_z["intercept_cos"] * series_given_z[f"depth_coeff_{n}"]
                )
                for n in range(n_bins)
            }
            sin_dict = {
                f"depth_coeff_sin_{n}": (
                    series_given_z["intercept_sin"] * series_given_z[f"depth_coeff_{n}"]
                )
                for n in range(n_bins)
            }

            series_given_z = pd.concat(
                [
                    series_given_z,
                    pd.DataFrame(cos_dict),
                    pd.DataFrame(sin_dict),
                ],
                axis=1,
            )
        if self.adjust_float_id:
            float_dict = {
                # float_id: self.X[float_id].mean() * df_plot_sel_z["intercept"]
                float_id: 0 * series_given_z["intercept"]
                for float_id in self.floats_ids
            }

            series_given_z = pd.concat(
                [
                    series_given_z,
                    pd.DataFrame(float_dict),
                ],
                axis=1,
            )

        if self.adjust_horizontal:
            horizontal_dict = {
                "intercept_north": series_given_z["intercept"] * 0,
                "intercept_east": series_given_z["intercept"] * 0,
            }

            for n in range(n_bins):
                horizontal_dict[f"depth_coeff_north_{n}"] = (
                    horizontal_dict["intercept_north"]
                    * series_given_z[f"depth_coeff_{n}"]
                )

                horizontal_dict[f"depth_coeff_east_{n}"] = (
                    horizontal_dict["intercept_east"]
                    * series_given_z[f"depth_coeff_{n}"]
                )

            series_given_z = pd.concat(
                [
                    series_given_z,
                    pd.DataFrame(horizontal_dict),
                ],
                axis=1,
            )

        return self.model.get_prediction(series_given_z[self.X.columns]).summary_frame()

    def _get_seasonality(self, zargs):
        d0 = self._get_depth_series(0, zargs)
        d90 = self._get_depth_series(365 / 4, zargs)
        d180 = self._get_depth_series(365 / 2, zargs)
        d270 = self._get_depth_series(365 * (3 / 4), zargs)

        cos_amplitude = (d0["mean"] - d180["mean"]) / 2
        cos_amplitude_sem = np.sqrt(d0["mean_se"] ** 2 + d180["mean_se"] ** 2) / 2

        sin_amplitude = (d90["mean"] - d270["mean"]) / 2
        sin_amplitude_sem = np.sqrt(d90["mean_se"] ** 2 + d270["mean_se"] ** 2) / 2

        total_amplitude = np.sqrt(cos_amplitude**2 + sin_amplitude**2)
        total_amplitude_sem = (
            np.sqrt(
                (cos_amplitude * cos_amplitude_sem) ** 2
                + (sin_amplitude * sin_amplitude_sem) ** 2
            )
            / total_amplitude
        )
        resulting_df = pd.DataFrame(
            {
                "cos_amplitude": cos_amplitude,
                "cos_amplitude_sem": cos_amplitude_sem,
                "sin_amplitude_sem": sin_amplitude_sem,
                "sin_amplitude": sin_amplitude,
                "total_amplitude": total_amplitude,
                "total_amplitude_sem": total_amplitude_sem,
            }
        )
        return resulting_df

    def _get_average_depth_series(self, zargs):
        series_given_t = pd.DataFrame()
        n_bins = len(self.depth_bins_list) - 1

        for n, depth_bin in enumerate(self.depth_bins_list[:-1]):
            series_given_t[f"depth_coeff_{n}"] = zargs - depth_bin
            series_given_t[f"depth_coeff_{n}"] = np.maximum(
                series_given_t[f"depth_coeff_{n}"], 0
            )
            series_given_t[f"depth_coeff_{n}"] = (
                np.minimum(
                    series_given_t[f"depth_coeff_{n}"],
                    self.depth_bins_list[n + 1] - depth_bin,
                )
            ) / self.depth_bin_size_deep

        series_given_t["intercept"] = 1.0

        if self.adjust_seasonality:
            series_given_t["intercept_sin"] = 0
            series_given_t["intercept_cos"] = 0
            cos_dict = {
                f"depth_coeff_cos_{n}": (
                    series_given_t["intercept_cos"] * series_given_t[f"depth_coeff_{n}"]
                )
                for n in range(n_bins)
            }
            sin_dict = {
                f"depth_coeff_sin_{n}": (
                    series_given_t["intercept_sin"] * series_given_t[f"depth_coeff_{n}"]
                )
                for n in range(n_bins)
            }

            series_given_t = pd.concat(
                [
                    series_given_t,
                    pd.DataFrame(cos_dict),
                    pd.DataFrame(sin_dict),
                ],
                axis=1,
            )

        if self.adjust_float_id:
            float_dict = {
                # float_id: self.X[float_id].mean() * df_plot_avg_time["intercept"]
                float_id: 0 * series_given_t["intercept"]
                for float_id in self.floats_ids
            }

            series_given_t = pd.concat(
                [
                    series_given_t,
                    pd.DataFrame(float_dict),
                ],
                axis=1,
            )

        if self.adjust_horizontal:
            horizontal_dict = {
                "intercept_north": series_given_t["intercept"] * 0,
                "intercept_east": series_given_t["intercept"] * 0,
            }

            for n in range(n_bins):
                horizontal_dict[f"depth_coeff_north_{n}"] = (
                    horizontal_dict["intercept_north"]
                    * series_given_t[f"depth_coeff_{n}"]
                )

                horizontal_dict[f"depth_coeff_east_{n}"] = (
                    horizontal_dict["intercept_east"]
                    * series_given_t[f"depth_coeff_{n}"]
                )

            series_given_t = pd.concat(
                [
                    series_given_t,
                    pd.DataFrame(horizontal_dict),
                ],
                axis=1,
            )

        return self.model.get_prediction(series_given_t[self.X.columns]).summary_frame()

    def get_depth_series(self, t, zargs):
        resulting_series = self._get_depth_series(t, zargs)
        for col in resulting_series.columns:
            resulting_series[col] = resulting_series[col].astype(
                f"pint[{self.oxygen_units}]"
            )
        resulting_series["depth"] = pd.Series(zargs)
        resulting_series["depth"] = resulting_series["depth"].astype(
            f"pint[{self.oxygen_units}]"
        )

        return resulting_series

    def get_days_series(self, z, targs):
        resulting_series = self._get_days_series(z, targs)
        for col in resulting_series.columns:
            resulting_series[col] = resulting_series[col].astype(
                f"pint[{self.oxygen_units}]"
            )
        resulting_series["time"] = pd.Series(targs).astype("pint[day]")

        return resulting_series

    def get_seasonality(self, zargs):
        resulting_series = self._get_seasonality(zargs)
        for col in resulting_series.columns:
            resulting_series[col] = resulting_series[col].astype(
                f"pint[{self.oxygen_units}]"
            )
        resulting_series["depth"] = pd.Series(zargs)
        resulting_series["depth"] = resulting_series["depth"].astype(
            f"pint[{self.oxygen_units}]"
        )

        return resulting_series

    def get_average_depth_series(self, zargs):
        resulting_series = self._get_average_depth_series(zargs)
        for col in resulting_series.columns:
            resulting_series[col] = resulting_series[col].astype(
                f"pint[{self.oxygen_units}]"
            )
        resulting_series["depth"] = pd.Series(zargs)
        resulting_series["depth"] = resulting_series["depth"].astype(
            f"pint[{self.oxygen_units}]"
        )

        return resulting_series

    def compute_flux(self):
        # Compute carbon flux (for refference see paper TODO) in the middle of depth bins
        derivative_units = self.oxygen_units / ureg.meter

        zargs = (self.depth_bins_list[1:] + self.depth_bins_list[:-1]) / 2
        avg = self._get_average_depth_series(zargs)

        result_dict = {
            "depth": zargs,
            "oxygen": avg["mean"],
            "oxygen_se": avg["mean_se"],
            "oxy_derivative": [
                self.model.params[f"depth_coeff_{n}"] / self.depth_bin_size_deep
                for n in range(len(self.depth_bins_list) - 1)
            ],
            "oxy_derivative_se": [
                self.model.bse[f"depth_coeff_{n}"] / self.depth_bin_size_deep
                for n in range(len(self.depth_bins_list) - 1)
            ],
        }
        result_df = pd.DataFrame(result_dict)
        # ============================
        # Set units from initial df to result_df
        # ============================
        result_df["depth"] = result_df["depth"].astype(f"pint[{self.depth_units}]")
        result_df["oxygen"] = result_df["oxygen"].astype(f"pint[{self.oxygen_units}]")
        result_df["oxygen_se"] = result_df["oxygen_se"].astype(
            f"pint[{self.oxygen_units}]"
        )
        result_df["oxy_derivative"] = result_df["oxy_derivative"].astype(
            f"pint[{derivative_units}]"
        )
        result_df["oxy_derivative_se"] = result_df["oxy_derivative_se"].astype(
            f"pint[{derivative_units}]"
        )
        # ============================
        # Compute vertical carbon flux
        # ============================
        kappa = (
            eddy_surface * np.exp(-eddy_attenuation * result_df["depth"])
            + eddy_quiescent
        )
        result_df["carbon_flux"] = -kappa * result_df["oxy_derivative"]
        result_df["carbon_flux"] = (
            result_df["carbon_flux"] - result_df["carbon_flux"].iloc[0]
        )
        result_df["carbon_flux_sem"] = kappa * result_df["oxy_derivative_se"]

        return result_df


if __name__ == "__main__":
    print(
        " ===================================================================================\n",
        "This is a test run, some things in papa station will be computed to see if the class works\n",
        "===================================================================================\n"
    
    )
    papa_df_full = pint_csv.pint_pandas_from_csv(STATIONS["papa"])

    papa_oxygen = OxygenDataStation(papa_df_full)

    papa_oxygen.make_fit(
        adjust_seasonality=True, adjust_float_id=True, adjust_horizontal=False
    )

    zargs = np.linspace(0, 2000, 1500)
    targs = np.linspace(0, 365, 365)

    depth_100_days = papa_oxygen.get_depth_series(100, zargs)
    time_series = papa_oxygen.get_days_series(100, targs)
    papa_oxygen.get_seasonality(zargs)
    papa_oxygen.get_average_depth_series(zargs)
    print(depth_100_days)


# plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

# mask = (750 < papa_df_full["depth"].pint.m) & (papa_df_full["depth"].pint.m < 850)

# plt.scatter(
#     papa_df_full[mask]["day_of_year"].pint.m,
#     np.log(papa_df_full[mask]["oxygen"].pint.m),
#     c=TABLEAU[0],
#     rasterized=True,
# )

# df_plot_avg_time_prediction = get_days_series(800)
# plt.plot(
#     targs,
#     df_plot_avg_time_prediction["mean"],
#     ls="-",
#     lw=3,
#     label=f"mean",
#     c=TABLEAU[1],
#     marker="None",
# )

# plt.plot(
#     targs,
#     df_plot_avg_time_prediction["mean_ci_lower"],
#     ls="--",
#     marker="None",
#     label=f"mean_ci_lower",
#     c=TABLEAU[1],
# )

# plt.plot(
#     targs,
#     df_plot_avg_time_prediction["mean_ci_upper"],
#     ls="--",
#     marker="None",
#     label=f"mean_ci_upper",
#     c=TABLEAU[1],
# )

# plt.show()

# raise RuntimeError

# df_plot_avg_time_prediction = get_depth_series(
#     papa_df_full["day_of_year"].pint.m.mean()
# )

# plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

# plt.scatter(papa_df_full["depth"].pint.m, papa_df_full["oxygen"].pint.m)

# plt.plot(
#     zargs,
#     df_plot_avg_time_prediction["mean"],
#     ls="-",
#     label="mean",
# )

# plt.plot(
#     zargs,
#     df_plot_avg_time_prediction["mean_ci_lower"],
#     ls="-",
#     marker="None",
#     label="mean_ci_lower",
# )

# plt.plot(
#     zargs,
#     df_plot_avg_time_prediction["mean_ci_upper"],
#     ls="-",
#     marker="None",
#     label="mean_ci_upper",
# )

# plt.xlabel("depth")
# plt.ylabel("oxygen")

# plt.legend(loc=(0.8, 0.8))

# plt.show()


# colors = [CMAP(mth / (len(floats_ids) - 1)) for mth in range(0, len(floats_ids) + 1)]
# for n, float_id in enumerate(floats_ids):
#     mask = papa_df_full["float_id"] == float_id
#     plt.plot(
#         papa_df_full[mask]["day_of_year"].pint.m,
#         papa_df_full[mask]["predicted_oxygen"].pint.m,
#         ls="-",
#         c=colors[n],
#         marker="None",
#     )


# papa_df_full["deviation_oxygen"] = papa_df_full["oxygen"] - average_depth_dependence(
#     papa_df_full["depth"].pint.m
# ) * ureg("µmol/m^3")


# plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

# plt.scatter(papa_df_full["day_of_year"].pint.m, papa_df_full["deviation_oxygen"].pint.m)

# plt.show()


# papa_df_full["time"]

# results = {}
# for key, station_path in STATIONS.items():

#     station = (pint_csv.pint_pandas_from_csv(station_path)).sort_values(by="depth")
#     station["bin"] = DEPTH_BIN_SIZE * (
#         (station["depth"] / DEPTH_BIN_SIZE).pint.m.round()
#     )
#     print(station.keys())
#     raise RuntimeError

#     average_station = pd.DataFrame()
#     average_station = (
#         station[["bin", "depth", "oxygen"]].groupby("bin", observed=False).agg("mean")
#     )

#     average_station["eddy_diffusivity"] = (
#         eddy_surface * np.exp(-eddy_attenuation * average_station["depth"])
#         + eddy_quiescent
#     )

#     z = 0.5 * (average_station["depth"].shift(1) + average_station["depth"])
#     kappa = eddy_surface * np.exp(-eddy_attenuation * z) + eddy_quiescent

#     dz = average_station["depth"].diff()
#     doxy = average_station["oxygen"].diff()

#     carbon_flux = -kappa * doxy / dz

#     to_plot = pd.DataFrame()

#     to_plot["depth"] = z
#     to_plot["carbon_flux"] = carbon_flux
#     to_plot = to_plot[to_plot["carbon_flux"].notna()]
#     to_plot["carbon_flux"] = to_plot["carbon_flux"] - to_plot["carbon_flux"].iloc[0]

#     lat = station["station_lat"].iloc[0]
#     lon = station["station_lon"].iloc[0]

#     df_long["bin"] = BIN_SIZE_TRAPS * (
#         (df_long["depth"] / BIN_SIZE_TRAPS).pint.m.round()
#     )
#     df_long["carbon_flux_no_unit"] = df_long["carbon_flux"].pint.to("nmol/m^2/s").pint.m

#     station_sediment = df_long[
#         (df_long["Latitude"] < lat + 3)
#         & (lat - 3 < df_long["Latitude"])
#         & (lon - 3 < df_long["Longitude"])
#         & (df_long["Longitude"] < lon + 3)
#         # & (df_long["Reference"] != "Timothy et al. 2013, pers. comm.")
#     ]

#     station_average = (
#         station_sediment.groupby("bin")[["depth", "carbon_flux"]].mean().reset_index()
#     )

#     station_error = (
#         station_sediment.groupby("bin")["carbon_flux_no_unit"].sem().reset_index()
#     )
#     station_error["carbon_flux"] = station_error["carbon_flux_no_unit"].astype(
#         "pint[nmol/m^2/s]"
#     )

#     results[key] = {
#         "oxy": to_plot.copy(),
#         "all_sed": station_sediment.copy(),
#         "avg_sed": station_average.copy(),
#         "err_sed": station_error.copy(),
#     }

# # =========================
# # Make Plot
# # =========================

# n_stations = len(results.items())
# fig, axes = plt.subplots(
#     nrows=n_stations,
#     figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
#     sharex=True,
# )

# n = 0
# for key, station in results.items():

#     axes[n].scatter(
#         station["oxy"]["depth"].pint.to("m").pint.m,
#         station["oxy"]["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
#         # label=f"long data",
#         c="0.7",
#         s=2,
#     )

#     axes[n].scatter(
#         station["all_sed"]["depth"].pint.to("m").pint.m,
#         station["all_sed"]["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
#         # label=f"long data",
#         alpha=0.1,
#     )

#     axes[n].errorbar(
#         station["avg_sed"]["depth"].pint.to("m").pint.m,
#         station["avg_sed"]["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
#         yerr=station["err_sed"]["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
#         label=f"long data",
#         ls="",
#     )

#     if key == "papa":
#         local = pint_csv.pint_pandas_from_csv(INPUT_FILE_SEDIMENT_PAPA)
#         axes[n].scatter(
#             local["depth"].pint.to("m").pint.m,
#             local["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
#             label=f"external experiments",
#         )
#     elif key == "papso":
#         local = pint_csv.pint_pandas_from_csv(INPUT_FILE_SEDIMENT_PAPSO)
#         local["carbon_flux"] = local["carbon_flux"] / MOLECULAR_WEIGHT
#         axes[n].scatter(
#             local["depth"].pint.to("m").pint.m,
#             local["carbon_flux"].pint.to("nmol/m^2/s").pint.m,
#             label=f"external experiments",
#         )

#     axes[n].text(
#         0.4,
#         0.9,
#         f"station {key}",
#         ha="center",
#         transform=axes[n].transAxes,
#     )
#     axes[n].set_ylabel(r"poc flux [nmol/$\textrm{m}^2$ s]")
#     axes[n].set_xlim(0, 1100)
#     axes[n].set_ylim(0, 50)
#     axes[n].legend(loc="upper right")

#     n += 1

# axes[-1].set_xlabel("depth")
# fig.subplots_adjust(hspace=0)

# to_save = HERE / "analysis" / "old" / f"fluxes_all.pdf"

# plt.savefig(to_save, bbox_inches="tight", pad_inches=0.05)

# # plt.show()
