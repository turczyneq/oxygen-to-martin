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
DEPTH_BIN_SIZE_SHALLOW = 50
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
# Functions to analyse oxygen
# =========================


def _prepare_data(df):
    """
    get dates, all float ids and max depth
    """
    df_fixed = df.copy()
    df_fixed["date"] = pd.to_datetime(df["date"], format="mixed")
    df_fixed["day_of_year"] = df_fixed["date"].dt.dayofyear.astype("pint[day]")
    df_fixed["wmo_id"] = df["float_id"].str.split("_").str[0]

    return df_fixed


def _prepare_data_analysis(
    df,
    depth_type_switch=DEPTH_BIN_TYPE_SWITCH,
    depth_bin_size_shallow=DEPTH_BIN_SIZE_SHALLOW,
    depth_bin_size_deep=DEPTH_BIN_SIZE_DEEP,
):
    """
    create a depth bins
    """
    df_prepared = _prepare_data(df)

    mask = df["depth"].pint.m <= depth_type_switch
    shallow_depths = df["depth"][mask]
    deep_depths = df["depth"][~mask]

    shallow_bins = depth_bin_size_shallow * (
        (shallow_depths / depth_bin_size_shallow).pint.m.round()
    )
    deep_bins = depth_bin_size_deep * (
        (deep_depths / depth_bin_size_deep).pint.m.round()
    )
    bin_list = np.array(sorted(shallow_bins.unique())[:-1] + sorted(deep_bins.unique()))

    all_float_ids = df_prepared["wmo_id"].unique()

    return df_prepared, {"bin_list": bin_list, "all_float_ids": all_float_ids}


def create_value_matrix(
    df,
    info_dict,
    adjust_seasonality=True,
    adjust_float_id=True,
    adjust_horizontal=True,
):

    depth_bins = info_dict["bin_list"]
    all_float_ids = info_dict["all_float_ids"]
    X_matrix = pd.DataFrame()
    n_bins = len(depth_bins) - 1
    widths = np.diff(depth_bins)
    vertical_normalisation = widths[-1]

    try:
        depth = df["depth"].pint.m
        day_of_year = df["day_of_year"].pint.m
        norhtings_wrt_station = df["norhtings_wrt_station"].pint.m
        eastings_wrt_station = df["eastings_wrt_station"].pint.m
    except:
        depth = df["depth"]
        day_of_year = df["day_of_year"]
        norhtings_wrt_station = df["norhtings_wrt_station"]
        eastings_wrt_station = df["eastings_wrt_station"]

    # ===========================
    # fit a curve for depth
    # ===========================

    depth_dict = {"intercept": np.ones_like(depth)}

    # TODO change naming to depth_bottom_top or sth

    for n, depth_bin in enumerate(depth_bins[:-1]):
        depth_dict[f"depth_coeff_{n}"] = depth - depth_bin
        depth_dict[f"depth_coeff_{n}"] = (
            np.clip(depth_dict[f"depth_coeff_{n}"], 0, widths[n])
            / vertical_normalisation
        )

    # np.array - depth N
    # np.array - bin_left M
    # np.array - bin_right M    
    # basis = np.clip(
    #     (depth[:,np.newaxis] - bin_left[np.newaxis,:]) / (bin_right[np.newaxis,:] - bin_left[np.newaxis,:]),
    # amin=0,amax=1) * (bin_right[np.newaxis,:] - bin_left[np.newaxis,:]) / vertical_normalisation
    # pd.DataFrame(basis, columns = [f"depth_{l}_{u}" for (l,u) in zip(left,right)])


    # df["costam"].clip(lower=a,upper=b)

    X_matrix = pd.DataFrame(depth_dict)
    df_depth = pd.DataFrame(depth_dict)

    # ===========================
    # adjust for seazonality
    # ===========================

    if adjust_seasonality:

        sin_dict = {"intercept_sin": np.sin((2 * np.pi / 365) * day_of_year)}
        cos_dict = {"intercept_cos": np.cos((2 * np.pi / 365) * day_of_year)}

        df_cos = (np.cos((2 * np.pi / 365) * day_of_year)).mul(df_depth,axis=1).add_prefix("cos_")
        df_sin = (np.sin((2 * np.pi / 365) * day_of_year)).mul(df_depth,axis=1).add_prefix("sin_")

        X_matrix = pd.concat(
            [
                X_matrix,
                df_cos,
                df_sin,
            ],
            axis=1,
        )
    # ===========================
    # adjust for float id
    # ===========================

    if adjust_float_id:

        # TODO get_dummies has a feature for this

        # get dummies is incopatible with list of 0 in df["wmo_id"]
        # float_df = pd.get_dummies(df["wmo_id"], drop_first=True) * 1.0

        float_dict = {}
        for float_id in all_float_ids[1:]:
            float_dict[float_id] = (df["wmo_id"] == float_id) * 1.0
        float_df = pd.DataFrame(float_dict)

        X_matrix = pd.concat(
            [X_matrix, pd.DataFrame(float_dict)],
            axis=1,
        )

    # ===========================
    # adjust for northing/southing
    # ===========================

    if adjust_horizontal:

        # TODO just like sin/cos

        horizontal_dict = {"intercept_north": norhtings_wrt_station}

        for n in range(n_bins):
            horizontal_dict[f"depth_coeff_north_{n}"] = (
                horizontal_dict["intercept_north"] * depth_dict[f"depth_coeff_{n}"]
            )

        horizontal_dict["intercept_east"] = eastings_wrt_station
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

    return X_matrix


def make_fit(station_df, info_dict, print_summary=True, **kwargs):

    X = create_value_matrix(station_df, info_dict, **kwargs)

    # TODO check if y has negative values - print cases where problems exist

    y = pd.DataFrame({"oxygen": np.log(station_df["oxygen"].pint.m)})
    model = sm.OLS(y, X).fit()

    if print_summary:
        print(model.summary())

    return model, X


def get_depth_series(model, X_initial, info_dict, t, zargs, **kwargs):

    to_prediction_matrix = pd.DataFrame({"depth": zargs})
    to_prediction_matrix["day_of_year"] = t
    to_prediction_matrix["wmo_id"] = 0
    to_prediction_matrix["norhtings_wrt_station"] = 0
    to_prediction_matrix["eastings_wrt_station"] = 0

    to_predict = create_value_matrix(to_prediction_matrix, info_dict, **kwargs)

    return model.get_prediction(to_predict[X_initial.columns]).summary_frame()


def get_average_series(model, X_initial, info_dict, zargs, **kwargs):

    # TODO pandaic version
    # test = pd.merge(pd.Series(5,name='a'), pd.Series(np.linspace(0, 365, 7),name='b'), how="cross")


    targs = np.linspace(0, 365, 500)
    z_tuple = [z * np.ones_like(targs) for z in zargs]
    t_tuple = [targs for z in zargs]
    zcol = np.hstack(z_tuple)
    tcol = np.hstack(t_tuple)

    to_prediction_matrix = pd.DataFrame({"depth": zcol})
    to_prediction_matrix["day_of_year"] = tcol
    to_prediction_matrix["wmo_id"] = 0
    to_prediction_matrix["norhtings_wrt_station"] = 0
    to_prediction_matrix["eastings_wrt_station"] = 0

    to_predict = create_value_matrix(to_prediction_matrix, info_dict, **kwargs)

    prediction = model.get_prediction(to_predict[X_initial.columns]).summary_frame()
    prediction["depth"] = zcol
    prediction["oxy"] = np.exp(prediction["mean"])
    prediction["oxy_sem_to_average"] = (prediction["mean_se"] * prediction["oxy"]) ** 2

    mean_df = pd.DataFrame()

    # TODO indicate if using transformed (log) dependent variable or derived (nonlog)

    mean_df["mean"] = prediction[["depth", "oxy"]].groupby(["depth"]).mean()

    # TODO f(beta) = f(beta_0) + 1/2 d_beta_i d_beta_j f(beta_0) paramcov_ij


    mean_df["mean_se"] = np.sqrt(
        (prediction[["depth", "oxy_sem_to_average"]]).groupby(["depth"]).mean()
    )
    mean_df = mean_df.reset_index()
    mean_df["depth"] = zargs

    return mean_df


def get_days_series(model, X_initial, info_dict, z, targs, **kwargs):

    to_prediction_matrix = pd.DataFrame({"day_of_year": targs})
    to_prediction_matrix["depth"] = z
    to_prediction_matrix["wmo_id"] = 0
    to_prediction_matrix["norhtings_wrt_station"] = 0
    to_prediction_matrix["eastings_wrt_station"] = 0

    to_predict = create_value_matrix(to_prediction_matrix, info_dict, **kwargs)

    return model.get_prediction(to_predict[X_initial.columns]).summary_frame()


def get_seasonality(model, X_initial, info_dict, zargs, **kwargs):

    d0 = get_depth_series(model, X_initial, info_dict, 0, zargs, **kwargs)
    d90 = get_depth_series(model, X_initial, info_dict, 365 / 4, zargs, **kwargs)
    d180 = get_depth_series(model, X_initial, info_dict, 365 / 2, zargs, **kwargs)
    d270 = get_depth_series(model, X_initial, info_dict, 365 * (3 / 4), zargs, **kwargs)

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


def compute_flux(model, X_initial, info_dict, units_dict, **kwargs):

    depth_bins = info_dict["bin_list"]
    widths = np.diff(depth_bins)
    vertical_normalisation = widths[-1]

    depth_units = units_dict["depth"]
    oxygen_units = units_dict["oxygen"]
    derivative_units = oxygen_units / ureg.meter

    # Compute carbon flux (for refference see paper TODO) in the middle of depth bins

    zargs = (depth_bins[1:] + depth_bins[:-1]) / 2
    avg = get_average_series(model, X_initial, info_dict, zargs, **kwargs)

    derivatives = (
        np.array([model.params[f"depth_coeff_{n}"] for n in range(len(depth_bins) - 1)])
        / vertical_normalisation
    )
    derivatives_se = (
        np.array([model.bse[f"depth_coeff_{n}"] for n in range(len(depth_bins) - 1)])
        / vertical_normalisation
    )

    result_dict = {
        "depth": zargs,
        "oxygen": avg["mean"],
        "oxygen_se": avg["mean_se"],
        "oxy_derivative": derivatives * avg["mean"],
        "oxy_derivative_se": np.sqrt(
            (derivatives_se * avg["mean"]) ** 2 + (derivatives * avg["mean_se"]) ** 2
        ),
    }
    result_df = pd.DataFrame(result_dict)
    # ============================
    # Set units from initial df to result_df
    # ============================
    result_df["depth"] = result_df["depth"].astype(f"pint[{depth_units}]")
    result_df["oxygen"] = result_df["oxygen"].astype(f"pint[{oxygen_units}]")
    result_df["oxygen_se"] = result_df["oxygen_se"].astype(f"pint[{oxygen_units}]")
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
        eddy_surface * np.exp(-eddy_attenuation * result_df["depth"]) + eddy_quiescent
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
        "===================================================================================\n",
    )
    papa_df_raw = pint_csv.pint_pandas_from_csv(STATIONS["papa"])
    papa_df, info_dict = _prepare_data_analysis(papa_df_raw)

    adjustments = {"adjust_horizontal": False}
    units_dict = {
        "oxygen": papa_df_raw["oxygen"].pint.units,
        "depth": papa_df_raw["depth"].pint.units,
    }

    papa_oxygen, X = make_fit(papa_df, info_dict, **adjustments)

    zargs = np.linspace(0, 2000, 1500)
    zargs_small = np.linspace(0, 2000, 100)
    targs = np.linspace(0, 365, 365)

    depth_100_days = get_depth_series(
        papa_oxygen, X, info_dict, 100, zargs, **adjustments
    )
    time_series = get_days_series(papa_oxygen, X, info_dict, 100, targs, **adjustments)
    get_seasonality(papa_oxygen, X, info_dict, zargs, **adjustments)

    get_average_series(papa_oxygen, X, info_dict, zargs_small, **adjustments)

    flux = compute_flux(papa_oxygen, X, info_dict, units_dict, **adjustments)
