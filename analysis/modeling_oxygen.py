import pint_csv
from pathlib import Path
import json
import pint
import pandas as pd

import numpy as np

import statsmodels.api as sm

import tqdm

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
DEPTH_BIN_SIZE_SHALLOW = 30
DEPTH_BIN_SIZE_DEEP = 200
DEPTH_BIN_TYPE_SWITCH = 900
MAXIMAL_DEPTH = 2000

BIN_LIST = [
    n * DEPTH_BIN_SIZE_SHALLOW
    for n in range(DEPTH_BIN_TYPE_SWITCH // DEPTH_BIN_SIZE_SHALLOW)
]
BIN_LIST = np.array(
    BIN_LIST
    + [
        BIN_LIST[-1] + n * DEPTH_BIN_SIZE_DEEP
        for n in range(
            1, (MAXIMAL_DEPTH - DEPTH_BIN_TYPE_SWITCH) // DEPTH_BIN_SIZE_DEEP + 1
        )
    ]
)
BIN_LIST_HORIZONTAL = np.array(
    [n * DEPTH_BIN_SIZE_DEEP for n in range(MAXIMAL_DEPTH // DEPTH_BIN_SIZE_DEEP)]
)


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


def _float_averaging(df):
    dummies = pd.get_dummies(df["wmo_id"], drop_first=True, dtype=float)
    return dummies.mean()


def _prepare_data(df, create_bins=False):
    """
    get dates, all float ids and max depth
    """
    df_fixed = df.copy()
    df_fixed["date"] = pd.to_datetime(df["date"], format="mixed")
    df_fixed["day_of_year"] = df_fixed["date"].dt.dayofyear.astype("pint[day]")
    df_fixed["wmo_id"] = df["float_id"].str.split("_").str[0]

    all_float_ids = df_fixed["wmo_id"].unique()

    mean_floats = _float_averaging(df_fixed)

    north_norm = (
        df_fixed["northings_wrt_station"].pint.m.max()
        - df_fixed["northings_wrt_station"].pint.m.min()
        + 1e-5
    )
    east_norm = (
        df_fixed["eastings_wrt_station"].pint.m.max()
        - df_fixed["eastings_wrt_station"].pint.m.min()
        + 1e-5
    )

    if create_bins:
        bin_list = _create_bin_list(df_fixed)
    else:
        bin_list = BIN_LIST

    return df_fixed, {
        "bin_list": bin_list,
        "all_float_ids": all_float_ids,
        "mean_floats": mean_floats,
        "north_norm": north_norm,
        "east_norm": east_norm,
        "depth_bins_horizontal": BIN_LIST_HORIZONTAL,
    }


def _create_bin_list(
    df,
    depth_type_switch=DEPTH_BIN_TYPE_SWITCH,
    depth_bin_size_shallow=DEPTH_BIN_SIZE_SHALLOW,
    depth_bin_size_deep=DEPTH_BIN_SIZE_DEEP,
):
    """
    create a depth bins
    """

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

    return bin_list


def _clip_depth_to_bins(depth, depth_bins, normalisation, df):
    bin_left = depth_bins[:-1]
    bin_right = depth_bins[1:]
    basis = (
        np.clip(
            (depth[:, np.newaxis] - bin_left[np.newaxis, :])
            / (bin_right[np.newaxis, :] - bin_left[np.newaxis, :]),
            0,
            1,
        )
        * (bin_right[np.newaxis, :] - bin_left[np.newaxis, :])
        / normalisation
    )
    df_depth = pd.DataFrame(
        basis,
        columns=[f"depth_{round(l)}_{round(u)}" for (l, u) in zip(bin_left, bin_right)],
        index=df.index,
    )
    return df_depth


def create_value_matrix(
    df,
    info_dict,
    adjust_seasonality=True,
    adjust_float_id=False,
    adjust_horizontal=True,
):

    depth_bins = info_dict["bin_list"]
    widths = np.diff(depth_bins)
    vertical_normalisation = widths[-1]

    all_float_ids = info_dict["all_float_ids"]
    mean_floats = info_dict["mean_floats"]

    north_norm = info_dict["north_norm"]
    east_norm = info_dict["east_norm"]
    depth_bins_horizontal = info_dict["depth_bins_horizontal"]

    try:
        depth = df["depth"].pint.m
        day_of_year = df["day_of_year"].pint.m
        northings_wrt_station = df["northings_wrt_station"].pint.m
        eastings_wrt_station = df["eastings_wrt_station"].pint.m
    except:
        depth = df["depth"]
        day_of_year = df["day_of_year"]
        northings_wrt_station = df["northings_wrt_station"]
        eastings_wrt_station = df["eastings_wrt_station"]

    # ===========================
    # fit a curve for depth
    # ===========================

    depth = depth.to_numpy()

    df_depth = _clip_depth_to_bins(depth, depth_bins, vertical_normalisation, df)
    df_depth["intercept"] = 1.0

    X_matrix = df_depth.copy()

    # ===========================
    # adjust for seazonality
    # ===========================

    if adjust_seasonality:

        cos_series = np.cos((2 * np.pi / 365) * day_of_year)
        sin_series = np.sin((2 * np.pi / 365) * day_of_year)

        df_cos = df_depth.mul(cos_series, axis=0).add_prefix("cos_")
        df_sin = df_depth.mul(sin_series, axis=0).add_prefix("sin_")

        X_matrix = pd.concat(
            [X_matrix, df_cos, df_sin],
            axis=1,
        )

    # ===========================
    # adjust for float id
    # ===========================

    if adjust_float_id:
        if df["wmo_id"].iloc[0] == "avg":
            for float_id, mean in mean_floats.items():
                X_matrix[float_id] = mean
        else:
            float_df = pd.get_dummies(df["wmo_id"], drop_first=True, dtype=float)
            X_matrix = pd.concat(
                [X_matrix, float_df],
                axis=1,
            )

    # ===========================
    # adjust for northing/southing
    # ===========================

    if adjust_horizontal:

        df_depth_horizontal = _clip_depth_to_bins(
            depth, depth_bins_horizontal, vertical_normalisation, df
        )
        df_depth_horizontal["intercept"] = 1.0

        northings = (northings_wrt_station) / north_norm
        eastings = (eastings_wrt_station) / east_norm

        df_north = df_depth_horizontal.mul(northings, axis=0).add_prefix("north_")
        df_east = df_depth_horizontal.mul(eastings, axis=0).add_prefix("east_")

        X_matrix = pd.concat(
            [X_matrix, df_north, df_east],
            axis=1,
        )

    return X_matrix


def make_fit(station_df, info_dict, print_summary=True, **kwargs):

    X = create_value_matrix(station_df, info_dict, **kwargs)

    oxy = station_df["oxygen"].pint.m
    mask = oxy <= 0

    if mask.any():
        raise ValueError("oxy concentration below zero, fit failed")

    y = pd.DataFrame({"oxygen": np.log(oxy)})
    model = sm.OLS(y, X).fit(cov_type="HC3")

    if print_summary:
        print(model.summary())

    return model, X


def _prepare_fitting_array(z, t):
    return pd.merge(
        pd.Series(z, name="depth"), pd.Series(t, name="day_of_year"), how="cross"
    )


def get_depth_series(model, X_initial, info_dict, t, zargs, **kwargs):

    to_prediction_matrix = _prepare_fitting_array(zargs, t)
    to_prediction_matrix["wmo_id"] = "avg"
    to_prediction_matrix["northings_wrt_station"] = 0
    to_prediction_matrix["eastings_wrt_station"] = 0

    to_predict = create_value_matrix(to_prediction_matrix, info_dict, **kwargs)

    return model.get_prediction(to_predict[X_initial.columns]).summary_frame()


def get_depth_series_exponentiated(model, X_initial, info_dict, t, zargs, **kwargs):

    print(
        "WARNING! This function operates on oxy, not log(oxy)\n",
        "keep this in mind when doing anything further",
    )

    to_prediction_matrix = _prepare_fitting_array(zargs, t)
    to_prediction_matrix["wmo_id"] = "avg"
    to_prediction_matrix["northings_wrt_station"] = 0
    to_prediction_matrix["eastings_wrt_station"] = 0

    to_predict = create_value_matrix(to_prediction_matrix, info_dict, **kwargs)

    log_prediction = model.get_prediction(to_predict[X_initial.columns]).summary_frame()

    prediction = pd.DataFrame()

    prediction["depth"] = to_prediction_matrix["depth"]
    prediction["oxygen"] = np.exp(log_prediction["mean"])

    cov = model.cov_params()
    prediction["oxygen_se"] = (
        np.sqrt((to_predict @ cov * to_predict).sum(axis=1)) * prediction["oxygen"]
    )

    return prediction


def get_average_series(model, X_initial, info_dict, zargs, **kwargs):

    print(
        "WARNING! This function operates on oxy, not log(oxy)\n",
        "keep this in mind when doing anything further",
    )

    targs = np.linspace(0, 365, 500)

    to_prediction_matrix = _prepare_fitting_array(zargs, targs)
    to_prediction_matrix["wmo_id"] = "avg"
    to_prediction_matrix["northings_wrt_station"] = 0
    to_prediction_matrix["eastings_wrt_station"] = 0

    to_predict = create_value_matrix(to_prediction_matrix, info_dict, **kwargs)

    prediction = model.get_prediction(to_predict[X_initial.columns]).summary_frame()
    prediction["depth"] = to_prediction_matrix["depth"]

    # =====================================
    # WARNING! from now on we operate on oxy, not log(oxy)
    # =====================================

    prediction["oxygen"] = np.exp(prediction["mean"])

    # compute sem (hopefully TODO discuss this)

    cov = model.cov_params()
    prediction["oxygen_var"] = (to_predict @ cov * to_predict).sum(axis=1) * prediction[
        "oxygen"
    ] ** 2

    temp_to_var = to_predict.mul(prediction["oxygen"], axis=0)
    temp_to_var["depth"] = to_prediction_matrix["depth"]
    term_to_square = temp_to_var.groupby(["depth"]).mean()

    mean_df = pd.DataFrame()
    mean_df["oxygen"] = prediction[["depth", "oxygen"]].groupby(["depth"]).mean()

    mean_df["oxygen_se"] = np.sqrt((term_to_square @ cov * term_to_square).sum(axis=1))
    mean_df = mean_df.reset_index()
    mean_df["depth"] = zargs

    return mean_df


def get_days_series(model, X_initial, info_dict, z, targs, **kwargs):

    to_prediction_matrix = _prepare_fitting_array(z, targs)
    to_prediction_matrix["wmo_id"] = "avg"
    to_prediction_matrix["northings_wrt_station"] = 0
    to_prediction_matrix["eastings_wrt_station"] = 0

    to_predict = create_value_matrix(to_prediction_matrix, info_dict, **kwargs)

    return model.get_prediction(to_predict[X_initial.columns]).summary_frame()


def _transform_to_sin_with_phase(df):
    df["total_amplitude"] = np.sqrt(df["cos_amplitude"] ** 2 + df["sin_amplitude"] ** 2)
    df["total_amplitude_sem"] = (
        np.sqrt(
            (df["cos_amplitude"] * df["cos_amplitude_sem"]) ** 2
            + (df["sin_amplitude"] * df["sin_amplitude_sem"]) ** 2
        )
        / df["total_amplitude"]
    )
    # ==========================================
    # here phase is A sin(tau - delta)
    # ==========================================

    df["phase"] = np.atan2(df["cos_amplitude"], -df["sin_amplitude"])
    df["phase_sem"] = np.minimum(
        np.sqrt(
            (1 / df["total_amplitude"] ** 2)
            * (
                (df["sin_amplitude"] * df["cos_amplitude_sem"] / df["sin_amplitude"])
                ** 2
                + (df["sin_amplitude_sem"] * df["cos_amplitude"] / df["sin_amplitude"])
                ** 2
            )
        ),
        np.sqrt(
            (1 / df["total_amplitude"] ** 2)
            * (
                (df["sin_amplitude"] * df["cos_amplitude_sem"] / df["cos_amplitude"])
                ** 2
                + (df["sin_amplitude_sem"] * df["cos_amplitude"] / df["cos_amplitude"])
                ** 2
            )
        ),
    )

    return df


def _get_sin_cos(model, X_initial, info_dict, zargs, give_sem=True, **kwargs):

    beta = model.params
    cov_matrix = model.cov_params()

    df = pd.DataFrame()
    df["depth"] = zargs
    norm = np.diff(info_dict["bin_list"])[-1]
    df_depth = _clip_depth_to_bins(zargs, info_dict["bin_list"], norm, df)
    df_depth["intercept"] = 1.0

    df_cos = df_depth.add_prefix("cos_")
    df_sin = df_depth.add_prefix("sin_")

    df["cos_amplitude"] = df_cos @ beta[df_cos.columns]
    df["sin_amplitude"] = df_sin @ beta[df_sin.columns]

    if give_sem:
        cov_cos = cov_matrix.loc[df_cos.columns, df_cos.columns]
        cov_sin = cov_matrix.loc[df_sin.columns, df_sin.columns]
        cos_var = np.diag(df_cos @ cov_cos @ df_cos.T)
        sin_var = np.diag(df_sin @ cov_sin @ df_sin.T)

        df["cos_amplitude_sem"] = np.sqrt(cos_var)
        df["sin_amplitude_sem"] = np.sqrt(sin_var)

    return df


def get_seasonality(model, X_initial, info_dict, zargs, **kwargs):

    try:
        if kwargs["adjust_seasonality"] == False:
            raise ValueError("you cannot study seasonality without adjusting for it")
    except:
        pass

    df = _get_sin_cos(model, X_initial, info_dict, zargs, **kwargs)

    df = _transform_to_sin_with_phase(df)

    return df


def bootstrap_seasonality(
    model, X_initial, df_initial, info_dict, zargs, how_many=300, **kwargs
):
    try:
        if kwargs["adjust_seasonality"] == False:
            raise ValueError("you cannot study seasonality without adjusting for it")
    except:
        pass

    initial_sin_cos = _get_sin_cos(
        model, X_initial, info_dict, zargs, give_sem=False, **kwargs
    )[["depth", "cos_amplitude", "sin_amplitude"]]

    all_float_ids = info_dict["all_float_ids"]
    n_floats = len(all_float_ids)
    seasonality_list = []
    float_dict = dict(tuple(df_initial.groupby("wmo_id")))

    print("making bootstrap statistics, this might take a while")
    for _ in tqdm.tqdm(range(how_many)):
        sampled_ids = np.random.choice(all_float_ids, size=n_floats, replace=True)

        sampled_df = pd.concat(
            [float_dict[fid] for fid in sampled_ids], ignore_index=True
        )
        sampled_model, sampled_X = make_fit(
            sampled_df, info_dict, print_summary=False, **kwargs
        )

        sampled_sin_cos = _get_sin_cos(
            sampled_model, sampled_X, info_dict, zargs, give_sem=False, **kwargs
        )[["depth", "cos_amplitude", "sin_amplitude"]]
        seasonality_list.append(sampled_sin_cos)

    seasonality_df_bootstrap = pd.concat(seasonality_list, axis=0, ignore_index=True)

    sem_df = (
        seasonality_df_bootstrap.groupby("depth", sort=False)[
            ["cos_amplitude", "sin_amplitude"]
        ]
        .std()
        .add_suffix("_sem")
        .reset_index()
    )

    seasonality_df = pd.merge(initial_sin_cos, sem_df, on="depth")
    seasonality_df = _transform_to_sin_with_phase(seasonality_df)

    return seasonality_df


def compute_flux(model, X_initial, info_dict, units_dict, **kwargs):

    depth_bins = info_dict["bin_list"]
    widths = np.diff(depth_bins)
    vertical_normalisation = widths[-1]
    bin_left = depth_bins[:-1]
    bin_right = depth_bins[1:]

    depth_units = units_dict["depth"]
    oxygen_units = units_dict["oxygen"]
    derivative_units = oxygen_units / ureg.meter

    # Compute carbon flux (for refference see paper TODO) in the middle of depth bins

    zargs = (bin_left + bin_right) / 2
    avg = get_average_series(model, X_initial, info_dict, zargs, **kwargs)

    derivatives = (
        np.array(
            [
                model.params[f"depth_{round(l)}_{round(u)}"]
                for (l, u) in zip(bin_left, bin_right)
            ]
        )
        / vertical_normalisation
    )
    derivatives_se = (
        np.array(
            [
                model.bse[f"depth_{round(l)}_{round(u)}"]
                for (l, u) in zip(bin_left, bin_right)
            ]
        )
        / vertical_normalisation
    )

    result_dict = {
        "depth": zargs,
        "oxygen": avg["oxygen"],
        "oxygen_se": avg["oxygen_se"],
        "oxy_derivative": derivatives * avg["oxygen"],
        "oxy_derivative_se": np.sqrt(
            (derivatives_se * avg["oxygen"]) ** 2
            + (derivatives * avg["oxygen_se"]) ** 2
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
    result_df["carbon_flux_se"] = kappa * result_df["oxy_derivative_se"]

    return result_df


def assign_units(df, units_dict):
    df = df.copy()
    for key, unit in units_dict.items():
        try:
            df[key] = df[key].astype(f"pint[{unit}]")
            df[key + "_se"] = df[key + "_se"].astype(f"pint[{unit}]")
        except Exception:
            pass
    return df


if __name__ == "__main__":
    print(
        " ===================================================================================\n",
        "This is a test run, some things in papa station will be computed to see if the functions work\n",
        "===================================================================================\n",
    )
    papa_df_raw = pint_csv.pint_pandas_from_csv(STATIONS["papa"])
    papa_df, info_dict = _prepare_data(papa_df_raw)

    adjustments = {"adjust_horizontal": False}
    units_dict = {
        "oxygen": papa_df_raw["oxygen"].pint.units,
        "depth": papa_df_raw["depth"].pint.units,
    }

    papa_oxygen, X = make_fit(papa_df, info_dict, **adjustments)

    zargs = np.linspace(0, 2000, 1500)
    zargs_small = np.linspace(0, 2000, 10)
    targs = np.linspace(0, 365, 365)

    depth_100_days = get_depth_series(
        papa_oxygen, X, info_dict, 100, zargs, **adjustments
    )
    time_series = get_days_series(papa_oxygen, X, info_dict, 100, targs, **adjustments)
    get_seasonality(papa_oxygen, X, info_dict, zargs_small, **adjustments)

    get_average_series(papa_oxygen, X, info_dict, zargs_small, **adjustments)

    flux = compute_flux(papa_oxygen, X, info_dict, units_dict, **adjustments)
