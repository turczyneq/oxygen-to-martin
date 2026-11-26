import pint_csv
from pathlib import Path
import json
import pint
import pandas as pd

import matplotlib.pyplot as plt
import numpy as np

import statsmodels.api as sm

import scipy.integrate as integ

import tqdm

HERE = Path(__file__).resolve().parent.parent

INPUT_FILE_ARGO_PAPA = HERE / "data" / "argo_papa.csv"

INPUT_FILE_CONSTANTS = HERE / "physical_values.json"
STYLE_FILE = HERE / "styles" / "oxygen.mplstyle"

OUTPUT_FILE_LOC = HERE / "graphics"

STATIONS = {
    "papa": INPUT_FILE_ARGO_PAPA,
}
DEPTH_BIN_SIZE_SHALLOW = 30
DEPTH_BIN_SIZE_DEEP = 200
DEPTH_BIN_TYPE_SWITCH = 900
MAXIMAL_DEPTH = 2000
HORIZONTAL_NORM = 100e3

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
BIN_LIST_LOG = np.logspace(np.log10(10), np.log10(MAXIMAL_DEPTH), 20)


# =========================
# Physical quantities
# =========================

ureg = pint.get_application_registry()

with open(INPUT_FILE_CONSTANTS, "r") as file:
    PHYSICAL_QUANTITIES = json.load(file)


def from_constants(name):
    return PHYSICAL_QUANTITIES[name]["value"] * ureg(PHYSICAL_QUANTITIES[name]["units"])


MOLECULAR_WEIGHT = 12 * ureg("g/mol")
eddy_unit = ureg("m^2/s")
eddy_surface = from_constants("eddy_surface")
eddy_surface_sem = from_constants("eddy_surface_sem")
eddy_quiescent = from_constants("eddy_quiescent")
eddy_quiescent_sem = from_constants("eddy_quiescent_sem")
eddy_attenuation = from_constants("eddy_attenuation")
respiration_oxy_to_carbon = from_constants("respiration_oxy_to_carbon")


def average_eddy(z_list, eddy_surface=eddy_surface, eddy_quiescent=eddy_quiescent):

    def kappa(z):
        return (
            eddy_surface * np.exp(-eddy_attenuation * z * ureg("m")) + eddy_quiescent
        ) / eddy_unit

    return np.array(
        [
            integ.quad(kappa, z_min, z_max)[0] / (z_max - z_min)
            for z_min, z_max in zip(z_list[:-1], z_list[1:])
        ]
    )


# =========================
# Functions to analyse oxygen
# =========================


def _float_averaging(df):
    dummies = pd.get_dummies(df["wmo_id"], drop_first=True, dtype=float)
    return dummies.mean()


def _prepare_data(df, bin_list=BIN_LIST):
    """
    get dates, all float ids and max depth
    """
    df_fixed = df.copy()
    df_fixed["date"] = pd.to_datetime(df["date"], format="mixed")
    df_fixed["day_of_year"] = df_fixed["date"].dt.dayofyear.astype("pint[day]")
    df_fixed["wmo_id"] = df["float_id"].str.split("_").str[0]

    all_float_ids = df_fixed["wmo_id"].unique()

    mean_floats = _float_averaging(df_fixed)

    north_norm = HORIZONTAL_NORM
    east_norm = HORIZONTAL_NORM

    return df_fixed, {
        "bin_list": bin_list,
        "all_float_ids": all_float_ids,
        "mean_floats": mean_floats,
        "north_norm": north_norm,
        "east_norm": east_norm,
        "depth_bins_horizontal": BIN_LIST_HORIZONTAL,
    }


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
    adjust_float_id=True,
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
        if df["day_of_year"].iloc[0] == "avg":
            cos_series = 0
            sin_series = 0
        else:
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
    model = sm.OLS(y, X).fit()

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

    # print(
    #     "WARNING! This function operates on oxy, not log(oxy)\n",
    #     "keep this in mind when doing anything further",
    # )

    targs = np.linspace(0, 365, 500)

    # to_prediction_matrix = _prepare_fitting_array(zargs, targs)
    to_prediction_matrix = pd.DataFrame()
    to_prediction_matrix["depth"] = zargs
    to_prediction_matrix["day_of_year"] = "avg"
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

    mean_df = pd.DataFrame()
    mean_df["depth"] = prediction["depth"]
    mean_df["oxygen"] = np.exp(prediction["mean"])
    mean_df["oxygen_se"] = prediction["mean_se"] * mean_df["oxygen"]

    # cov = model.cov_params()

    # temp_to_var = to_predict.mul(prediction["oxygen"], axis=0)
    # temp_to_var["depth"] = to_prediction_matrix["depth"]
    # term_to_square = temp_to_var.groupby(["depth"]).mean()

    # mean_df = pd.DataFrame()
    # mean_df["oxygen"] = prediction[["depth", "oxygen"]].groupby(["depth"]).mean()

    # mean_df["oxygen_se"] = np.sqrt((term_to_square @ cov * term_to_square).sum(axis=1))
    # mean_df = mean_df.reset_index()
    # mean_df["depth"] = zargs

    return mean_df


def get_days_series(model, X_initial, info_dict, z, targs, **kwargs):

    to_prediction_matrix = _prepare_fitting_array(z, targs)
    to_prediction_matrix["wmo_id"] = "avg"
    to_prediction_matrix["northings_wrt_station"] = 0
    to_prediction_matrix["eastings_wrt_station"] = 0

    to_predict = create_value_matrix(to_prediction_matrix, info_dict, **kwargs)

    return model.get_prediction(to_predict[X_initial.columns]).summary_frame()


def _transform_to_sin_with_phase(df):

    x = df["cos_amplitude"]
    y = df["sin_amplitude"]
    sx = df["cos_amplitude_sem"]
    sy = df["sin_amplitude_sem"]

    df["total_amplitude"] = np.sqrt(x**2 + y**2)
    df["total_amplitude_sem"] = np.sqrt(((x * sx) ** 2 + (y * sy) ** 2) / (x**2 + y**2))

    # ==========================================
    # here phase is A sin(tau - delta)
    # ==========================================

    df["phase"] = np.arctan2(-x, y)
    df["phase_sem"] = np.sqrt(sy**2 * x**2 + sx**2 * y**2) / (x**2 + y**2)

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


def bootstrap_seasonality(raw_df, zargs, how_many=300, **kwargs):
    try:
        if kwargs["adjust_seasonality"] == False:
            raise ValueError("you cannot study seasonality without adjusting for it")
    except:
        pass

    # ===========================================
    # Make fit to list on log r
    # ===========================================

    df_initial, info_dict = _prepare_data(raw_df, bin_list=BIN_LIST_LOG)

    model, X_initial = make_fit(df_initial, info_dict, print_summary=False, **kwargs)

    initial_sin_cos = _get_sin_cos(
        model, X_initial, info_dict, zargs, give_sem=False, **kwargs
    )[["depth", "cos_amplitude", "sin_amplitude"]]

    # ===========================================
    # Do bootstrap statistics on floats
    # ===========================================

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


def compute_flux(
    model,
    X_initial,
    info_dict,
    units_dict,
    eddy_surface=eddy_surface,
    eddy_quiescent=eddy_quiescent,
    eddy_attenuation=eddy_attenuation,
    **kwargs,
):

    depth_bins = info_dict["bin_list"]
    widths = np.diff(depth_bins)
    vertical_normalisation = widths[-1]
    delta_z = widths[0]
    bin_left = depth_bins[:-1]
    bin_right = depth_bins[1:]

    depth_units = units_dict["depth"]
    oxygen_units = units_dict["oxygen"]
    derivative_units = oxygen_units / ureg.meter

    # Compute carbon flux (for refference see paper TODO) in the begginign of depth bins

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

    kappa_abs = average_eddy(
        depth_bins,
        eddy_surface=eddy_surface,
        eddy_quiescent=eddy_quiescent,
    )
    kappa = kappa_abs * eddy_unit

    surface_deriv = result_df.iloc[0]["oxy_derivative"]
    surface_deriv_se = result_df.iloc[0]["oxy_derivative_se"]
    surface_eddy = kappa[0]

    result_df["carbon_flux"] = -kappa * result_df["oxy_derivative"]
    result_df["eddy_diffusivity"] = kappa_abs
    result_df["eddy_diffusivity"] = result_df["eddy_diffusivity"].astype(
        f"pint[{eddy_unit}]"
    )

    result_df["carbon_flux"] = (1 / respiration_oxy_to_carbon) * (
        result_df["carbon_flux"] - result_df.iloc[0]["carbon_flux"]
    )
    result_df["carbon_flux_se"] = (1 / respiration_oxy_to_carbon) * np.sqrt(
        (kappa * result_df["oxy_derivative_se"]) ** 2
        + (surface_eddy * surface_deriv_se) ** 2
        + eddy_quiescent_sem**2 * (surface_deriv - result_df["oxy_derivative"]) ** 2
        + eddy_surface_sem**2
        * (
            (1 / (eddy_attenuation * delta_z * ureg("m")))
            * (1 - np.exp(-delta_z * ureg("m") * eddy_attenuation))
            * (
                surface_deriv
                - result_df["oxy_derivative"]
                * np.exp(-bin_left * ureg("m") * eddy_attenuation)
            )
        )
        ** 2
    )

    # ============================
    # Compute transfer efficiency
    # ============================

    result_df_temp = result_df.copy()
    result_df_temp["bin_left"] = bin_left
    temp = result_df_temp[result_df_temp["depth"] > 90 * ureg("m")]
    euph_flux = temp.iloc[0]["carbon_flux"]
    euph_deriv = temp.iloc[0]["oxy_derivative"]
    euph_deriv_se = temp.iloc[0]["oxy_derivative_se"]
    euph_eddy = temp.iloc[0]["eddy_diffusivity"]
    euph_ne_dz = temp.iloc[0]["bin_left"]
    result_df["transfer_efficiency"] = result_df["carbon_flux"] / euph_flux
    result_df_temp["term1"] = (
        surface_deriv_se
        * surface_eddy
        * (result_df["carbon_flux"] - euph_flux)
        / euph_flux**2
    )
    result_df_temp["term2"] = (
        euph_deriv_se * result_df["carbon_flux"] * euph_eddy / euph_flux**2
    )
    result_df_temp["term3"] = result_df["oxy_derivative_se"] * kappa / euph_flux
    result_df_temp["term4"] = eddy_quiescent_sem * (
        (
            euph_deriv * result_df["carbon_flux"]
            - result_df["oxy_derivative"] * euph_flux
            + surface_deriv * (euph_flux - result_df["carbon_flux"])
        )
        / euph_flux**2
    )
    result_df_temp["term5"] = (
        (eddy_surface_sem / (delta_z * ureg("m") * eddy_attenuation * euph_flux**2))
        * (1 - np.exp(-delta_z * ureg("m") * eddy_attenuation))
        * (
            surface_deriv * (result_df["carbon_flux"] - euph_flux)
            + result_df["oxy_derivative"]
            * euph_flux
            * np.exp(-bin_left * ureg("m") * eddy_attenuation)
            - euph_deriv
            * result_df["carbon_flux"]
            * np.exp(-euph_ne_dz * ureg("m") * eddy_attenuation)
        )
    )

    result_df["transfer_efficiency_sem"] = np.sqrt(
        result_df_temp["term1"] ** 2
        + result_df_temp["term2"] ** 2
        + result_df_temp["term3"] ** 2
        + result_df_temp["term4"] ** 2
        + result_df_temp["term5"] ** 2
    )

    result_df["transfer_efficiency_sem_pure_oxy"] = np.sqrt(
        result_df_temp["term1"] ** 2
        + result_df_temp["term2"] ** 2
        + result_df_temp["term3"] ** 2
    )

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


def bootstrap_flux(
    raw_df,
    info_dict,
    units_dict,
    eddy_surface=eddy_surface,
    eddy_quiescent=eddy_quiescent,
    eddy_attenuation=eddy_attenuation,
    how_many=300,
    **kwargs,
):

    # ===========================================
    # Make fit to list on log r
    # ===========================================

    df_initial, info_dict = _prepare_data(raw_df)

    # ===========================================
    # Do bootstrap statistics on floats
    # ===========================================

    all_float_ids = info_dict["all_float_ids"]
    n_floats = len(all_float_ids)
    results = []
    float_dict = dict(tuple(df_initial.groupby("wmo_id")))

    print("making bootstrap statistics, this might take a while")
    for n in tqdm.tqdm(range(how_many)):
        sampled_ids = np.random.choice(all_float_ids, size=n_floats, replace=True)

        sampled_df = pd.concat(
            [float_dict[fid] for fid in sampled_ids], ignore_index=True
        )
        sampled_model, sampled_X = make_fit(
            sampled_df, info_dict, print_summary=False, **kwargs
        )

        sampled_flux = compute_flux(
            sampled_model,
            sampled_X,
            info_dict,
            units_dict,
            eddy_surface=eddy_surface,
            eddy_quiescent=eddy_quiescent,
            eddy_attenuation=eddy_attenuation,
            **kwargs,
        )

        # print(sampled_flux)
        results.append(sampled_flux)

    seasonality_df_bootstrap = pd.concat(results, axis=0, ignore_index=True)

    sem_df = (
        seasonality_df_bootstrap.groupby("depth", sort=False)[
            ["carbon_flux", "transfer_efficiency"]
        ]
        .std()
        .add_suffix("_se")
        .reset_index()
    )
    mean_df = (
        seasonality_df_bootstrap.groupby("depth", sort=False)[
            ["carbon_flux", "transfer_efficiency"]
        ]
        .mean()
        .reset_index()
    )

    seasonality_df = pd.merge(mean_df, sem_df, on="depth")
    seasonality_df["depth"] = sampled_flux["depth"]

    return seasonality_df


def bootstrap_different_eddy(
    raw_df,
    info_dict,
    units_dict,
    eddy_surface_list,
    eddy_quiescent_list,
    eddy_attenuation=eddy_attenuation,
    eddy_surface=eddy_surface,
    eddy_quiescent=eddy_quiescent,
    how_many=300,
    **kwargs,
):

    # ===========================================
    # Make fit to list on log r
    # ===========================================

    df_initial, info_dict = _prepare_data(raw_df)

    # ===========================================
    # Do bootstrap statistics on floats
    # ===========================================

    all_float_ids = info_dict["all_float_ids"]
    n_floats = len(all_float_ids)
    results_surf = {eddy_surf: [] for eddy_surf in eddy_surface_list}
    results_quie = {eddy_quie: [] for eddy_quie in eddy_quiescent_list}
    float_dict = dict(tuple(df_initial.groupby("wmo_id")))

    print("making bootstrap statistics, this might take a while")
    for n in tqdm.tqdm(range(how_many)):
        sampled_ids = np.random.choice(all_float_ids, size=n_floats, replace=True)

        sampled_df = pd.concat(
            [float_dict[fid] for fid in sampled_ids], ignore_index=True
        )
        sampled_model, sampled_X = make_fit(
            sampled_df, info_dict, print_summary=False, **kwargs
        )

        results_quie = {
            eddy_quie: results_quie[eddy_quie]
            + [
                compute_flux(
                    sampled_model,
                    sampled_X,
                    info_dict,
                    units_dict,
                    eddy_surface=eddy_surface,
                    eddy_quiescent=eddy_quie * eddy_unit,
                    eddy_attenuation=eddy_attenuation,
                    **kwargs,
                )
            ]
            for eddy_quie in eddy_quiescent_list
        }

        results_surf = {
            eddy_surf: results_surf[eddy_surf]
            + [
                compute_flux(
                    sampled_model,
                    sampled_X,
                    info_dict,
                    units_dict,
                    eddy_surface=eddy_surf * eddy_unit,
                    eddy_quiescent=eddy_quiescent,
                    eddy_attenuation=eddy_attenuation,
                    **kwargs,
                )
            ]
            for eddy_surf in eddy_surface_list
        }

    to_exp_quie = []
    to_exp_surf = []

    for eddy_quie in eddy_quiescent_list:
        seasonality_df_bootstrap = pd.concat(
            results_quie[eddy_quie], axis=0, ignore_index=True
        )

        sem_df = (
            seasonality_df_bootstrap.groupby("depth", sort=False)[
                ["carbon_flux", "transfer_efficiency"]
            ]
            .std()
            .add_suffix("_se")
            .reset_index()
        )
        mean_df = (
            seasonality_df_bootstrap.groupby("depth", sort=False)[
                ["carbon_flux", "transfer_efficiency"]
            ]
            .mean()
            .reset_index()
        )

        seasonality_df = pd.merge(mean_df, sem_df, on="depth")
        seasonality_df["depth"] = results_quie[eddy_quie][0]["depth"]
        seasonality_df["eddy_quiescent"] = eddy_quie
        to_exp_quie.append(seasonality_df.copy())

    for eddy_surf in eddy_surface_list:
        seasonality_df_bootstrap = pd.concat(
            results_surf[eddy_surf], axis=0, ignore_index=True
        )

        sem_df = (
            seasonality_df_bootstrap.groupby("depth", sort=False)[
                ["carbon_flux", "transfer_efficiency"]
            ]
            .std()
            .add_suffix("_se")
            .reset_index()
        )
        mean_df = (
            seasonality_df_bootstrap.groupby("depth", sort=False)[
                ["carbon_flux", "transfer_efficiency"]
            ]
            .mean()
            .reset_index()
        )

        seasonality_df = pd.merge(mean_df, sem_df, on="depth")
        seasonality_df["depth"] = results_surf[eddy_surf][0]["depth"]
        seasonality_df["eddy_surface"] = eddy_surf
        to_exp_surf.append(seasonality_df.copy())

    to_exp_surf = pd.concat(to_exp_surf, axis=0, ignore_index=True)
    to_exp_quie = pd.concat(to_exp_quie, axis=0, ignore_index=True)

    return to_exp_surf, to_exp_quie


if __name__ == "__main__":
    print(
        " ===================================================================================\n",
        "This is a test run, some things in papa station will be computed to see if the functions work\n",
        "===================================================================================\n",
    )
    papa_df_raw = pint_csv.pint_pandas_from_csv(STATIONS["papa"])
    papa_df, info_dict = _prepare_data(papa_df_raw)

    adjustments = {}
    adjustments = {"adjust_horizontal": False}
    units_dict = {
        "oxygen": papa_df_raw["oxygen"].pint.units,
        "depth": papa_df_raw["depth"].pint.units,
    }

    papa_oxygen, X = make_fit(papa_df, info_dict, **adjustments)

    zargs = np.linspace(0, 2000, 1500)
    zargs_small = np.linspace(0, 500, 10)
    targs = np.linspace(0, 365, 365)

    depth_100_days = get_depth_series(
        papa_oxygen, X, info_dict, 100, zargs, **adjustments
    )
    time_series = get_days_series(papa_oxygen, X, info_dict, 100, targs, **adjustments)
    get_seasonality(papa_oxygen, X, info_dict, zargs_small, **adjustments)

    avg_oxy = get_average_series(papa_oxygen, X, info_dict, zargs_small, **adjustments)

    eddy_quiescent_list = [eddy_quiescent / eddy_unit, eddy_quiescent / 2 / eddy_unit]
    eddy_surface_list = [eddy_surface / eddy_unit, eddy_surface / 2 / eddy_unit]
    test = bootstrap_different_eddy(
        papa_df_raw,
        info_dict,
        units_dict,
        eddy_surface_list,
        eddy_quiescent_list,
        eddy_surface=eddy_surface,
        eddy_quiescent=eddy_quiescent,
        eddy_attenuation=eddy_attenuation,
        how_many=2,
    )

    # flux = compute_flux(papa_oxygen, X, info_dict, units_dict, **adjustments)

    # plt.figure()
    # plt.matshow(X.corr())
    # plt.show()
