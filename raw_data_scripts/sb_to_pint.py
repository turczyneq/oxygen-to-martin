import numpy as np
import pandas as pd

import sb_support

import pint
import pint_pandas

import pathlib

ureg = pint.get_application_registry()
# units used in sb files not part of normal pint ecosystem
unit_replacement_dict = {
    "psu": "g/kg",  # practical salinity unit
    "degreesc": "degC",
    "unitless": "dimensionless",
}

def pint_from_sb_path(
    file_path: pathlib.Path,
    warn_on_unknown=True,
    raise_on_unknown=False,
) -> pd.DataFrame:
    """
    Imports a valid .sb file and returns Pint annotated DataFrame

    Parameters
    ---------
    df: DataFrame
        data to compute derivative

    Returns
    --------
    tuple
        float - average depth, float - aproximate derivative, float - derivative error
    """

    absolute_path = pathlib.Path(file_path).resolve()
    data_wrapped = sb_support.readSB(
        filename=str(absolute_path),
        mask_above_detection_limit=np.nan,
        mask_below_detection_limit=np.nan,
        no_warn=True,
    )
    records = data_wrapped.data

    df = pd.DataFrame(records)

    for variable_name, variable_unit in data_wrapped.variables.values():
        if variable_unit in [
            "yymmdd",
            "yyyymmdd",
            "hh:mm:ss",
        ]:  # time units are special
            continue

        variable_unit_clean = variable_unit
        if variable_unit_clean in unit_replacement_dict:
            variable_unit_clean = unit_replacement_dict[variable_unit_clean]

        if variable_unit_clean in ureg:
            df[variable_name] = df[variable_name].astype(f"pint[{variable_unit_clean}]")
        else:
            print(
                f'WARNING: Unit "{variable_unit_clean}" for variable "{variable_name}" not found in unit registry.'
            )
            if raise_on_unknown:
                ValueError(
                    f'ERROR: Unit "{variable_unit_clean}" for variable "{variable_name}" not found in unit registry.'
                )

    return df
