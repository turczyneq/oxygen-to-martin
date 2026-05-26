import pint
import pandas as pd
import pint_pandas
import re


def to_pint_quantities(df):
    new_cols = []

    pattern = re.compile(r"^(.*?)\s*\[(.*?)\]\s*$")

    for c in df.columns:
        m = pattern.match(c)
        if m:
            name = m.group(1).strip()
            unit = m.group(2).strip()
        else:
            name = str(c).strip()
            unit = ""

        new_cols.append((name, unit))

    df_return = df.copy()
    df_return.columns = pd.MultiIndex.from_tuples(new_cols)
    return df_return.pint.quantify()


def pint_pandas_from_csv(file_path):
    return to_pint_quantities(pd.read_csv(file_path))


def pint_pandas_to_csv(df_pint, file_path, index=False):
    ureg = pint.get_application_registry()
    ureg.default_format = "~C"
    df_deq = df_pint.pint.dequantify()
    df_deq.columns = [
        f"{n} [{u.replace('**','^')}]" if u != "" else f"{n}" for n, u in df_deq.columns
    ]
    # print(df_deq.columns)
    df_deq.to_csv(file_path, index=index)


if __name__ == "__main__":
    df = pd.DataFrame(
        {
            "no_unit_column": pd.Series([i for i in range(4)], dtype="Float64"),
            "  torque blah boo      [lbf ft / (m^3 s)]": pd.Series(
                [1.0, 2.0, 2.0, 3.0], dtype="Float64"
            ),
        }
    )

    df_pint = to_pint_quantities(df)

    pint_pandas_to_csv(df_pint,'./test.csv')
