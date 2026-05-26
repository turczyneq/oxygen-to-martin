def parsing_function(column_name):
    if "[" in column_name:
        return column_name.split("]")[0].split(" [")
    return column_name, pint_pandas.pint_array.NO_UNIT
