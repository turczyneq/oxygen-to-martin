from oneargopy.OneArgo import Argo
from pathlib import Path

parent_dir = Path(__file__).parent

argo = Argo()

profiles_np = argo.select_profiles(
    lon_lim=[-145, -142], lat_lim=[49, 51], start_date="2018-01-01", type="bgc"
)

float_data = argo.load_float_data(profiles_np, ["PRES", "DOXY"])

to_save = parent_dir / "data" / "argo_np_data.csv"

float_data.to_csv(to_save)