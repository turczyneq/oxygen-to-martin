from oneargopy.OneArgo import Argo

argo = Argo()

# profiles_uswc = argo.select_profiles(
#     lon_lim=[-145, -142], lat_lim=[49, 51], start_date="2021-01-01", type="bgc"
# )
single_profile = argo.select_profiles(floats=5903611)

float_data = argo.load_float_data(single_profile, ["PRES", "DOXY"])

float_data.to_csv('test.csv')