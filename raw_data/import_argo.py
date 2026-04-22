from oneargopy.OneArgo import Argo
from pathlib import Path
import pandas as pd

parent_dir = Path(__file__).parent
oxygen_dir = parent_dir.parent

'''
import and save ARGO float data
'''

argo = Argo()

profiles_np = argo.select_profiles(
    lon_lim=[-145, -142], lat_lim=[49, 51], start_date="2018-01-01", type="bgc"
)

float_data = argo.load_float_data(profiles_np, ["PRES", "DOXY"])

to_save_etire = oxygen_dir / "data" / "argo_np_data.csv"

float_data.to_csv(to_save_etire)

'''
save bin averaged data
'''

to_average = float_data[['PRES_ADJUSTED', 'DOXY_ADJUSTED']]

def average_dense(df, sections=80):
    '''
    Average data frame with given amount of sections and compute standard deviation of the mean

    Parameters
    ---------
    df: DataFrame
        data to average

    sections: int
        how many sections to average
    
    Returns
    --------
    DataFrame
        ["PRES_ADJUSTED", "DOXY_ADJUSTED"]
        [["mean", "sem"], ["mean", "sem"]] 
    '''
    
    df = df.copy()
    df["bin"] = pd.qcut(df["PRES_ADJUSTED"], q=sections)

    stats = df.groupby("bin", observed=False).agg(
        ["mean", "sem"]
    )

    return stats

oxygen_df_averaged = average_dense(to_average, sections=200)

to_save = oxygen_dir / "data" / "average_argo_np_oxygen.csv"
oxygen_df_averaged[['PRES_ADJUSTED', 'DOXY_ADJUSTED']].to_csv(to_save, index=False)