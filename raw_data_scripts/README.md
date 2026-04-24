Scripts which turn raw datafiles to a uniform family of csv datasets.

# EXPORTS data

Data consist of three independent oxygen measurements and carbon flux measured via sediment traps.
To ensure consistency across datasets, the following processing steps and conversion factors are applied.

All depth measurements are standardized to meters with conversion factor of pressure to depth $0.993\; \textrm{m}/\textrm{dPa}$.
Oxygen concentration are converted to $\mu\textrm{mol}/\textrm{L}$ with conversion factors:
* Winkler: $44.66 \;\mu\textrm{mol} \Large/ \normalsize \textrm{ml}$
* Aanderaa and Seabird: $1.027 \;\mu\textrm{mol}/\textrm{L} \Large/\normalsize \mu\textrm{mol}/\textrm{kg}$

# ARGO data
Imported via package `oneargopy` ([github](https://github.com/NOAA-PMEL/OneArgoPy?tab=readme-ov-file)), profiles measured by ARGO floats in the ranges: latitudal from $49\degree$ to $\;51\degree$ and longitudal from $-145\degree$ to $-142\degree$ covering aproximatelly the same range as EXPORST cruise. Pressure conversion to depth is the same as in EXPORTS: $0.993\; \textrm{m}/\textrm{dPa}$ and oxygen concentration is in $\mu\textrm{mol}/\textrm{L}$.