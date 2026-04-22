This repository contains data utilised in the work of assesing carbon flux with oxygen concentration profiles.

## Data Sources

We utilize two types of data for this analysis:

[1] todo cite

[2] todo cite

### [1] EXPORTS 2018 Cruise Data
Data originates from the **EXPORTS 2018 cruise** in the North Pacific. 
* **Source:** [SeaBASS EXPORTSNP](https://seabass.gsfc.nasa.gov/cruise/EXPORTSNP)
* **File Format:** `.sb` (SeaBASS format)

Data consist of three independent oxygen measurements and carbon flux measured via sediment traps.
To ensure consistency across datasets, the following processing steps and conversion factors are applied.

All depth measurements are standardized to meters with conversion factor of pressure to depth $0.993\; \textrm{m}/\textrm{dPa}$.
Oxygen concentration are converted to $\mu\textrm{mol}/\textrm{L}$ with conversion factors:
* Winkler: $43.4859 \;\mu\textrm{mol}/\textrm{L} \Large/ \normalsize \textrm{ml}/\textrm{L}$
* Aanderaa and Seabird: $0.97371 \;\mu\textrm{mol}/\textrm{L} \Large/\normalsize \textrm{ml}/\textrm{kg}$

### [2] ARGO float oxygen data
Imported via package `oneargopy` profiles measured by ARGO floats in the ranges: latitudal from $49\degree$ to $\;51\degree$ and longitudal from $-145\degree$ to $-142\degree$ covering aproximatelly the same range as EXPORST cruise. Pressure conversion to depth is the same as in EXPORTS: $0.993\; \textrm{m}/\textrm{dPa}$ and oxygen concentration is in $\mu\textrm{mol}/\textrm{L}$.