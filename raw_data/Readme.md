This repository contains data utilised in the work of assesing carbon flux with oxygen concentration profiles.

## Data Sources

We utilize two types of data for this analysis:

[1] David A. Siegel et al.; An operational overview of the EXport Processes in the Ocean from RemoTe Sensing (EXPORTS) Northeast Pacific field deployment. Elementa: Science of the Anthropocene 21 January 2021; 9 (1): 00107. doi: https://doi.org/10.1525/elementa.2020.00107

[2] Wong, A. P. S., et al. (2020), Argo Data 1999–2019: Two Million Temperature-Salinity Profiles and Subsurface Velocity Observations From a Global Array of Profiling Floats, Frontiers in Marine Science, 7(700), doi: https://doi.org/10.3389/fmars.2020.00700

### [1] EXPORTS 2018 Cruise Data
Data originates from the **EXPORTS 2018 cruise** in the North Pacific. 
* **Source:** [https://seabass.gsfc.nasa.gov/cruise/EXPORTSNP](https://seabass.gsfc.nasa.gov/cruise/EXPORTSNP)
* **File Format:** `.sb` (SeaBASS format)

Data consist of three independent oxygen measurements and carbon flux measured via sediment traps.
To ensure consistency across datasets, the following processing steps and conversion factors are applied.

All depth measurements are standardized to meters with conversion factor of pressure to depth $0.993\; \textrm{m}/\textrm{dPa}$.
Oxygen concentration are converted to $\mu\textrm{mol}/\textrm{L}$ with conversion factors:
* Winkler: $43.4859 \;\mu\textrm{mol}/\textrm{L} \Large/ \normalsize \textrm{ml}/\textrm{L}$
* Aanderaa and Seabird: $0.97371 \;\mu\textrm{mol}/\textrm{L} \Large/\normalsize \textrm{ml}/\textrm{kg}$

### [2] ARGO float oxygen data
Imported via package `oneargopy` ([github](https://github.com/NOAA-PMEL/OneArgoPy?tab=readme-ov-file)), profiles measured by ARGO floats in the ranges: latitudal from $49\degree$ to $\;51\degree$ and longitudal from $-145\degree$ to $-142\degree$ covering aproximatelly the same range as EXPORST cruise. Pressure conversion to depth is the same as in EXPORTS: $0.993\; \textrm{m}/\textrm{dPa}$ and oxygen concentration is in $\mu\textrm{mol}/\textrm{L}$.