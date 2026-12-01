# POC flux without sediment traps: estimation from autonomous oxygen concentration measurements
by Radost Waszkiewicz, Jan Turczynowicz and Maciej Lisicki


*This repository accompanies a publication of the same title.*

<p align="center">
  <img src="banner.png" alt="oxygen concentration as a function of depth" width="50%"/>
  <div align="center" style="font-style: italic;">Schematic representation of the model underlying our estimation method.</div>
</p>


## Abstract
Particulate organic matter (POC) sinking to the depths of the ocean, also called marine snow, constitutes a downwards flux of carbon comparable in magnitude to anthropogenic CO2 emissions. Despite its critical importance to the Earth's carbon cycle significant uncertainty remains about both its magnitude and depth dependence. Here, we present a method for deriving local, time-averaged, depth-dependent POC flux from existing spatiotemporal measurements of oxygen concentrations and earlier measurements of diapycnal diffusivity. The methodology leverages the coupling between oxygen and carbon budgets through photosynthesis and respiration which, thanks to conservation laws and the flux-free condition at the surface, yields an integral representation of the POC flux. Using a large set of historical measurements of POC flux, we validate our new method against direct measurements using both sediment traps and thorium isotope imbalance measurements. We find that the deviation between our method and historical values is comparable to cross-measurement differences. Our technique offers a way to obtain POC flux from autonomous remote measurements, greatly reducing measurement costs relative to existing techniques.

## Repository structure

Given in "pipeline order"

| Directory          | Description                                                  |
| ------------------ | ------------------------------------------------------------ |
| `raw_data`         | raw files, as available in data repositories                 |
| `raw_data_scripts` | python scripts for turing raw data into uniform csv files    |
| `data`             | uniform csv files                                            |
| `analysis`         | scripts turning uniform data into agregates and results      |
| `results`          | analysis results, csv files ready for plotting               |
| `graphics`         | images of plots                                              |
| `graphics_scripts` | scripts which make plots                                     |

## Licence

Raw files are reproduced from open repositories. Consult the original sources for more details.
Software in this repository is licensed under GPLv3 or later. 
Processed files are licenced under GPLv3 or later or CC-BY-SA 4.0 or CC-BY-SA 3.0 the users choice.

Copyright (C) 2026 - Jan Turczynowicz and Radost Waszkiewicz

## How to cite

*POC flux without sediment traps: estimation from autonomous oxygen concentration measurements* Radost Waszkiewicz, Jan Turczynowicz and Maciej Lisicki (2026)

```bibtex
@misc{Waszkiewicz_2026,
  author       = {Waszkiewicz, Radost and Turczynowicz, Jan and Lisicki, Maciej},
  title        = {POC flux without sediment traps: estimation from autonomous oxygen concentration measurements},
  year         = {2026},
  howpublished = {\url{https://github.com/turczyneq/oxygen-to-martin}},
  note         = {GitHub repository},  
}
```
