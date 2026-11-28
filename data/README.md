# Data

| File | What | Source | Licence |
|---|---|---|---|
| `raw/bathymetry_bouznika.csv` | Depth grid 33.72–33.98°N, 7.45–6.95°W, 0.01° (~1 km) | EMODnet Bathymetry REST service, which serves the **GEBCO 2024** grid outside European waters | GEBCO: public domain / CC-BY attribution |
| `raw/offshore_bouznika.csv` | Offshore wave height, swell period, wave direction (33.93°N 7.30°W, ~95 m deep) + 10 m wind (33.83°N 7.12°W); 12-hourly, Nov 2025 – Oct 2026 | Open-Meteo Marine API (wave-model hindcast) + Open-Meteo Historical Weather (ERA5) | CC-BY 4.0 |
| `raw/ndbc_44013_sample.txt` | 300 rows of a raw NOAA NDBC standard-met file (Boston buoy 44013), to show the raw buoy format | NOAA National Data Buoy Center | public domain |
| `synthetic/` (git-ignored) | Rendered surf-cam timestacks with exact ground truth | `surfcast vision train` | generated |

`surfcast.data.fetch_bathymetry()` and `fetch_offshore()` re-download both datasets at higher resolution.

**There is no open archive of surf reports for Morocco**, so the human labels the forecast model learns
from are *simulated*: three observers with personal biases (+15%, −10%, 0) and ~18% multiplicative
noise, rounded to 0.5 ft. Everything upstream of the labels (seafloor, swell, wind, physics) is real.
