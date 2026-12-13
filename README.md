# JF–Stony Run confluence LST transect 2026: drone thermal vs air temperature

Exploratory analysis of the **July 1 2026** midday air-temperature walk (39 stops, 12:23–13:25 EDT) around Druid Lake / Reservoir Hill / the Stony Run–Jones Falls confluence, Baltimore, compared with a drone thermal survey and 1 m land cover.

**Main question: is it cooler down by the stream? Yes.** Within 20 m of the Jones Falls channel, the air was about 2 °C cooler and the ground surface about 8 °C cooler than across the rest of the valley (see [Is it cooler by the stream?](#is-it-cooler-by-the-stream)).

**Credits.** Thermal imaging: **Katie O'Meara** (drone operator; DJI Mavic 3 Thermal, flight 12:18–12:48 EDT). Air temperature: Ren Dodge (Protmex YT606 handheld, ±0.5 °C, unshielded, ~1.6 m). Land cover: Chesapeake Bay Program / Chesapeake Conservancy / USGS 1 m LULC, 2021/22 (2024 edition). Elevation: USGS 3DEP 1/3 arc-second.

![Land surface temperature, July 1 2026](figures/thermal_map_LST_20260701_credit_OMeara.png)

*Land surface temperature, July 1 2026, 12:18–12:48 EDT. **Thermal imaging: Katie O'Meara** (DJI Mavic 3 Thermal). Calibrated to °C from radiometric images (±~4 °C). Please credit Katie O'Meara when reusing the thermal map or raster.*

## Methods
Katie O'Meara flew a DJI Mavic 3 Thermal (M3T) on July 1 2026 at ~91–112 m above ground. The radiometric images were mosaicked into an orthomosaic (12:18–12:48 EDT, 5.8 cm pixels). The exported mosaic was an uncalibrated 8-bit greyscale display, so 16 radiometric R-JPEGs were decoded to °C with the DJI Thermal SDK (v1.4; emissivity 0.95) and registered to it, giving surface temperature = 29.6 + 0.175 × grey (R² 0.60, ±~4 °C, saturating above ~60 °C). Over the same midday window, Ren Dodge walked 39 stops (12:23–13:25 EDT) and read air temperature and relative humidity at ~1.6 m with a Protmex YT606 handheld meter (±0.5 °C, unshielded). The 21 stops inside the thermal frame are used here, with surface temperature sampled as a 5 m mean around each stop. The background air temperature at the Baltimore Inner Harbor ASOS station (KDMH) rose only ~0.6 °C per hour during the walk (34.4 → 35.0 → 35.6 °C at 11:53, 12:53 and 13:53 EDT), small next to the ~6 °C spread between stops. Walk time was therefore treated as negligible and not modelled.


## Is it cooler by the stream?

Yes, in both the air and on the surface (`scripts/model/cooler_by_stream.py`, figure `figures/cooler_by_stream_20260701.png`).

- **Air:** the 3 stops within 20 m of the open Jones Falls channel (16–18) had a median of 34.6 °C, against 36.5 °C for the other 18. Air temperature rises with distance from the stream (Spearman ρ = 0.61, p = 0.003).
  - The stream is also the valley floor (r(distance, elevation) = 0.81). Once elevation is in the model, distance adds nothing significant (p = 0.14).
  - So in the air, "by the stream" and "low ground" are the same signal.
- **Surface:** for all ~193k drone pixels in the frame, median LST is 41 °C within 20 m of the channel and 49 °C beyond it.
  - LST peaks at 20–40 m (54.5 °C), where roads and I-83 parallel the stream.
  - Bins are in `data/derived/LST_by_stream_distance_bins.csv`.
- The stream line is the NHD flowline for the Jones Falls (FType 460). The buried Stony Run (FType 334) and Druid Lake's artificial path are excluded.
  - Per-stop distances are in `data/derived/stops_distance_to_stream.csv`.

## Rotated map set (thermal-mosaic frame)
Maps share one frame: the minimum rotated rectangle around the thermal mosaic (776 × 296 m, long axis rotated 31° from east), saved as `data/frame/ThermalFrame_JonesFalls_20260701.shp` (EPSG:6488). The 21 air-temp stops inside it are in `data/frame/AirTempStops_InThermalFrame_20260701.shp` (renumbered 1–21 in walk order; original IDs 10–19, 22–25, 33–39 are kept in the `stop_orig` field and in `data/frame/stop_renumber_crosswalk.csv`). Stops 1 and 2 (original 10 and 11) were on a bridge deck: the lidar bare-earth DEM gives the ground under the bridge, so their elevation is set to 50 m with pavement land cover and no canopy (`data/derived/stop_overrides.csv`, applied in every model). North arrows point off-vertical because the frame is rotated.
- `figures/map_rotated_thermal_LST_20260701.png`: land surface temperature (thermal imaging: Katie O'Meara).
- `figures/map_rotated_topo_1m_DEM.png`: USGS 3DEP 1 m lidar DEM (project MD_4County_D24), hillshade with 2 m contours.
- `figures/map_rotated_landcover_CBP_2021-22.png`: Chesapeake Bay Program 1 m LULC 2021/22 (T3, 2024 edition), classes grouped into 8 types.

## Train/test model: air temp from LST, elevation, canopy (21 in-frame stops)
`scripts/model/airtemp_split.py`. Predictors per stop, all sampled from the same 1 m grids used for the map: LST (5 m mean), elevation (USGS 3DEP 1 m), tree-canopy fraction within 50 m (CBP LULC). OLS.

| model | single 14/7 split test RMSE | repeated splits (2000×) median RMSE | LOOCV RMSE |
|---|---|---|---|
| LST + elev + canopy50 | 0.80 | 0.82 | 0.79 |
| elev + canopy50 | 0.80 | 0.77 | 0.76 |
| elev only | 0.92 | 0.89 | 0.88 |
| LST only | 1.01 | 1.58 | 1.56 |
| null (training mean) | 1.10 | 1.54 | 1.55 |

Single split: test stops 8, 11, 13, 15, 16, 17, 21 (seed 42). Full table: `data/derived/model_split_results.csv`.

**Reading it.** With n = 21 one split is noisy, so the repeated-split and LOOCV numbers are the ones to trust. Elevation carries most of the skill (+0.7 °C per 10 m; lower ground cooler), canopy adds a useful amount (about −0.4 °C per +10 % canopy within 50 m), and LST adds nothing (held-out error 0.82 °C with it vs 0.77 °C without). `figures/map_rotated_predicted_airtemp_EXPLORATORY.png` applies the full model across the mosaic; grey areas are outside the training range (e.g. Druid Lake, dense canopy) and should not be read.

![LST adds no skill](figures/lst_no_gain_airtemp_20260701.png)

`scripts/model/lst_no_gain_fig.py`: (a) air vs LST at the 21 stops (r = 0.31); (b) held-out error with and without LST.

![land cover vs LST](figures/landcover_vs_LST_300pts_20260701.png)

`scripts/model/landcover_vs_lst_points.py`: 300 random points in the frame. Land-cover class explains 47% of drone LST variance (water 35 °C … roads 54 °C median); −1.3 °C per +10 % canopy within 10 m. Land cover predicts surface temperature well, even though surface temperature does not predict air temperature. Points: `data/derived/landcover_vs_LST_300pts.csv`.

## Elevation + full land-cover classes (21 in-frame stops)
`scripts/model/landcover_classes_and_section.py`. Elevation (USGS 3DEP 1 m) plus the fraction of each grouped CBP class within 50 m: tree canopy, impervious (roads, structures, other), turf/low vegetation (reference class), water. OLS, 2000 repeated 14/7 splits + LOOCV.

| model | R² (all 21) | repeated median RMSE | LOOCV RMSE |
|---|---|---|---|
| elev | 0.71 | 0.89 | 0.88 |
| elev+canopy | 0.80 | 0.77 | 0.76 |
| elev+impervious | 0.71 | 0.94 | 0.92 |
| elev+turf/low veg | 0.75 | 0.90 | 0.87 |
| elev+water | 0.72 | 0.96 | 0.94 |
| elev+canopy+impervious | 0.82 | 0.79 | 0.77 |
| elev+canopy+impervious+water (all LC; turf = reference) | 0.84 | 0.84 | 0.80 |
| all LC, no elevation | 0.71 | 1.04 | 1.01 |
| canopy | 0.31 | 1.41 | 1.41 |
| impervious | 0.08 | 1.60 | 1.59 |
| null (mean) | 0.00 | 1.54 | 1.55 |

**Reading it.** Adding land-cover classes beyond canopy raises in-sample R² (0.80 → 0.84 with all classes) but not out-of-sample skill: elevation + canopy is still the best (repeated-split 0.77 °C, LOOCV 0.76). Impervious and turf fractions track elevation (r = −0.34 and +0.57), so with 21 stops they can't be separated from it. Full table: `data/derived/model_landcover_classes_results.csv`.

## Study area
![study area](figures/study_area_baltimore_sentinel2.png)

`scripts/maps/study_area.py`. Baltimore overview and study-area detail on Copernicus Sentinel-2 L2A true colour (31 May 2026, 10 m, Element 84 / AWS Open Data), with USGS NHD streams, the thermal-mosaic frame, the 21 stops and the valley transect. (OSM tiles and higher-resolution imagery hosts weren't reachable from the build environment.)

All figures use the shared style in `scripts/figstyle.py` (text scaled 2×, footers wrapped below the axes).

## Valley side views
`scripts/model/section_panels.py`. A transect along the frame's long axis (WSW → ENE, rotated 31°) crosses the Jones Falls valley; every panel shows the 1 m ground profile along it plus the elevation range across the full frame width, with all 21 stops projected onto the line.

| panel | file |
|---|---|
| Drone LST (median across frame + at stops + 5-stop moving average) | `figures/section_LST_20260701.png` |
| Air temperature (stops + 5-stop moving average) | `figures/section_airtemp_20260701.png` |
| Land-cover class shares across the frame width | `figures/section_landcover_20260701.png` |
| Model-predicted air temp (LST + elev + canopy50) | `figures/section_predicted_airtemp_20260701.png` |

Air temp follows the valley: ~38 °C on the western upland, ~35 °C on the valley floor, ~36 °C on the eastern terrace. LST swings far more and tracks air only loosely (r = 0.31). The earlier combined figure (`figures/cross_section_valley_elev_airtemp_20260701.png`, LST shifted by 13.4 °C onto the air axis) is kept but superseded.

## Dashboard
`docs/index.html`: a single scrolling page. It has the answer, key numbers, and jump buttons to sections for study area, surface, air, land cover, modelled air temperature (with model tables), citywide corridors, methods, and stop data. Served by GitHub Pages from `main` / `docs`.

## Layout
- `scripts/thermal/`: clip Katie's mosaic to the study boundary (`build.py`), decode R-JPEGs with the DJI Thermal SDK v1.4 (`decall.py`), register images to the mosaic (`reg.py`), fit gray→°C (`fit.py`, `cal.py`), figures (`calfig.py`, `fig_c3.py`, `thermal_map.py`).
- `scripts/maps/`: rotated frame + shapefiles (`frame.py`) and the three maps (`maps.py`; land-cover input is an ImageServer `exportImage` GeoTIFF in ESRI:102039, not stored here).
- `scripts/model/`: train/test split model and predicted map (`airtemp_split.py`).
- `scripts/landcover/`: land-cover fractions via the CBP ImageServer (`fetch_landcover_histograms.js`), models + cross-validation (`model.py`), figure (`figlc.py`).
- `data/derived/`: small per-stop tables and model results, plus `thermal_surfaceTemp_20260701_1m_dCx10_EPSG6488.tif` (calibrated LST at ~1 m, int16 tenths of °C, -9999 = no data, EPSG:6488; thermal imaging by Katie O'Meara).
- `figures/`: thermal map (`thermal_map_LST_20260701_credit_OMeara.png`), thermal vs air map/scatter, calibration, land-cover model figure.

Scripts are as run on 2026-12-12; input paths are hard-coded and need adapting.

## Thermal calibration (summary)
Katie's orthomosaic export is 8-bit gray (`isCalibrated=False`). 16 of the 18 sample R-JPEGs were decoded to °C (emissivity 0.95, distance 25 m, RH 50 %, reflected 36 °C), registered to the mosaic (r 0.72–0.96), and a pooled fit gave **T(°C) = 29.6 + 0.175 × gray** (R² 0.60, pixel RMSE 7.2 °C). Absolute accuracy roughly ±4–5 °C; hot roofs >60 °C are underestimated (export saturates). A native °C export from the processing software would replace this.

## Land-cover model (exploratory)
Predictors per stop: tree canopy, impervious and water fractions in 10/25/50/100 m buffers; minutes since walk start; DEM elevation; drone surface temperature (5 m mean, 21 stops only). OLS, leave-one-out CV (LOOCV RMSE vs a no-predictor null).

| model | n | R² | LOOCV RMSE (°C) |
|---|---|---|---|
| null | 39 | 0.00 | 1.50 |
| canopy 50 m | 39 | 0.39 | 1.19 |
| canopy 25 m | 39 | 0.38 | 1.20 |
| elevation | 39 | 0.44 | 1.15 |
| null | 21 | 0.00 | 1.55 |
| time | 21 | 0.61 | 1.03 |
| time + canopy 50 m | 21 | 0.65 | 1.01 |
| time + elevation | 21 | 0.71 | 0.94 |
| time + drone surface + canopy 50 m | 21 | 0.67 | 1.03 |
| drone surface alone | 21 | 0.10 | 1.56 |

Full table: `data/derived/model_comparison.csv`.

**What the data support**
- Tree canopy within ~25–50 m is the best land-cover predictor: about **−0.4 °C per +10 % canopy** (n = 39, R² 0.39). Impervious fraction adds little. Smaller (10 m) and larger (100 m) buffers do worse.
- **Drone surface temperature does not help predict air temperature** here (adds nothing once time is in; alone R² 0.10).
- **Time is treated as negligible.** The walk lasted 62 min and matches the drone flight window. Background air temperature barely moved: the Baltimore Inner Harbor ASOS (KDMH) read 35.0 °C at 12:53 and 35.6 °C at 13:53 EDT (+0.6 °C/h; BWI similar), small against the ~6 °C spread between stops (`data/derived/background_asos_20260701.csv`, via Iowa Environmental Mesonet). Removing that background trend slightly strengthens the elevation effect (0.076 → 0.084 °C/m). The route did descend as it went (time vs elevation r = −0.62), but since the background was stable this mostly reflects place, not time.
- With n = 21–39 from one walk, effects are still descriptive, not causal.

## Caveats
Single walk; background drift of ~+0.6 °C/h ignored in the main models (see above).
The sun/shade field in the original air-temperature sheet was judged unreliable by R. Dodge and is excluded from all tables, models and figures.
Single 62-minute walk, one instrument, unshielded sensor, phone-GPS positions (several m), surface vs air at different heights, only 11 min of overlap between walk start and flight, 18 of the 39 walk stops (original IDs 1–9, 20–21, 26–32) outside the thermal mosaic.

## Data not in this repo
Raw and partner data are deliberately excluded (`.gitignore`); much of it is Katie O'Meara's. They live in Ren's project folder `IALE 2027/Stony-Run-Confluence-Project/`:
- `REN DODGE +OMEARA share/`: Katie's R-JPEGs, `2026_07_01_orthomosaic for air temp synch .zip`, 3D model (originals also in Katie's Google Drive share).
- `04_data/air-temp-2026-07-01/`: `Temp_Location_Groups_0701.csv` and the study boundary shapefile.
- `04_data/thermal-mosaic-2026-07-01/`: full-resolution clipped gray mosaic (5.8 cm) and calibrated °C GeoTIFF (17 cm), EPSG:6488. Only the 1 m version is in this repo.
- Land cover: query the CBP ImageServer `cicgis.org/.../CBW_LULC_T3_2024_Edition_2/ImageServer`; elevation: `prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/n40w077/`.
