# DM-GSTAR: Dirichlet–multinomial dynamic spatial weight for GSTAR

Code for the paper *A Dirichlet–multinomial dynamic spatial weight for GSTAR, with spectral analysis of the fire network in Kalimantan*.

## Contents
- `code/simulasi_dirichlet.py` – simulation study (100 replications, seed 2026)
- `code/coef_skenario.py` – coefficient recovery under the four scenarios
- `code/figuras_panel.py`, `code/figuras_ringkas.py` – simulation figures
- `code/analisis_data.py` – data analysis (tuning of κ and δ, spectral analysis, GSTAR, forecasts, figures)
- `code/data_geo/` – province boundaries used for the maps
- `supplementary/graf_dinamis_2025.gif` – animation of the daily network, 2025 burning season
- `data/` – put the daily FRP file and the grid shapefile here (see Data)

## Usage
```bash
pip install -r requirements.txt
python code/simulasi_dirichlet.py
python code/analisis_data.py --xlsx data/FRP_Pulau_Kalimantan.xlsx --shp data/GRID_05_x_0625_148.shp --out hasil_data --kappa 3 --decay 0.99
```
Python 3.13 was used.

## Data
NOAA-20 active-fire detections aggregated on 148 grid cells (0.5° × 0.625°) over Kalimantan, 2023-01-01 to 2026-11-25. Source and DOI: TODO.

## Citation
TODO (add paper reference when available).
