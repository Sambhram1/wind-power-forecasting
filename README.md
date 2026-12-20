# Multi-resolution wind power forecasting (Phase 2)

Forecasts one turbine's power from 10 minutes to 6 hours ahead and tests whether filter,
wavelet and VMD features improve on raw features.

Data: Kelmarsh wind farm, Turbine 1 (Senvion MM92, 2050 kW), 10-minute SCADA.
Source: https://zenodo.org/records/16807551 (CC-BY-4.0, cite it in the report).
Train 2018-19, validate 2020, test 2021. This data has no air pressure signal in use.

## Python

    pip install -r requirements-dev.txt    # Python 3.12; requirements.txt is only the app
    python -m windcast.download            # Turbine 1 only, to ~/wind-data
    python -m pytest                       # leakage and maths checks
    python -m windcast.run                 # trains everything, writes results/
    python -m windcast.plots               # draws results/figures/
    python -m windcast.compare             # every 2021 forecast beside real power, figures 8-10

Results are cached in ~/wind-data/cache. Delete that folder after changing features or models.

## MATLAB

Keep `wind_sim.m` and `kelmarsh_turbine1.csv` in the same folder. No toolboxes are needed.

    wind_sim                               % a week from 15 Nov 2021, 1 hour ahead
    wind_sim([2021 3 1], 5, 6)             % 5 days from 1 Mar 2021, 6 hours ahead

The simulation trains its own ridge regression in MATLAB. It does not replay the Python models.
The blade speed on screen is illustrative.

## Review 2 slides

    python -m windcast.slides short <phase1.pptx> MiniProject_Review2_Presentation.pptx
    python -m windcast.slides long <phase1.pptx> MiniProject_Review2_Backup_16_slides.pptx

Needs the Python results and figures, and `matlab/wind_sim_preview.png`.

## Interactive app

Double-click `run_app.bat`, or:

    python -m windcast.app_models          # once: trains the app's models (about 2 min)
    streamlit run app.py

Pick any moment in 2021, change the recent wind or switch the turbine off, and the 6-hour forecast updates.
The "Try your own data" tab takes an edited CSV of the last 43 hours.

## 2027 energy outlook

    python -m windcast.download --all      # Turbine 1, 2016-2024 (only the 5 needed columns)
    python -m windcast.weather             # ERA5 hourly wind at the site, 2000 onward (Open-Meteo, free)
    python -m windcast.outlook             # results/outlook_2027_*.csv, figures 11-12

Hour-by-hour weather cannot be forecast a year ahead, so this predicts 2027's energy and its likely range.
It learns how ERA5 wind becomes this turbine's power, then replays every complete past weather year.
Back-test: each year from 2018 to 2024 predicted with only earlier weather.
Weather data: Open-Meteo historical API (ERA5, Copernicus), https://open-meteo.com, CC-BY-4.0.

## Deployment

Streamlit Community Cloud runs `app.py` with `requirements.txt` (Python 3.12).
The app reads `app_data/` (trained app model and cleaned data) when `~/wind-data/cache` is absent.
After retraining with `python -m windcast.app_models`, copy `app_models.pkl` and `clean.parquet` from
`~/wind-data/cache` into `app_data/` and push.
