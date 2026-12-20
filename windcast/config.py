"""Every experiment setting lives here."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = Path(os.environ.get("WIND_RAW_DIR", Path.home() / "wind-data" / "kelmarsh_raw"))
_LOCAL_CACHE = RAW_DIR.parent / "cache"
APP_DATA = ROOT / "app_data"            # trained app model + cleaned data, committed for deployment
CACHE_DIR = Path(os.environ.get("WIND_CACHE_DIR") or (_LOCAL_CACHE if _LOCAL_CACHE.exists() else APP_DATA))
RESULTS = ROOT / "results"

TURBINE = 1
RATED_KW = 2050.0
ZIP_NAMES = {
    2018: "Kelmarsh_SCADA_2018_3084.zip",
    2019: "Kelmarsh_SCADA_2019_3085.zip",
    2020: "Kelmarsh_SCADA_2020_3086.zip",
    2021: "Kelmarsh_SCADA_2021_4456.zip",
}
# Every year Zenodo has, used only for the 2027 energy outlook (windcast.outlook).
ALL_ZIP_NAMES = ZIP_NAMES | {
    2016: "Kelmarsh_SCADA_2016_3082.zip",
    2017: "Kelmarsh_SCADA_2017_3083.zip",
    2022: "Kelmarsh_SCADA_2022_4457.zip",
    2023: "Kelmarsh_SCADA_2023_5961.zip",
    2024: "Kelmarsh_SCADA_2024_5962.zip",
}
SITE = dict(latitude=52.400604, longitude=-0.947133)   # Turbine 1, from Kelmarsh_WT_static.csv
SPLIT_YEARS = {"train": (2018, 2019), "val": (2020,), "test": (2021,)}

# Time is counted in 10-minute steps.
WINDOW = 256                              # about 43 h of history for each forecast
HORIZONS = (1, 3, 6, 12, 18, 24, 36)      # 10 min to 6 h ahead
MAIN_HORIZONS = (6, 36)                   # 1 h and 6 h: the headline results
TRAIN_STRIDE = 3                          # a training forecast every 30 min
EVAL_STRIDE = 6                           # a validation/test forecast every hour
MAX_FILL = 3                              # carry the last value forward at most 30 min
SEED = 42
