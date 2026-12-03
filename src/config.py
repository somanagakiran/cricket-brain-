"""Central paths and settings shared by every module.

Keeping paths in one place means scripts work no matter which folder you run them from.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # untouched Cricsheet downloads (zip + extracted JSON)
PROCESSED_DIR = DATA_DIR / "processed"  # clean Parquet tables produced by the parser
CUSTOM_DIR = DATA_DIR / "custom"        # your own recorded data (shot direction, line/length) - later phases
MODELS_DIR = ROOT / "models"            # saved trained models (.joblib / .json / .pt)
OUTPUTS_DIR = ROOT / "outputs"          # charts, reports, prediction logs

# Cricsheet competitions we know how to download.
# Key = short name used on the command line, value = zip file name on cricsheet.org/downloads/
CRICSHEET_BASE_URL = "https://cricsheet.org/downloads/"
COMPETITIONS = {
    "ipl": "ipl_json.zip",
    "t20i": "t20s_male_json.zip",
    "odi": "odis_male_json.zip",
    "test": "tests_male_json.zip",
}

for _d in (RAW_DIR, PROCESSED_DIR, CUSTOM_DIR, MODELS_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
