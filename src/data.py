from pathlib import Path
import urllib.request
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "online_shoppers_intention.csv"
UCI_URL = "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip"
MIRROR_URL = "https://raw.githubusercontent.com/A3RDLab/LLM-dev-demo/main/function_call_and_agent_demo/agent_harness_demo/data/public_online_shoppers_intention.csv"
TARGET = "Revenue"
FEATURE_COLUMNS = ["Administrative","Administrative_Duration","Informational","Informational_Duration","ProductRelated","ProductRelated_Duration","BounceRates","ExitRates","PageValues","SpecialDay","Month","OperatingSystems","Browser","Region","TrafficType","VisitorType","Weekend"]
NUMERIC_COLUMNS = ["Administrative","Administrative_Duration","Informational","Informational_Duration","ProductRelated","ProductRelated_Duration","BounceRates","ExitRates","PageValues","SpecialDay","OperatingSystems","Browser","Region","TrafficType"]
CATEGORICAL_COLUMNS = ["Month","VisitorType","Weekend"]

def _download():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive = DATA_DIR / "uci_dataset.zip"
    try:
        urllib.request.urlretrieve(UCI_URL, archive)
        with zipfile.ZipFile(archive) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not names:
                raise RuntimeError("UCI archive contained no CSV.")
            chosen = next((n for n in names if "online" in n.lower()), names[0])
            with z.open(chosen) as src, open(CSV_PATH, "wb") as dst:
                dst.write(src.read())
    except Exception as official_error:
        try:
            req = urllib.request.Request(MIRROR_URL, headers={"User-Agent":"PurchaseIntentML/1.0"})
            with urllib.request.urlopen(req, timeout=45) as response, open(CSV_PATH, "wb") as dst:
                dst.write(response.read())
        except Exception as mirror_error:
            raise RuntimeError(f"Dataset download failed. UCI: {official_error}; mirror: {mirror_error}") from mirror_error

def load_dataset():
    if not CSV_PATH.exists():
        _download()
    df = pd.read_csv(CSV_PATH)
    missing = [c for c in FEATURE_COLUMNS + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df[TARGET] = df[TARGET].astype(bool)
    if len(df) != 12330:
        raise ValueError(f"Expected 12,330 rows; found {len(df)}. Check dataset source.")
    return df

if __name__ == "__main__":
    d = load_dataset()
    print(f"Loaded {len(d):,} sessions, {len(FEATURE_COLUMNS)} predictors.")
    print(d[TARGET].value_counts())
