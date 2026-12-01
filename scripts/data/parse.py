import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent.parent

def load_database(path: Path):
    db, features = json.loads(path.read_text())
    origin = root / db["database"]["olhcv_origin"]
    status = root / db["database"]["share_status"]

    raw_panel = root / features["feature"]["raw_factor_panel"]
    clean_panel = root / features["feature"]["rankz_factor_panel"]
    valuation_limit = root / features["feature"]["valuation_limit_panel"]

    return origin, status, raw_panel, clean_panel, valuation_limit

ORIGIN_DB, STATUS_DB, RAW_PAENL, CLEAN_PANEL, VALUELIMIT_PANEL = load_database(root/"conf.json")