import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent.parent

def load_database(path: Path):
    db, features = json.loads(path.read_text())
    front = root / db["database"]["olhcv_qfq"]
    back = root / db["database"]["olhcv_hfq"]
    origin = root / db["database"]["olhcv_origin"]

    raw_panel = root / features["feature"]["raw_factor_panel"]
    clean_panel = root / features["feature"]["rankz_factor_panel"]

    return front, back, origin, raw_panel, clean_panel

QFQ_DB, HFQ_DB, ORIGIN_DB, RAW_PAENL, CLEAN_PANEL = load_database(root/"conf.json")