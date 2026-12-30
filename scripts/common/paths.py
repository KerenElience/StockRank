"""仓库路径常量：读取根目录 ``conf.json``，导出数据库与面板路径。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_database(path: Path):
    """解析 conf.json，返回原始库与各派生面板的绝对路径。"""
    db, features = json.loads(path.read_text(encoding="utf-8"))
    origin = ROOT / db["database"]["olhcv_origin"]
    status = ROOT / db["database"]["share_status"]

    raw_panel = ROOT / features["feature"]["raw_factor_panel"]
    clean_panel = ROOT / features["feature"]["rankz_factor_panel"]
    orth_panel = ROOT / features["feature"]["orth_factor_panel"]
    valuation_limit = ROOT / features["feature"]["valuation_limit_panel"]
    sw_industry = ROOT / features["feature"]["sw_industry_panel"]
    financial_pit = ROOT / features["feature"]["financial_pit_panel"]
    fina_indicator = ROOT / features["feature"]["fina_indicator_source"]
    risk_free = ROOT / features["feature"]["risk_free_panel"]

    return (origin, status, raw_panel, clean_panel, orth_panel, valuation_limit,
            sw_industry, financial_pit, fina_indicator, risk_free)


(ORIGIN_DB, STATUS_DB, RAW_PAENL, CLEAN_PANEL, ORTH_PANEL, VALUELIMIT_PANEL,
 SW_INDUSTRY, FINANCIAL_PIT, FINA_INDICATOR, RISK_FREE) = load_database(ROOT / "conf.json")
