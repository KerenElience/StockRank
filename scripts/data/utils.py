# -*- coding: utf-8 -*-
"""量价因子面板增量更新的调用入口（纯本地计算，无网络请求）。

实现见 :class:`build_feature_panel.FactorPanelBuilder`。
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from scripts.data.parse import ORIGIN_DB, RAW_PAENL

logger = logging.getLogger("panel_utils")

MAINBOARD_PREFIX = ("600", "601", "603", "605", "000", "001", "002", "003")


def mainboard_sql(column: str = "stock_code") -> str:
    """DuckDB 主板前缀过滤条件。"""
    prefixes = ", ".join(f"'{p}'" for p in MAINBOARD_PREFIX)
    return f"substr({column}, 1, 3) IN ({prefixes})"


def update_feature_panel(duckdb_path: str | None = None,
                         panel_path: str | Path | None = None,
                         end_date: str | None = None,
                         batch_cols: int = 20,
                         warmup_days: int | None = None,
                         column_config: str | Path | None = None) -> dict:
    """增量计算量价因子并写回面板，返回 {"status", ...}。

    column_config 为剔除列 JSON（键 drop），需与全量构建时一致。
    status 取值：full / ok / no-data / up-to-date / error。
    """
    from scripts.data.build_feature_panel import WARMUP_DATES, FactorPanelBuilder

    skip = []
    if column_config is not None:
        skip = json.loads(Path(column_config).read_text(encoding="utf-8"))["drop"]
    builder = FactorPanelBuilder(duckdb_path or ORIGIN_DB,
                                 panel_path or RAW_PAENL,
                                 batch_cols=batch_cols,
                                 skip_col=skip,
                                 warmup_dates=WARMUP_DATES if warmup_days is None else warmup_days)
    return builder.update(end_date)
