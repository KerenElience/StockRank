from __future__ import annotations

import polars as pl

# ---------------------------------------------------------------------------
# Partition keys (must match src.factors.alpha101._ops)
# ---------------------------------------------------------------------------

TS_PART = "stock_code"
"""Partition column for time-series operators (rolling within stock)."""

CS_PART = "trade_date"
"""Partition column for cross-sectional operators (rank within day)."""

def cs_rank(col: pl.Expr, by: list[str]) -> pl.Expr:
    """`RANK` — cross-section percentile rank in `[0, 1]` per day.

    Uses `method='average'` ranking divided by the per-day count of
    non-null values, matching pandas `rank(axis=1, pct=True)`.
    NaN is treated as missing.
    """
    clean = col.fill_nan(None)
    return clean.rank(method="average").over(by) / clean.count().over(by)

def rolling_pct(col: pl.Expr, window: int, min_samples: int):
    """个股价位在自身滚动窗口中的分位；分母用窗口内有效观测数，避免前段低估。"""
    valid = col.is_not_null().rolling_sum(window_size=window, min_samples=1).over(TS_PART)
    return (col.rolling_rank(window_size=window, min_samples=min_samples)
            .over(TS_PART) / valid)

def chg(col: pl.Expr, d: int) -> pl.Expr:
    return col / col.shift(d).over(TS_PART) - 1

def _clean(col: pl.Expr) -> pl.Expr:
    """只保留正值，非正值视为缺失（估值/股息类因子的统一前置清洗）。"""
    return pl.when(col > 0).then(col).otherwise(None)

def _turnover(volume: pl.Expr, shares: pl.Expr) -> pl.Expr:
    """换手率：成交量（千股）折算为股后除以股本（万股）。"""
    return volume / shares / 10
