"""自定义因子 — 复权事件（adjust）。

panel 面板约束：必须含有 ``[stock_code, trade_date]`` 以及 ``adj_factor``。
"""

from __future__ import annotations

import polars as pl

from src.factors.registry import FactorEntry, register_fund79

from ._ops import TS_PART

ADJ_EPS = 1e-10


def _adj_ratio(col: pl.Expr, lag: int) -> pl.Expr:
    return col / col.shift(lag).over(TS_PART)


def adj_chg(panel: pl.DataFrame):
    """复权因子单日变动"""
    return panel.select(
        (_adj_ratio(pl.col("adj_factor"), 1) - 1).alias("adj_chg")
    ).to_series()


def adj_trace_20(panel: pl.DataFrame):
    """20 日累计复权因子变动（对数）"""
    return panel.select(
        _adj_ratio(pl.col("adj_factor"), 20).log().alias("adj_trace_20")
    ).to_series()


def adj_trace_60(panel: pl.DataFrame):
    """60 日累计复权因子变动（对数）"""
    return panel.select(
        _adj_ratio(pl.col("adj_factor"), 60).log().alias("adj_trace_60")
    ).to_series()


def adj_trace_250(panel: pl.DataFrame):
    """250 日累计复权因子变动（对数）"""
    return panel.select(
        _adj_ratio(pl.col("adj_factor"), 250).log().alias("adj_trace_250")
    ).to_series()


def adj_event(panel: pl.DataFrame):
    """当日是否发生复权事件"""
    return panel.select(
        ((_adj_ratio(pl.col("adj_factor"), 1) - 1).abs() > ADJ_EPS)
        .fill_null(False).cast(pl.Int8).alias("adj_event")
    ).to_series()


def days_since_adj(panel: pl.DataFrame):
    """距最近一次复权事件的天数"""
    event = (_adj_ratio(pl.col("adj_factor"), 1) - 1).abs() > ADJ_EPS
    rn = pl.int_range(pl.len()).over(TS_PART)
    last = pl.when(event.fill_null(False)).then(rn).otherwise(None).forward_fill().over(TS_PART)
    return panel.select((rn - last).alias("days_since_adj")).to_series()


def adj_freq_250(panel: pl.DataFrame):
    """250 日内复权事件次数"""
    event = (_adj_ratio(pl.col("adj_factor"), 1) - 1).abs() > ADJ_EPS
    count = pl.when(event.fill_null(False)).then(1).otherwise(0)
    return panel.select(
        count.rolling_sum(250, min_samples=1).over(TS_PART).alias("adj_freq_250")
    ).to_series()


_ENTRIES = (
    ("adj_chg", adj_chg, "normal", "adjust", "复权因子单日变动"),
    ("adj_trace_20", adj_trace_20, "normal", "adjust", "20 日累计复权因子变动（对数）"),
    ("adj_trace_60", adj_trace_60, "normal", "adjust", "60 日累计复权因子变动（对数）"),
    ("adj_trace_250", adj_trace_250, "normal", "adjust", "250 日累计复权因子变动（对数）"),
    ("adj_event", adj_event, "normal", "adjust", "当日是否发生复权事件"),
    ("days_since_adj", days_since_adj, "normal", "adjust", "距最近一次复权事件的天数"),
    ("adj_freq_250", adj_freq_250, "normal", "adjust", "250 日内复权事件次数"),
)

for _fid, _impl, _direction, _category, _description in _ENTRIES:
    register_fund79(FactorEntry(id=_fid, impl=_impl, direction=_direction,
                                category=_category, description=_description))
