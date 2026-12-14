"""自定义因子 — 流动性（liquidity）。

panel 面板约束：必须含有 ``[stock_code, trade_date]`` 以及
``returns``（小数）、``amount``（千元）。
"""

from __future__ import annotations

import polars as pl

from src.factors.registry import FactorEntry, register_fund79

from ._ops import TS_PART

def amihud_log(panel: pl.DataFrame):
    """Amihud 非流动性（对数）"""
    return panel.select(
        (pl.col("returns").abs() / pl.col("amount") * 1e6).log1p().alias("amihud_log")
    ).to_series()


def amt_ratio_20(panel: pl.DataFrame):
    """成交额相对 20 日均值"""
    ma20 = pl.col("amount").rolling_mean(20, min_samples=10).over(TS_PART)
    return panel.select((pl.col("amount") / ma20).alias("amt_ratio_20")).to_series()


def amt_cv_20(panel: pl.DataFrame):
    """成交额 20 日变异系数"""
    std = pl.col("amount").rolling_std(20, min_samples=10).over(TS_PART)
    mean_ = pl.col("amount").rolling_mean(20, min_samples=10).over(TS_PART)
    return panel.select((std / mean_).alias("amt_cv_20")).to_series()


_ENTRIES = (
    ("amihud_log", amihud_log, "normal", "liquidity", "Amihud 非流动性（对数）"),
    ("amt_ratio_20", amt_ratio_20, "normal", "liquidity", "成交额 / 20 日均值"),
    ("amt_cv_20", amt_cv_20, "normal", "liquidity", "成交额 20 日变异系数"),
)

for _fid, _impl, _direction, _category, _description in _ENTRIES:
    register_fund79(FactorEntry(id=_fid, impl=_impl, direction=_direction,
                                category=_category, description=_description))
