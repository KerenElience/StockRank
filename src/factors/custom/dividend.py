"""自定义因子 — 股息（dividend / flag）。

panel 面板约束：必须含有 ``[stock_code, trade_date]`` 以及
``dv_ttm``、``pb``、``pe_ttm``、``industry``。

``dv_missing`` 标记数据缺失，``dv_paying`` 标记"当年实际派息"。两者分开，
避免把"不派息"与"数据缺失"混同为同一个零值：派息率（``dv_time_pe``）与
行业内股息分位（``dv_rank_ind``）只对真实派息样本有意义，缺失样本由
``dv_missing`` 单独进入模型。
"""
from __future__ import annotations

import polars as pl

from src.factors.registry import FactorEntry, register_fund79

from ._ops import CS_PART, chg, _clean


def dv_missing(panel: pl.DataFrame) -> pl.Series:
    """dv_ttm 缺失标记"""
    return panel.select(
        pl.col("dv_ttm").is_null().cast(pl.Int8).alias("dv_missing")
    ).to_series()


def dv_paying(panel: pl.DataFrame) -> pl.Series:
    """是否派息：dv_ttm 非空且大于 0 记为 1，否则（含缺失）记为 0。"""
    return panel.select(
        pl.when(pl.col("dv_ttm").is_not_null() & (pl.col("dv_ttm") > 0))
        .then(1).otherwise(0).cast(pl.Int8).alias("dv_paying")
    ).to_series()


def dv_return(panel: pl.DataFrame):
    """dv / pb"""
    dv = _clean(pl.col("dv_ttm"))
    pb = _clean(pl.col("pb"))
    return panel.select((dv / pb).alias("dv_return")).to_series()


def dv_time_pe(panel: pl.DataFrame):
    """dv * pe：约等于派息率 D/E（仅盈利且派息样本）"""
    dv = _clean(pl.col("dv_ttm"))
    pe = _clean(pl.col("pe_ttm"))
    return panel.select((dv * pe).alias("dv_time_pe")).to_series()


def dv_chg_20(panel: pl.DataFrame):
    dv = _clean(pl.col("dv_ttm"))
    return panel.select(chg(dv, 20).alias("dv_chg_20")).to_series()


def dv_chg_60(panel: pl.DataFrame):
    dv = _clean(pl.col("dv_ttm"))
    return panel.select(chg(dv, 60).alias("dv_chg_60")).to_series()


def dv_yield_rel(panel: pl.DataFrame):
    """dv 相对行业内均值的倍数"""
    dv = _clean(pl.col("dv_ttm"))
    return panel.select(
        (dv / dv.mean().over([CS_PART, "industry"])).alias("dv_yield_rel")
    ).to_series()


_ENTRIES = (
    ("dv_missing", dv_missing, "normal", "flag", "dv_ttm 缺失标记"),
    ("dv_paying", dv_paying, "normal", "flag", "是否派息（非空且 > 0）"),
    ("dv_return", dv_return, "normal", "dividend", "dv_ttm / pb"),
    ("dv_time_pe", dv_time_pe, "normal", "dividend", "dv_ttm * pe_ttm（派息率代理）"),
    ("dv_chg_20", dv_chg_20, "normal", "dividend", "dv 20 日变动率"),
    ("dv_chg_60", dv_chg_60, "normal", "dividend", "dv 60 日变动率"),
    ("dv_yield_rel", dv_yield_rel, "normal", "dividend", "dv 相对行业内均值"),
)

for _fid, _impl, _direction, _category, _description in _ENTRIES:
    register_fund79(FactorEntry(id=_fid, impl=_impl, direction=_direction,
                                category=_category, description=_description))
