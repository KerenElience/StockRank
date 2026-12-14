"""自定义因子 — 估值（valuation / valuation_rank）。

panel 面板约束：必须含有主要关键列 [stock_code, trade_date] 以及
``pe_ttm``、``pb``、``ps_ttm``、``dv_ttm``、``industry``、``roe_report``
（TTM ROE，公告日 as-of，小数）。

估值因子直接取倒数并**保留负值**：亏损股的负 PE 对应负 EP，在行业内
rank 中自然排到末尾，而不是被当作缺失剔除。这样既避免缺失模式本身
携带行业/市值暴露，也让 ``ep_rank_ind`` 的排序方向与经济学含义一致
（PE 本身不能直接排序，越负的 PE 不代表越便宜）。

``pe_chg_*`` / ``*_cv60`` / ``*_pct_250`` 仍只在正 PE 上计算，负 PE 的
变化率没有经济含义。
"""

from __future__ import annotations

import polars as pl

from src.factors.registry import FactorEntry, register_fund79

from ._ops import CS_PART, TS_PART, chg, cs_rank, rolling_pct, _clean

PCT_WINDOW = 250
PCT_MIN_SAMPLES = 60
CV_WINDOW = 60
CV_MIN_SAMPLES = 40


def _inverse(col: pl.Expr) -> pl.Expr:
    """0 以外的有限值取倒数；保留负值（亏损股的负 EP/负 BP）。"""
    return pl.when(col.is_not_null() & (col != 0)).then(1 / col).otherwise(None)


## 1. 估值（保留负值）
def ep(panel: pl.DataFrame) -> pl.Series:
    """ 1 / pe_ttm（亏损股为负）"""
    return panel.select(_inverse(pl.col("pe_ttm")).alias("ep")).to_series()


def bp(panel: pl.DataFrame) -> pl.Series:
    """ 1 / pb（净资产为负的股票为负）"""
    return panel.select(_inverse(pl.col("pb")).alias("bp")).to_series()


def sp(panel: pl.DataFrame) -> pl.Series:
    """ 1 / ps_ttm"""
    return panel.select(_inverse(pl.col("ps_ttm")).alias("sp")).to_series()


def eval_industry(panel: pl.DataFrame):
    """行业内 pe 相对中位数的偏离"""
    pe = _clean(pl.col("pe_ttm"))
    return panel.select(
        (pe / pe.median().over([CS_PART, "industry"]) - 1).alias("eval_industry")
    ).to_series()


def pe_cv60(panel: pl.DataFrame):
    """pe 60 日变异系数"""
    pe = _clean(pl.col("pe_ttm"))
    std = pe.rolling_std(CV_WINDOW, min_samples=CV_MIN_SAMPLES)
    mean_ = pe.rolling_mean(CV_WINDOW, min_samples=CV_MIN_SAMPLES)
    return panel.select((std / mean_).over(TS_PART).alias("pe_cv60")).to_series()


def pb_cv60(panel: pl.DataFrame):
    """pb 60 日变异系数"""
    pb = _clean(pl.col("pb"))
    std = pb.rolling_std(CV_WINDOW, min_samples=CV_MIN_SAMPLES)
    mean_ = pb.rolling_mean(CV_WINDOW, min_samples=CV_MIN_SAMPLES)
    return panel.select((std / mean_).over(TS_PART).alias("pb_cv60")).to_series()


def dv_cv60(panel: pl.DataFrame):
    """dv 60 日变异系数"""
    dv = _clean(pl.col("dv_ttm"))
    std = dv.rolling_std(CV_WINDOW, min_samples=CV_MIN_SAMPLES)
    mean_ = dv.rolling_mean(CV_WINDOW, min_samples=CV_MIN_SAMPLES)
    return panel.select((std / mean_).over(TS_PART).alias("dv_cv60")).to_series()


def pe_chg_20(panel: pl.DataFrame):
    pe = _clean(pl.col("pe_ttm"))
    return panel.select(chg(pe, 20).alias("pe_chg_20")).to_series()


def pe_chg_60(panel: pl.DataFrame):
    pe = _clean(pl.col("pe_ttm"))
    return panel.select(chg(pe, 60).alias("pe_chg_60")).to_series()


def bp_chg_20(panel: pl.DataFrame):
    bp_ = 1 / _clean(pl.col("pb"))
    return panel.select(chg(bp_, 20).alias("bp_chg_20")).to_series()


def bp_chg_60(panel: pl.DataFrame):
    bp_ = 1 / _clean(pl.col("pb"))
    return panel.select(chg(bp_, 60).alias("bp_chg_60")).to_series()


## 2. 估值截面 / 行业内分位 / 自身历史分位
def ep_rank_ind(panel: pl.DataFrame):
    ep_ = _inverse(pl.col("pe_ttm"))
    return panel.select(cs_rank(ep_, [CS_PART, "industry"]).alias("ep_rank_ind")).to_series()


def bp_rank_ind(panel: pl.DataFrame):
    bp_ = _inverse(pl.col("pb"))
    return panel.select(cs_rank(bp_, [CS_PART, "industry"]).alias("bp_rank_ind")).to_series()


def sp_rank_ind(panel: pl.DataFrame):
    sp_ = _inverse(pl.col("ps_ttm"))
    return panel.select(cs_rank(sp_, [CS_PART, "industry"]).alias("sp_rank_ind")).to_series()


def dv_rank_ind(panel: pl.DataFrame):
    dv = _clean(pl.col("dv_ttm"))
    return panel.select(cs_rank(dv, [CS_PART, "industry"]).alias("dv_rank_ind")).to_series()


def roe_rank_ind(panel: pl.DataFrame):
    roe = pl.col("roe_report")
    return panel.select(cs_rank(roe, [CS_PART, "industry"]).alias("roe_rank_ind")).to_series()


def ep_rank_cs(panel: pl.DataFrame):
    ep_ = _inverse(pl.col("pe_ttm"))
    return panel.select(cs_rank(ep_, [CS_PART]).alias("ep_rank_cs")).to_series()


def bp_rank_cs(panel: pl.DataFrame):
    bp_ = _inverse(pl.col("pb"))
    return panel.select(cs_rank(bp_, [CS_PART]).alias("bp_rank_cs")).to_series()


def sp_rank_cs(panel: pl.DataFrame):
    sp_ = _inverse(pl.col("ps_ttm"))
    return panel.select(cs_rank(sp_, [CS_PART]).alias("sp_rank_cs")).to_series()


def pe_pct_250(panel: pl.DataFrame):
    pe = _clean(pl.col("pe_ttm"))
    return panel.select(
        rolling_pct(pe, PCT_WINDOW, PCT_MIN_SAMPLES).alias("pe_pct_250")
        ).to_series()


def pb_pct_250(panel: pl.DataFrame):
    pb = _clean(pl.col("pb"))
    return panel.select(
        rolling_pct(pb, PCT_WINDOW, PCT_MIN_SAMPLES).alias("pb_pct_250")
        ).to_series()


def dv_pct_250(panel: pl.DataFrame):
    dv = _clean(pl.col("dv_ttm"))
    return panel.select(
        rolling_pct(dv, PCT_WINDOW, PCT_MIN_SAMPLES).alias("dv_pct_250")
        ).to_series()


_ENTRIES = (
    ("ep", ep, "normal", "valuation", "1 / pe_ttm（亏损为负）"),
    ("bp", bp, "normal", "valuation", "1 / pb（净资产为负时保留负值）"),
    ("sp", sp, "normal", "valuation", "1 / ps_ttm"),
    ("eval_industry", eval_industry, "reverse", "valuation", "pe 相对行业中位数的偏离"),
    ("pe_cv60", pe_cv60, "reverse", "valuation", "pe 60 日变异系数"),
    ("pb_cv60", pb_cv60, "reverse", "valuation", "pb 60 日变异系数"),
    ("dv_cv60", dv_cv60, "reverse", "valuation", "dv 60 日变异系数"),
    ("pe_chg_20", pe_chg_20, "reverse", "valuation", "pe 20 日变动率"),
    ("pe_chg_60", pe_chg_60, "reverse", "valuation", "pe 60 日变动率"),
    ("bp_chg_20", bp_chg_20, "normal", "valuation", "bp 20 日变动率"),
    ("bp_chg_60", bp_chg_60, "normal", "valuation", "bp 60 日变动率"),
    ("ep_rank_ind", ep_rank_ind, "normal", "valuation_rank", "ep 行业内分位"),
    ("bp_rank_ind", bp_rank_ind, "normal", "valuation_rank", "bp 行业内分位"),
    ("sp_rank_ind", sp_rank_ind, "normal", "valuation_rank", "sp 行业内分位"),
    ("dv_rank_ind", dv_rank_ind, "normal", "valuation_rank", "dv 行业内分位"),
    ("roe_rank_ind", roe_rank_ind, "normal", "valuation_rank", "年报 ROE 行业内分位"),
    ("ep_rank_cs", ep_rank_cs, "normal", "valuation_rank", "ep 截面分位"),
    ("bp_rank_cs", bp_rank_cs, "normal", "valuation_rank", "bp 截面分位"),
    ("sp_rank_cs", sp_rank_cs, "normal", "valuation_rank", "sp 截面分位"),
    ("pe_pct_250", pe_pct_250, "reverse", "valuation_rank", "pe 自身 250 日分位"),
    ("pb_pct_250", pb_pct_250, "reverse", "valuation_rank", "pb 自身 250 日分位"),
    ("dv_pct_250", dv_pct_250, "normal", "valuation_rank", "dv 自身 250 日分位"),
)

for _fid, _impl, _direction, _category, _description in _ENTRIES:
    register_fund79(FactorEntry(id=_fid, impl=_impl, direction=_direction,
                                category=_category, description=_description))
