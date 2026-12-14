"""自定义因子 — 股本结构与换手率（share_structure）。

panel 面板约束：必须含有 ``[stock_code, trade_date]`` 以及
``volume``（千股）、``float_share`` / ``free_float_share`` /
``total_share``（万股）。

市值类因子已移除：``close_raw × free_float_share`` 与 clean panel 的
中性化投影基完全共线，rank-z 后恒为常数；``close_raw × float_share``
与投影基仅差自由流通比例，残差后与 ``float_free_ratio`` / ``ffr_logit``
重复。
"""

from __future__ import annotations

import polars as pl

from src.factors.registry import FactorEntry, register_fund79

from ._ops import CS_PART, TS_PART, chg, cs_rank, rolling_pct, _clean, _turnover

PCT_WINDOW = 250
PCT_MIN_SAMPLES = 60


def _calc_ffr(num: pl.Expr, denom: pl.Expr):
    eps = 1e-6
    return (num / denom).clip(eps, 1.0 - eps)


def _turnover_free_clean() -> pl.Expr:
    return _clean(_turnover(pl.col("volume"), pl.col("free_float_share")))


## 1. 换手率
def turnover_free(panel: pl.DataFrame):
    """自由流通换手率"""
    return panel.select(
        _turnover(pl.col("volume"), pl.col("free_float_share")).alias("turnover_free")
    ).to_series()


def turnover_free_ma20(panel: pl.DataFrame):
    tf = _turnover_free_clean()
    return panel.select(tf.rolling_mean(20, min_samples=10).over(TS_PART).alias("turnover_free_ma20")).to_series()


def turnover_free_ma60(panel: pl.DataFrame):
    tf = _turnover_free_clean()
    return panel.select(tf.rolling_mean(60, min_samples=30).over(TS_PART).alias("turnover_free_ma60")).to_series()


def turnover_free_std20(panel: pl.DataFrame):
    tf = _turnover_free_clean()
    return panel.select(tf.rolling_std(20, min_samples=10).over(TS_PART).alias("turnover_free_std20")).to_series()


def turnover_ratio_20(panel: pl.DataFrame):
    tf = _turnover_free_clean()
    ma20 = tf.rolling_mean(20, min_samples=10).over(TS_PART)
    return panel.select((tf / ma20).alias("turnover_ratio_20")).to_series()


## 2. 股本结构
def free_float_ratio(panel: pl.DataFrame):
    """自由流通股 / 总股本"""
    return panel.select(
        _calc_ffr(pl.col("free_float_share"), pl.col("total_share")).alias("free_float_ratio")
    ).to_series()


def float_free_ratio(panel: pl.DataFrame):
    """自由流通股 / 流通股"""
    return panel.select(
        _calc_ffr(pl.col("free_float_share"), pl.col("float_share")).alias("float_free_ratio")
    ).to_series()


def total_share_chg_1(panel: pl.DataFrame):
    return panel.select(
        chg(pl.col("total_share"), 1).alias("total_share_chg_1")
    ).to_series()


def total_share_chg_20(panel: pl.DataFrame):
    return panel.select(
        chg(pl.col("total_share"), 20).alias("total_share_chg_20")
    ).to_series()


def total_share_chg_60(panel: pl.DataFrame):
    return panel.select(
        chg(pl.col("total_share"), 60).alias("total_share_chg_60")
    ).to_series()


def float_share_chg_20(panel: pl.DataFrame):
    return panel.select(
        chg(pl.col("float_share"), 20).alias("float_share_chg_20")
    ).to_series()


def float_share_chg_60(panel: pl.DataFrame):
    return panel.select(
        chg(pl.col("float_share"), 60).alias("float_share_chg_60")
    ).to_series()


def free_float_share_chg_1(panel: pl.DataFrame):
    return panel.select(
        chg(pl.col("free_float_share"), 1).alias("free_float_share_chg_1")
    ).to_series()


def free_float_share_chg_20(panel: pl.DataFrame):
    return panel.select(
        chg(pl.col("free_float_share"), 20).alias("free_float_share_chg_20")
    ).to_series()


def free_float_share_chg_60(panel: pl.DataFrame):
    return panel.select(
        chg(pl.col("free_float_share"), 60).alias("free_float_share_chg_60")
    ).to_series()


def ffr_logit(panel: pl.DataFrame):
    ffr = _calc_ffr(pl.col("free_float_share"), pl.col("total_share"))
    return panel.select(
        (ffr / (1 - ffr)).log().alias("ffr_logit")
    ).to_series()


def ffr_diff_20(panel: pl.DataFrame):
    ffr = _calc_ffr(pl.col("free_float_share"), pl.col("total_share"))
    return panel.select(
        ffr.diff(20).over(TS_PART).alias("ffr_diff_20")
        ).to_series()


def ffr_chg_20(panel: pl.DataFrame):
    ffr = _calc_ffr(pl.col("free_float_share"), pl.col("total_share"))
    return panel.select(
        chg(ffr, 20).alias("ffr_chg_20")
        ).to_series()


def ffr_rank_cs(panel: pl.DataFrame):
    ffr = _calc_ffr(pl.col("free_float_share"), pl.col("total_share"))
    return panel.select(
        cs_rank(ffr, [CS_PART]).alias("ffr_rank_cs")
        ).to_series()


def ffr_rank_ts(panel: pl.DataFrame):
    ffr = _calc_ffr(pl.col("free_float_share"), pl.col("total_share"))
    return panel.select(
        rolling_pct(ffr, PCT_WINDOW, PCT_MIN_SAMPLES).alias("ffr_rank_ts")
        ).to_series()


_ENTRIES = (
    ("turnover_free", turnover_free, "normal", "share_structure", "自由流通换手率"),
    ("free_float_ratio", free_float_ratio, "normal", "share_structure", "自由流通股 / 总股本"),
    ("float_free_ratio", float_free_ratio, "normal", "share_structure", "自由流通股 / 流通股"),
    ("total_share_chg_1", total_share_chg_1, "normal", "share_structure", "总股本 1 日变动率"),
    ("total_share_chg_20", total_share_chg_20, "normal", "share_structure", "总股本 20 日变动率"),
    ("total_share_chg_60", total_share_chg_60, "normal", "share_structure", "总股本 60 日变动率"),
    ("float_share_chg_20", float_share_chg_20, "normal", "share_structure", "流通股 20 日变动率"),
    ("float_share_chg_60", float_share_chg_60, "normal", "share_structure", "流通股 60 日变动率"),
    ("free_float_share_chg_1", free_float_share_chg_1, "normal", "share_structure", "自由流通股 1 日变动率"),
    ("free_float_share_chg_20", free_float_share_chg_20, "normal", "share_structure", "自由流通股 20 日变动率"),
    ("free_float_share_chg_60", free_float_share_chg_60, "normal", "share_structure", "自由流通股 60 日变动率"),
    ("ffr_logit", ffr_logit, "normal", "share_structure", "自由流通比例的 logit"),
    ("ffr_diff_20", ffr_diff_20, "normal", "share_structure", "自由流通比例 20 日差分"),
    ("ffr_chg_20", ffr_chg_20, "normal", "share_structure", "自由流通比例 20 日变动率"),
    ("ffr_rank_cs", ffr_rank_cs, "normal", "share_structure", "自由流通比例截面分位"),
    ("ffr_rank_ts", ffr_rank_ts, "normal", "share_structure", "自由流通比例自身 250 日分位"),
    ("turnover_free_ma20", turnover_free_ma20, "normal", "share_structure", "自由流通换手率 20 日均值"),
    ("turnover_free_ma60", turnover_free_ma60, "normal", "share_structure", "自由流通换手率 60 日均值"),
    ("turnover_free_std20", turnover_free_std20, "normal", "share_structure", "自由流通换手率 20 日标准差"),
    ("turnover_ratio_20", turnover_ratio_20, "normal", "share_structure", "自由流通换手率 / 20 日均值"),
)

for _fid, _impl, _direction, _category, _description in _ENTRIES:
    register_fund79(FactorEntry(id=_fid, impl=_impl, direction=_direction,
                                category=_category, description=_description))
