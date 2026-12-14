"""自定义因子 — 市场状态（market_state）。

panel 面板约束：必须含有 ``[stock_code, trade_date]`` 以及
``returns``（小数）、``volume``（千股）、``free_float_share``（万股）、
``amount``（千元）。输出按交易日聚合后广播回面板行。
"""

from __future__ import annotations

import polars as pl

from src.factors.registry import FactorEntry, register_fund79

from ._ops import CS_PART, _turnover


def _market_daily(panel: pl.DataFrame) -> pl.DataFrame:
    """按交易日聚合的市场状态基础量。"""
    return panel.group_by(CS_PART).agg(
        pl.col("returns").mean().alias("mkt_ret"),
        (pl.col("returns") > 0).mean().alias("mkt_breadth"),
        pl.col("returns").std().alias("mkt_dispersion"),
        pl.col("returns").skew().alias("mkt_skew"),
        pl.col("returns").quantile(0.99, "linear").alias("_p99"),
        pl.col("returns").quantile(0.01, "linear").alias("_p01"),
        _turnover(pl.col("volume"), pl.col("free_float_share")).mean()
        .alias("mkt_turnover"),
        pl.col("amount").sum().alias("_amt"),
    ).sort(CS_PART).with_columns(
        (pl.col("_p99") - pl.col("_p01")).alias("mkt_top_bottom_spread"),
        pl.col("_amt").log().alias("mkt_amt_log"),
    ).drop(["_p99", "_p01", "_amt"])


def _market_rolling(panel: pl.DataFrame) -> pl.DataFrame:
    """市场状态的 5/20/60 日滚动量。"""
    ret = pl.col("mkt_ret")
    lag = pl.col("mkt_ret").shift(1)
    return _market_daily(panel).with_columns(
        ret.rolling_sum(5, min_samples=3).alias("mkt_ret_5"),
        ret.rolling_sum(20, min_samples=10).alias("mkt_ret_20"),
        ret.rolling_std(20, min_samples=10).alias("mkt_vol_20"),
        ret.rolling_std(60, min_samples=30).alias("mkt_vol_60"),
        (ret > 0).cast(pl.Int8).rolling_sum(20, min_samples=10).alias("mkt_up_days_20"),
        ret.rolling_mean(20, min_samples=10).alias("_mx"),
        lag.rolling_mean(20, min_samples=10).alias("_ml"),
        (ret * lag).rolling_mean(20, min_samples=10).alias("_mxl"),
        ret.rolling_std(20, min_samples=10, ddof=0).alias("_sx"),
        lag.rolling_std(20, min_samples=10, ddof=0).alias("_sl"),
    ).with_columns(
        ((pl.col("_mxl") - pl.col("_mx") * pl.col("_ml"))
         / (pl.col("_sx") * pl.col("_sl"))).alias("mkt_autocorr_20")
    ).drop(["_mx", "_ml", "_mxl", "_sx", "_sl"])


def _broadcast(panel: pl.DataFrame, daily: pl.DataFrame, name: str) -> pl.Series:
    """把按日计算的结果按面板行序展开。"""
    return (panel.select(CS_PART)
            .join(daily.select(CS_PART, name), on=CS_PART, how="left",
                  maintain_order="left")
            .select(name).to_series())


def mkt_ret(panel: pl.DataFrame):
    return _broadcast(panel, _market_daily(panel), "mkt_ret")


def mkt_breadth(panel: pl.DataFrame):
    return _broadcast(panel, _market_daily(panel), "mkt_breadth")


def mkt_dispersion(panel: pl.DataFrame):
    return _broadcast(panel, _market_daily(panel), "mkt_dispersion")


def mkt_skew(panel: pl.DataFrame):
    return _broadcast(panel, _market_daily(panel), "mkt_skew")


def mkt_top_bottom_spread(panel: pl.DataFrame):
    return _broadcast(panel, _market_daily(panel), "mkt_top_bottom_spread")


def mkt_turnover(panel: pl.DataFrame):
    return _broadcast(panel, _market_daily(panel), "mkt_turnover")


def mkt_amt_log(panel: pl.DataFrame):
    return _broadcast(panel, _market_daily(panel), "mkt_amt_log")


def mkt_ret_5(panel: pl.DataFrame):
    return _broadcast(panel, _market_rolling(panel), "mkt_ret_5")


def mkt_ret_20(panel: pl.DataFrame):
    return _broadcast(panel, _market_rolling(panel), "mkt_ret_20")


def mkt_vol_20(panel: pl.DataFrame):
    return _broadcast(panel, _market_rolling(panel), "mkt_vol_20")


def mkt_vol_60(panel: pl.DataFrame):
    return _broadcast(panel, _market_rolling(panel), "mkt_vol_60")


def mkt_up_days_20(panel: pl.DataFrame):
    return _broadcast(panel, _market_rolling(panel), "mkt_up_days_20")


def mkt_autocorr_20(panel: pl.DataFrame):
    return _broadcast(panel, _market_rolling(panel), "mkt_autocorr_20")


_ENTRIES = (
    ("mkt_ret", mkt_ret, "normal", "market_state", "全市场日均涨跌"),
    ("mkt_breadth", mkt_breadth, "normal", "market_state", "上涨股票占比"),
    ("mkt_dispersion", mkt_dispersion, "normal", "market_state", "个股收益标准差"),
    ("mkt_skew", mkt_skew, "normal", "market_state", "个股收益偏度"),
    ("mkt_top_bottom_spread", mkt_top_bottom_spread, "normal", "market_state", "99% 与 1% 分位收益差"),
    ("mkt_turnover", mkt_turnover, "normal", "market_state", "全市场平均换手率"),
    ("mkt_amt_log", mkt_amt_log, "normal", "market_state", "全市场成交额（对数）"),
    ("mkt_ret_5", mkt_ret_5, "normal", "market_state", "市场 5 日累计收益"),
    ("mkt_ret_20", mkt_ret_20, "normal", "market_state", "市场 20 日累计收益"),
    ("mkt_vol_20", mkt_vol_20, "normal", "market_state", "市场 20 日收益标准差"),
    ("mkt_vol_60", mkt_vol_60, "normal", "market_state", "市场 60 日收益标准差"),
    ("mkt_up_days_20", mkt_up_days_20, "normal", "market_state", "20 日内上涨天数"),
    ("mkt_autocorr_20", mkt_autocorr_20, "normal", "market_state", "市场收益 20 日自相关"),
)

for _fid, _impl, _direction, _category, _description in _ENTRIES:
    register_fund79(FactorEntry(id=_fid, impl=_impl, direction=_direction,
                                category=_category, description=_description))
