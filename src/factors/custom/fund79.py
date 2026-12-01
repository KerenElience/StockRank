"""自定义因子：估值、股本结构、股息、复权、流动性与市场状态。

panel 面板约束：必须含有主要关键列 [stock_code, trade_date] 以及计算相关列
`close_raw`, `returns`, `volume`, `amount`, `adj_factor`,
`pe_ttm`, `pb`, `ps_ttm`, `dv_ttm`,
`float_share`, `free_float_share`, `total_share`
`industry`

`close_raw` 为未复权收盘价格
`returns` 为pct_chg / 100，变成纯小数
`*_share` 单位均为万股，
`volume` 单位为千股，计算后获得
`amount` 单位为千元

"""

from __future__ import annotations

import polars as pl

from src.factors.registry import FactorEntry, register_fund79

from ._ops import (
    CS_PART,
    TS_PART,
    cs_rank,
    rolling_pct,
    chg
)

PCT_WINDOW = 250
PCT_MIN_SAMPLES = 60
CV_WINDOW = 60
CV_MIN_SAMPLES = 40
ADJ_EPS = 1e-10


def _clean(col: pl.Expr):
    return pl.when(col > 0).then(col).otherwise(None)

## 1. 有效性标记
def pe_missing(panel: pl.DataFrame) -> pl.Series:
    """pe_ttm 缺失标记"""
    return panel.select(
        pl.col("pe_ttm").is_null().cast(pl.Int8).alias("pe_missing")
    ).to_series()

def dv_missing(panel: pl.DataFrame) -> pl.Series:
    """dv_ttm 缺失标记"""
    return panel.select(
        pl.col("dv_ttm").is_null().cast(pl.Int8).alias("dv_missing")
    ).to_series()

## 2. 估值
def ep(panel: pl.DataFrame) -> pl.Series:
    """ 1 / pe"""
    cond = _clean(pl.col("pe_ttm"))
    return panel.select((1 / cond).alias("ep")).to_series()

def bp(panel: pl.DataFrame) -> pl.Series:
    """ 1 / pb"""
    cond = _clean(pl.col("pb"))
    return panel.select((1 / cond).alias("bp")).to_series()

def sp(panel: pl.DataFrame) -> pl.Series:
    """ 1 / ps"""
    cond = _clean(pl.col("ps_ttm"))
    return panel.select((1 / cond).alias("sp")).to_series()

def roe_proxy(panel: pl.DataFrame):
    """ pb / pe"""
    pe = _clean(pl.col("pe_ttm"))
    pb = _clean(pl.col("pb"))
    return panel.select((pb / pe).alias("roe_proxy")).to_series()

def ps_divid_pe(panel: pl.DataFrame):
    """ps / pe"""
    ps = _clean(pl.col("ps_ttm"))
    pe = _clean(pl.col("pe_ttm"))
    return panel.select((ps / pe).alias("ps_divid_pe")).to_series()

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
    pb = _clean(pl.col("pb"))
    bp = 1/pb
    return panel.select(chg(bp, 20).alias("bp_chg_20")).to_series()

def bp_chg_60(panel: pl.DataFrame):
    pb = _clean(pl.col("pb"))
    bp = 1/pb
    return panel.select(chg(bp, 60).alias("bp_chg_60")).to_series()

## 3. 估值截面 / 行业内分位 / 自身历史分位
def pe_rank_ind(panel: pl.DataFrame):
    pe = _clean(pl.col("pe_ttm"))
    return panel.select(cs_rank(pe, [CS_PART, "industry"]).alias("pe_rank_ind")).to_series()

def pb_rank_ind(panel: pl.DataFrame):
    pb = _clean(pl.col('pb'))
    return panel.select(cs_rank(pb, [CS_PART, "industry"]).alias("pb_rank_ind")).to_series()

def ps_rank_ind(panel: pl.DataFrame):
    ps = _clean(pl.col("ps_ttm"))
    return panel.select(cs_rank(ps, [CS_PART, "industry"]).alias("ps_rank_ind")).to_series()

def dv_rank_ind(panel: pl.DataFrame):
    dv = _clean(pl.col("dv_ttm"))
    return panel.select(cs_rank(dv, [CS_PART, "industry"]).alias("dv_rank_ind")).to_series()

def roe_rank_ind(panel: pl.DataFrame):
    pb = _clean(pl.col("pb"))
    pe = _clean(pl.col("pe_ttm"))
    roe = pb / pe
    return panel.select(cs_rank(roe, [CS_PART, "industry"]).alias("roe_rank_ind")).to_series()

def ep_rank_cs(panel: pl.DataFrame):
    pe = _clean(pl.col("pe_ttm"))
    ep = 1 / pe
    return panel.select(cs_rank(ep, [CS_PART]).alias("ep_rank_cs")).to_series()

def bp_rank_cs(panel: pl.DataFrame):
    pb = _clean(pl.col("pb"))
    bp = 1 / pb
    return panel.select(cs_rank(bp, [CS_PART]).alias("bp_rank_cs")).to_series()

def sp_rank_cs(panel: pl.DataFrame):
    ps = _clean(pl.col("ps_ttm"))
    sp = 1 / ps
    return panel.select(cs_rank(sp, [CS_PART]).alias("sp_rank_cs")).to_series()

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

## 4. 股本结构
def _calc_ffr(num: pl.Expr, denom: pl.Expr):
    eps = 1e-6
    return (num / denom).clip(eps, 1.0 - eps)

def _turnover(volume: pl.Expr, shares: pl.Expr) -> pl.Expr:
    """换手率：成交量（千股）折算为股后除以股本（万股）。"""
    return volume / shares / 10

def turnover_free(panel: pl.DataFrame):
    """自由流通换手率"""
    return panel.select(
        _turnover(pl.col("volume"), pl.col("free_float_share")).alias("turnover_free")
    ).to_series()

def turnover_float(panel: pl.DataFrame):
    """流通换手率"""
    return panel.select(
        _turnover(pl.col("volume"), pl.col("float_share")).alias("turnover_float")
    ).to_series()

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

def float_mv(panel: pl.DataFrame):
    """流通市值"""
    return panel.select(
        (pl.col("float_share") * pl.col("close_raw")).alias("float_mv")
    ).to_series()

def free_float_mv(panel: pl.DataFrame):
    """自由流通市值"""
    return panel.select(
        (pl.col("free_float_share") * pl.col("close_raw")).alias("free_float_mv")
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

def free_float_rela_lock_strongth(panel: pl.DataFrame):
    """自由流通口径与流通口径换手率之差"""
    return panel.select(
        (_turnover(pl.col("volume"), pl.col("free_float_share"))
         - _turnover(pl.col("volume"), pl.col("float_share")))
        .alias("free_float_rela_lock_strongth")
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

def _turnover_free_clean() -> pl.Expr:
    return _clean(_turnover(pl.col("volume"), pl.col("free_float_share")))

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

## 5. 股息
def dv_filled(panel: pl.DataFrame):
    """dv_ttm 缺失与负值统一置 0"""
    return panel.select(
        _clean(pl.col("dv_ttm")).fill_null(0).alias("dv_filled")
    ).to_series()

def dv_return(panel: pl.DataFrame):
    """dv / pb"""
    dv = _clean(pl.col("dv_ttm"))
    pb = _clean(pl.col("pb"))
    return panel.select((dv / pb).alias("dv_return")).to_series()

def dv_time_pe(panel: pl.DataFrame):
    """dv * pe"""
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

## 6. 复权事件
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

## 7. 流动性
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

## 8. 市场状态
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
    ("pe_missing", pe_missing, "normal", "flag", "pe_ttm 缺失标记"),
    ("dv_missing", dv_missing, "normal", "flag", "dv_ttm 缺失标记"),
    ("ep", ep, "normal", "valuation", "1 / pe_ttm"),
    ("bp", bp, "normal", "valuation", "1 / pb"),
    ("sp", sp, "normal", "valuation", "1 / ps_ttm"),
    ("roe_proxy", roe_proxy, "normal", "valuation", "pb / pe_ttm"),
    ("ps_divid_pe", ps_divid_pe, "normal", "valuation", "ps_ttm / pe_ttm"),
    ("eval_industry", eval_industry, "reverse", "valuation", "pe 相对行业中位数的偏离"),
    ("pe_cv60", pe_cv60, "reverse", "valuation", "pe 60 日变异系数"),
    ("pb_cv60", pb_cv60, "reverse", "valuation", "pb 60 日变异系数"),
    ("dv_cv60", dv_cv60, "reverse", "valuation", "dv 60 日变异系数"),
    ("pe_chg_20", pe_chg_20, "reverse", "valuation", "pe 20 日变动率"),
    ("pe_chg_60", pe_chg_60, "reverse", "valuation", "pe 60 日变动率"),
    ("bp_chg_20", bp_chg_20, "normal", "valuation", "bp 20 日变动率"),
    ("bp_chg_60", bp_chg_60, "normal", "valuation", "bp 60 日变动率"),
    ("pe_rank_ind", pe_rank_ind, "reverse", "valuation_rank", "pe 行业内分位"),
    ("pb_rank_ind", pb_rank_ind, "reverse", "valuation_rank", "pb 行业内分位"),
    ("ps_rank_ind", ps_rank_ind, "reverse", "valuation_rank", "ps 行业内分位"),
    ("dv_rank_ind", dv_rank_ind, "normal", "valuation_rank", "dv 行业内分位"),
    ("roe_rank_ind", roe_rank_ind, "normal", "valuation_rank", "roe 行业内分位"),
    ("ep_rank_cs", ep_rank_cs, "normal", "valuation_rank", "ep 截面分位"),
    ("bp_rank_cs", bp_rank_cs, "normal", "valuation_rank", "bp 截面分位"),
    ("sp_rank_cs", sp_rank_cs, "normal", "valuation_rank", "sp 截面分位"),
    ("pe_pct_250", pe_pct_250, "reverse", "valuation_rank", "pe 自身 250 日分位"),
    ("pb_pct_250", pb_pct_250, "reverse", "valuation_rank", "pb 自身 250 日分位"),
    ("dv_pct_250", dv_pct_250, "normal", "valuation_rank", "dv 自身 250 日分位"),
    ("turnover_free", turnover_free, "normal", "share_structure", "自由流通换手率"),
    ("turnover_float", turnover_float, "normal", "share_structure", "流通换手率"),
    ("free_float_ratio", free_float_ratio, "normal", "share_structure", "自由流通股 / 总股本"),
    ("float_free_ratio", float_free_ratio, "normal", "share_structure", "自由流通股 / 流通股"),
    ("float_mv", float_mv, "normal", "share_structure", "流通市值"),
    ("free_float_mv", free_float_mv, "normal", "share_structure", "自由流通市值"),
    ("total_share_chg_1", total_share_chg_1, "normal", "share_structure", "总股本 1 日变动率"),
    ("total_share_chg_20", total_share_chg_20, "normal", "share_structure", "总股本 20 日变动率"),
    ("total_share_chg_60", total_share_chg_60, "normal", "share_structure", "总股本 60 日变动率"),
    ("float_share_chg_20", float_share_chg_20, "normal", "share_structure", "流通股 20 日变动率"),
    ("float_share_chg_60", float_share_chg_60, "normal", "share_structure", "流通股 60 日变动率"),
    ("free_float_share_chg_1", free_float_share_chg_1, "normal", "share_structure", "自由流通股 1 日变动率"),
    ("free_float_share_chg_20", free_float_share_chg_20, "normal", "share_structure", "自由流通股 20 日变动率"),
    ("free_float_share_chg_60", free_float_share_chg_60, "normal", "share_structure", "自由流通股 60 日变动率"),
    ("free_float_rela_lock_strongth", free_float_rela_lock_strongth, "normal", "share_structure", "自由流通与流通换手率之差"),
    ("ffr_logit", ffr_logit, "normal", "share_structure", "自由流通比例的 logit"),
    ("ffr_diff_20", ffr_diff_20, "normal", "share_structure", "自由流通比例 20 日差分"),
    ("ffr_chg_20", ffr_chg_20, "normal", "share_structure", "自由流通比例 20 日变动率"),
    ("ffr_rank_cs", ffr_rank_cs, "normal", "share_structure", "自由流通比例截面分位"),
    ("ffr_rank_ts", ffr_rank_ts, "normal", "share_structure", "自由流通比例自身 250 日分位"),
    ("turnover_free_ma20", turnover_free_ma20, "normal", "share_structure", "自由流通换手率 20 日均值"),
    ("turnover_free_ma60", turnover_free_ma60, "normal", "share_structure", "自由流通换手率 60 日均值"),
    ("turnover_free_std20", turnover_free_std20, "normal", "share_structure", "自由流通换手率 20 日标准差"),
    ("turnover_ratio_20", turnover_ratio_20, "normal", "share_structure", "自由流通换手率 / 20 日均值"),
    ("dv_filled", dv_filled, "normal", "dividend", "dv 缺失与负值置 0"),
    ("dv_return", dv_return, "normal", "dividend", "dv_ttm / pb"),
    ("dv_time_pe", dv_time_pe, "normal", "dividend", "dv_ttm * pe_ttm"),
    ("dv_chg_20", dv_chg_20, "normal", "dividend", "dv 20 日变动率"),
    ("dv_chg_60", dv_chg_60, "normal", "dividend", "dv 60 日变动率"),
    ("dv_yield_rel", dv_yield_rel, "normal", "dividend", "dv 相对行业内均值"),
    ("adj_chg", adj_chg, "normal", "adjust", "复权因子单日变动"),
    ("adj_trace_20", adj_trace_20, "normal", "adjust", "20 日累计复权因子变动（对数）"),
    ("adj_trace_60", adj_trace_60, "normal", "adjust", "60 日累计复权因子变动（对数）"),
    ("adj_trace_250", adj_trace_250, "normal", "adjust", "250 日累计复权因子变动（对数）"),
    ("adj_event", adj_event, "normal", "adjust", "当日是否发生复权事件"),
    ("days_since_adj", days_since_adj, "normal", "adjust", "距最近一次复权事件的天数"),
    ("adj_freq_250", adj_freq_250, "normal", "adjust", "250 日内复权事件次数"),
    ("amihud_log", amihud_log, "normal", "liquidity", "Amihud 非流动性（对数）"),
    ("amt_ratio_20", amt_ratio_20, "normal", "liquidity", "成交额 / 20 日均值"),
    ("amt_cv_20", amt_cv_20, "normal", "liquidity", "成交额 20 日变异系数"),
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
