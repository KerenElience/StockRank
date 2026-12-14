"""截面信号指标：日度 Rank IC、IC 汇总与 Newey-West t 值。"""
from __future__ import annotations

import logging

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)


def daily_rank_ic(df: pl.DataFrame, pred_col: str = "pred",
                  target_col: str = "target", date_col: str = "date",
                  method: str = "spearman") -> pl.Series:
    """每日 Rank IC：预测值与未来收益的横截面 Spearman 相关。"""
    df = df.drop_nulls(subset=[pred_col, target_col])
    stats = df.group_by(date_col).agg(
        pl.len().alias("n"),
        pl.col(pred_col).n_unique().alias("n_pred"),
        pl.col(target_col).n_unique().alias("n_target"),
    )
    valid_dates = stats.filter(
        (pl.col("n") >= 3) &
        (pl.col("n_pred") > 1) &
        (pl.col("n_target") > 1)
    ).select(date_col)
    logger.info("有效截面日期数: %d/%d", len(valid_dates), len(stats))
    df = df.join(valid_dates, on=date_col, how="inner")
    ic = (
        df.group_by(date_col)
        .agg(pl.corr(pred_col, target_col, method=method).alias("ic"))
        .sort(date_col)
    )
    return ic.drop_nulls("ic")["ic"]


def ic_summary(ic: pl.Series, periods_per_year: int = 252) -> dict:
    """IC 汇总：均值、标准差、ICIR、年化 ICIR、t 值、胜率。"""
    n = len(ic)
    if n == 0:
        return {
            "IC mean": np.nan, "IC std": np.nan, "ICIR": np.nan,
            "ICIR annual return": np.nan, "IC_t": np.nan, "IC win ratio": np.nan,
            "window days": 0,
        }

    mean_ic = ic.mean()
    std_ic = ic.std(ddof=1)
    n_eff = n * periods_per_year / 252
    icir = (mean_ic / std_ic) if std_ic and std_ic != 0 else np.nan
    t_value = (mean_ic / (std_ic / np.sqrt(n_eff))
               if std_ic and std_ic != 0 and n_eff > 1 else np.nan)
    win_rate = (ic > 0).mean()

    return {
        "IC mean": mean_ic,
        "IC std": std_ic,
        "ICIR": icir,
        "ICIR annual return": icir * np.sqrt(periods_per_year) if icir else np.nan,
        "IC_t": t_value,
        "IC win ratio": win_rate,
        "window days": n,
    }


def hac_t(values: np.ndarray, lags: int) -> float:
    """均值的 Newey-West t 值（Bartlett 核），用于重叠标签的 IC 显著性。"""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 10:
        return float("nan")
    mu = float(x.mean())
    e = x - mu
    var = float(e @ e / n)
    for lag in range(1, min(lags, n - 1) + 1):
        gamma = float(e[lag:] @ e[:-lag] / n)
        var += 2.0 * (1.0 - lag / (lags + 1.0)) * gamma
    if var <= 0:
        var = float(e @ e / n)
    return mu / np.sqrt(var / n) if var > 0 else float("nan")


def summarize_ic_by_factor(daily: pl.DataFrame, *, value_col: str = "ic",
                           factor_col: str = "factor",
                           date_col: str = "trade_date",
                           lags: int = 20,
                           include_year_mean: bool = False) -> pl.DataFrame:
    """按因子汇总日度 IC：均值、标准差、ICIR、HAC t、胜率与年度符号一致性。"""
    rows = []
    for (factor,), group in daily.group_by([factor_col], maintain_order=True):
        x = group[value_col].drop_nans().drop_nulls().to_numpy()
        x = x[np.isfinite(x)]
        if x.size == 0:
            continue
        mean = float(x.mean())
        std = float(x.std(ddof=1)) if x.size > 1 else float("nan")
        yearly = (group
                  .with_columns(pl.col(date_col).dt.year().alias("__year"))
                  .group_by("__year").agg(pl.col(value_col).mean().alias("__mean")))
        signs = yearly["__mean"].sign()
        consistency = (float((signs == np.sign(mean)).mean())
                       if len(yearly) else float("nan"))
        row = {
            "factor": factor,
            "ic_mean": mean,
            "ic_std": std,
            "icir": mean / std if std and np.isfinite(std) else float("nan"),
            "t_hac": hac_t(x, lags),
            "hit": float((x > 0).mean()),
            "n_days": int(x.size),
            "n_years": int(len(yearly)),
            "year_sign_consistency": consistency,
        }
        if include_year_mean:
            row["ic_year_mean"] = (float(yearly["__mean"].mean())
                                   if len(yearly) else float("nan"))
        rows.append(row)
    return pl.DataFrame(rows)
