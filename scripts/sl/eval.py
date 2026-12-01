"""信号评估：IC 指标块与滚动训练评估入口。

组合绩效由 :mod:`backtest` 提供，默认使用缓冲调仓 + 市值区间 + 行业配额。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from backtest import (BUFFER_HIGH, BUFFER_LOW, COST_RATE,
                      SIZE_HI, SIZE_LO, SIZE_PANEL, buffer_eval)

logger = logging.getLogger(__name__)

LABLE_COL = ["ret_3", "ret_5", "ret_10", "ret_15", "ret_20",
             "y_excess_3", "y_excess_5", "y_excess_10", "y_excess_15", "y_excess_20",
             "gaussian_rank3", "gaussian_rank5", "gaussian_rank10", "gaussian_rank15", "gaussian_rank20"]


def daily_rank_ic(df: pl.DataFrame, pred_col: str = "pred",
                  target_col: str = "target", date_col: str = "date",
                  method: str = "spearman"):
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
    logger.info(f"有效截面日期数: {len(valid_dates)}/{len(stats)}")
    df = df.join(valid_dates, on=date_col, how="inner")
    ic = (
        df.group_by(date_col)
        .agg(pl.corr(pred_col, target_col, method=method).alias("ic"))
        .sort(date_col)
    )
    return ic.drop_nulls("ic")["ic"]


def ic_summary(ic: pl.Series, periods_per_year=252):
    """IC 汇总：均值、标准差、ICIR、年化 ICIR、t 值、胜率。"""
    n = len(ic)
    if n == 0:
        return {
            "IC mean": np.nan, "IC std": np.nan, "ICIR": np.nan,
            "ICIR annual return": np.nan, "IC_t": np.nan, "IC win ratio": np.nan,
            "window days": 0
        }

    mean_ic = ic.mean()
    std_ic = ic.std(ddof=1)
    n_eff = n * periods_per_year / 252
    icir = (mean_ic / std_ic) if std_ic and std_ic != 0 else np.nan
    t_value = mean_ic / (std_ic / np.sqrt(n_eff)) if std_ic and std_ic != 0 and n_eff > 1 else np.nan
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


def evaluate(
    predictions: pl.DataFrame,
    target: Path,
    target_col: str,
    hold_days: int,
    k: int = 50,
    trend_window: int = 20,
    trend_low: float = 0.5,
    trend_exit: float | None = -0.02,
    rebuy_return: float = 0.0,
    trend_min_days: int = 0,
    weight_path: Path | None = None,
) -> dict:
    """信号指标块 + 缓冲调仓组合绩效块。"""
    start_time, end_time = predictions["trade_date"].min(), predictions["trade_date"].max()
    target_y = pl.scan_parquet(target).select(LABLE_COL + ["trade_date", "stock_code"]).filter(
        pl.col("trade_date").is_between(start_time, end_time)
    ).collect()
    df = predictions.join(target_y, on=["trade_date", "stock_code"], how="left")
    ppy = 252 / hold_days
    ic = daily_rank_ic(df, pred_col="score", target_col=target_col, date_col="trade_date")
    summary = ic_summary(ic, periods_per_year=ppy)
    portfolio = buffer_eval(df, k, trend_window=trend_window, trend_low=trend_low,
                            trend_exit=trend_exit,
                            rebuy_return=rebuy_return,
                            trend_min_days=trend_min_days,
                            weight_path=weight_path)
    return {
        "n_rows": len(df),
        "n_dates": df["trade_date"].n_unique(),
        "summary": summary,
        "portfolio config": {
            "scheme": f"buffer {BUFFER_HIGH:.2f}/{BUFFER_LOW:.2f}",
            "rebalance": "daily",
            "top_k": k,
            "size_band": [SIZE_LO, SIZE_HI],
            "size_panel": str(SIZE_PANEL),
            "cost_rate": COST_RATE,
            "trend": ({"window": trend_window, "low": trend_low,
                       "exit": trend_exit} if trend_window else None),
            "rebuy_return": rebuy_return,
            "trend_min_days": trend_min_days,
        },
        "portfolio days": portfolio["periods"],
        "portfolio turnover per day": portfolio["turnover_per_day"],
        "portfolio position mean": portfolio["position_mean"],
        "portfolio invested mean": portfolio["invested_mean"],
        "portfolio holdings": {"mean": portfolio["holdings_mean"],
                               "min": portfolio["holdings_min"],
                               "max": portfolio["holdings_max"]},
        "portfolio gross return": portfolio["gross"],
        "portfolio net return": portfolio["net"],
        "portfolio benchmark return": portfolio["benchmark"],
        "portfolio excess annual": portfolio["excess_annual"],
        "portfolio net excess return": portfolio["excess_annual"],
        "portfolio excess overlay": portfolio["excess_overlay"],
        "portfolio information ratio": portfolio["information_ratio"],
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True, type=Path,
                    help="Parquet with (trade_date, stock_code, score) columns")
    ap.add_argument("--target", default=None, type=Path, required=True)
    ap.add_argument("--target-col", default=None, type=str)
    ap.add_argument("--hold-days", default=10, type=int, choices=[3, 5, 10, 15, 20])
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--rebuy-return", type=float, default=0.0,
                    help="降仓后市场单日涨幅超过该值即恢复满仓，0 表示关闭")
    ap.add_argument("--trend-min-days", type=int, default=0,
                    help="趋势信号至少需要的交易日数，0 表示允许部分窗口")
    ap.add_argument("--out", type=Path, default=None,
                    help="Optional JSON output of the metric blocks")
    ap.add_argument("--weights-out", type=Path, default=None,
                    help="组合权重 pickle 写出路径")
    args = ap.parse_args(argv)

    predictions = pl.read_parquet(args.predictions)
    out = evaluate(predictions, args.target, args.target_col, args.hold_days,
                   args.top_k, rebuy_return=args.rebuy_return,
                   trend_min_days=args.trend_min_days,
                   weight_path=args.weights_out)
    print(json.dumps(out, indent=2, default=str))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, default=str))
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
