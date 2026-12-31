"""信号评估：IC 指标块与滚动训练评估入口。

组合绩效由 :mod:`scripts.portfolio.backtest` 提供，默认使用缓冲调仓与每日市值分位/
绝对市值/ADV 过滤。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common.metrics import daily_rank_ic, ic_summary  # noqa: E402
from scripts.common.windows import HOLD_DAYS  # noqa: E402
from scripts.portfolio.backtest import (BUFFER_HIGH, BUFFER_LOW,  # noqa: E402
                                        COST_COMMISION_RATE, COST_IMPACT_CAP,
                                        COST_IMPACT_COEF, COST_SLIPPAGE_RATE,
                                        DEFAULT_CAPITAL, LOT_SIZE, SIZE_Q_HI,
                                        SIZE_Q_LO, buffer_eval)

logger = logging.getLogger(__name__)

LABLE_COL = [f"{prefix}{d}" for prefix in
             ("ret_", "y_excess_", "gaussian_rank") for d in HOLD_DAYS]


def evaluate(
    predictions: pl.DataFrame,
    target: Path,
    target_col: str,
    hold_days: int,
    k: int = 50,
    size_q_lo: float | None = SIZE_Q_LO,
    size_q_hi: float | None = SIZE_Q_HI,
    min_ff_cap_yi: float | None = None,
    min_adv_yi: float | None = None,
    trend_window: int = 20,
    trend_low: float = 0.5,
    trend_exit: float | None = -0.02,
    rebuy_return: float = 0.0,
    trend_min_days: int = 0,
    weight_path: Path | None = None,
    commission_rate: float = COST_COMMISION_RATE,
    slippage_rate: float = COST_SLIPPAGE_RATE,
    impact_coef: float = COST_IMPACT_COEF,
    max_impact_rate: float = COST_IMPACT_CAP,
    lot_size: int = LOT_SIZE,
    capital: float = DEFAULT_CAPITAL,
    exclude_st: bool = True,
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
    portfolio = buffer_eval(df, k, size_q_lo=size_q_lo, size_q_hi=size_q_hi,
                            min_ff_cap_yi=min_ff_cap_yi, min_adv_yi=min_adv_yi,
                            trend_window=trend_window, trend_low=trend_low,
                            trend_exit=trend_exit,
                            rebuy_return=rebuy_return,
                            trend_min_days=trend_min_days,
                            weight_path=weight_path,
                            commission_rate=commission_rate,
                            slippage_rate=slippage_rate,
                            impact_coef=impact_coef,
                            max_impact_rate=max_impact_rate,
                            lot_size=lot_size,
                            capital=capital,
                            exclude_st=exclude_st)
    return {
        "n_rows": len(df),
        "n_dates": df["trade_date"].n_unique(),
        "summary": summary,
        "portfolio config": {
            "scheme": f"buffer {BUFFER_HIGH:.2f}/{BUFFER_LOW:.2f}",
            "rebalance": "daily",
            "top_k": k,
            "size_filter": {
                "size_q_lo": size_q_lo,
                "size_q_hi": size_q_hi,
                "min_ff_cap_yi": min_ff_cap_yi,
                "min_adv_yi": min_adv_yi,
                "exclude_st": exclude_st,
            },
            "size_source": "stock_daily close*free_float_share, 每日 log 自由流通市值分位与绝对市值/ADV 过滤",
            "commission_rate": commission_rate,
            "slippage_rate": slippage_rate,
            "impact_coef": impact_coef,
            "max_impact_rate": max_impact_rate,
            "lot_size": lot_size,
            "capital": capital,
            "trend": ({"window": trend_window, "low": trend_low,
                       "exit": trend_exit} if trend_window else None),
            "rebuy_return": rebuy_return,
            "trend_min_days": trend_min_days,
        },
        "portfolio days": portfolio["periods"],
        "portfolio turnover per day": portfolio["turnover_per_day"],
        "portfolio cost annual": portfolio["cost_annual"],
        "portfolio slippage annual": portfolio["slippage_annual"],
        "portfolio impact annual": portfolio["impact_annual"],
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
    ap.add_argument("--hold-days", default=10, type=int, choices=list(HOLD_DAYS))
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--size-q-lo", type=float, default=SIZE_Q_LO,
                    help="每日 log 自由流通市值下分位（0~1，0 表示不设下界）")
    ap.add_argument("--size-q-hi", type=float, default=SIZE_Q_HI,
                    help="每日 log 自由流通市值上分位（0~1，1 表示不设上界）")
    ap.add_argument("--min-ff-cap-yi", type=float, default=None,
                    help="最低自由流通市值（亿元），与分位条件按 AND 叠加")
    ap.add_argument("--min-adv-yi", type=float, default=None,
                    help="最低 20 日平均成交额（亿元），与分位条件按 AND 叠加")
    ap.add_argument("--include-st", action="store_false", dest="exclude_st",
                    default=True,
                    help="允许新买入 ST 股票（默认排除）")
    ap.add_argument("--rebuy-return", type=float, default=0.0,
                    help="降仓后市场单日涨幅超过该值即恢复满仓，0 表示关闭")
    ap.add_argument("--trend-min-days", type=int, default=0,
                    help="趋势信号至少需要的交易日数，0 表示允许部分窗口")
    ap.add_argument("--out", type=Path, default=None,
                    help="Optional JSON output of the metric blocks")
    ap.add_argument("--weights-out", type=Path, default=None,
                    help="组合权重 pickle 写出路径")
    ap.add_argument("--commission-rate", type=float, default=COST_COMMISION_RATE,
                    help="佣金费率（双向）")
    ap.add_argument("--slippage-rate", type=float, default=COST_SLIPPAGE_RATE,
                    help="单边固定滑点率")
    ap.add_argument("--impact-coef", type=float, default=COST_IMPACT_COEF,
                    help="平方根冲击成本系数")
    ap.add_argument("--max-impact-rate", type=float, default=COST_IMPACT_CAP,
                    help="单笔冲击成本率上限")
    ap.add_argument("--lot-size", type=int, default=LOT_SIZE,
                    help="每手股数，0 表示关闭整手约束")
    ap.add_argument("--capital", type=float, default=DEFAULT_CAPITAL,
                    help="组合初始资金（元），用于整手约束与最低佣金")
    args = ap.parse_args(argv)

    predictions = pl.read_parquet(args.predictions)
    out = evaluate(predictions, args.target, args.target_col, args.hold_days,
                   args.top_k, size_q_lo=args.size_q_lo, size_q_hi=args.size_q_hi,
                   min_ff_cap_yi=args.min_ff_cap_yi, min_adv_yi=args.min_adv_yi,
                   rebuy_return=args.rebuy_return,
                   trend_min_days=args.trend_min_days,
                   weight_path=args.weights_out,
                   commission_rate=args.commission_rate,
                   slippage_rate=args.slippage_rate,
                   impact_coef=args.impact_coef,
                   max_impact_rate=args.max_impact_rate,
                   lot_size=args.lot_size,
                   capital=args.capital,
                   exclude_st=args.exclude_st)
    print(json.dumps(out, indent=2, default=str))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, default=str))
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
