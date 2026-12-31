"""缓冲调仓参数对比：缓冲阈值、持仓数、多来源分数融合。"""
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

from scripts.common.panel import rank_pct  # noqa: E402
from scripts.common.paths import STATUS_DB  # noqa: E402
from scripts.common.schema import KEY_COL  # noqa: E402
from scripts.portfolio.backtest import (COST_COMMISION_RATE,  # noqa: E402
                                        SIZE_Q_HI, SIZE_Q_LO, Backtester,
                                        BufferScheme, Market, ReturnLoader,
                                        UniverseFilter, build_market,
                                        yearly_stats)

logger = logging.getLogger(__name__)

BUFFER_GRID = [(0.95, 0.85), (0.90, 0.80), (0.90, 0.75), (0.85, 0.75)]
TOP_K_GRID = (30, 50)


def load_scores(paths: list[Path]) -> pl.DataFrame:
    frames = []
    for path in paths:
        frame = pl.read_parquet(path).select(KEY_COL + ["score"])
        frames.append(rank_pct(frame))
    stacked = pl.concat(frames)
    return stacked.group_by(KEY_COL).agg(
        pl.col("rank_pct").mean().alias("score"))


def build_variants(market: Market, args) -> list[tuple[str, object]]:
    size_filter = UniverseFilter(
        size_q_lo=args.size_q_lo, size_q_hi=args.size_q_hi,
        min_ff_cap_yi=args.min_ff_cap_yi, min_adv_yi=args.min_adv_yi,
        exclude_st=args.exclude_st)
    return [
        (f"buf{high:.2f}/{low:.2f} t{top_k}",
         BufferScheme(market, top_k, high, low, size_filter=size_filter))
        for top_k in TOP_K_GRID for high, low in BUFFER_GRID
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True, nargs="+", type=Path)
    ap.add_argument("--start", default=dt.date(2019, 1, 1), type=dt.date.fromisoformat)
    ap.add_argument("--end", default=dt.date(2025, 12, 31), type=dt.date.fromisoformat)
    ap.add_argument("--commission-rate", default=COST_COMMISION_RATE, type=float)
    ap.add_argument("--size-q-lo", default=SIZE_Q_LO, type=float,
                    help="每日 log 自由流通市值下分位（0~1，0 表示不设下界）")
    ap.add_argument("--size-q-hi", default=SIZE_Q_HI, type=float,
                    help="每日 log 自由流通市值上分位（0~1，1 表示不设上界）")
    ap.add_argument("--min-ff-cap-yi", default=None, type=float,
                    help="最低自由流通市值（亿元）")
    ap.add_argument("--min-adv-yi", default=None, type=float,
                    help="最低 20 日平均成交额（亿元）")
    ap.add_argument("--include-st", action="store_false", dest="exclude_st",
                    default=True, help="允许新买入 ST 股票（默认排除）")
    ap.add_argument("--out", default=None, type=Path)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        force=True)
    args = parse_args(argv)

    rets = ReturnLoader(args.start, args.end, status_db=STATUS_DB).frame()
    scores = load_scores(args.predictions)
    market = build_market(scores, rets)
    logger.info("矩阵 %d 日 × %d 只，信号源 %d 个",
                len(market.dates), len(market.codes), len(args.predictions))

    rows = {}
    for name, scheme in build_variants(market, args):
        backtest = Backtester(market, scheme,
                              commission_rate=args.commission_rate)
        frame = backtest.run(args.start, args.end)
        rows[name] = {**backtest.summarize(frame),
                      "by_year": yearly_stats(frame)}
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            frame.write_parquet(args.out / f"periods_{name.replace('/', '_')}.parquet")

    print("%-16s %10s %10s %10s %8s %8s %9s %8s %7s"
          % ("variant", "gross_ann", "net_ann", "excess_ann", "ex_IR", "sharpe",
             "maxDD", "turn", "hold"))
    for name, m in rows.items():
        print("%-16s %9.2f%% %9.2f%% %9.2f%% %8.3f %8.3f %8.2f%% %8.3f %7.1f"
              % (name, 100 * m["gross"]["annual return"], 100 * m["net"]["annual return"],
                 100 * m["excess_annual"], m["information_ratio"],
                 m["net"]["sharpe"], 100 * m["net"]["Maximum drawdown"],
                 m["turnover_per_day"], m["holdings_mean"]))

    if args.out:
        (args.out / "summary.json").write_text(
            json.dumps(rows, indent=2, default=str), encoding="utf-8")
        logger.info("结果写入 %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
