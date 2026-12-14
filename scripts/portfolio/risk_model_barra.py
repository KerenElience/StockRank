"""Barra 风格风险模型命令行入口：建模、报告与组合归因。

模型实现见 :mod:`scripts.portfolio.barra_model`，数值内核见
:mod:`scripts.portfolio.barra_kernels`；本模块保留原有 CLI 并 re-export
常用类，外部 ``from scripts.portfolio.risk_model_barra import ...`` 不变。
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.portfolio.barra_model import (BarraRiskModel, MarketPanel,
                                           load_panel, load_weights)

logger = logging.getLogger("risk_model")


def report(model: BarraRiskModel, weights=None) -> None:
    """打印市场因子与风格因子统计、配置信息与偏差检验。

    weights 为可选的组合权重：``(N,)`` 作用于最后一个交易日，``(T, N)``
    按 panel 日期对齐；提供时额外打印该组合的暴露与收益归因。
    """
    summary = model.summary()
    print("\n市场横截面因子统计")
    print("%-16s %10s %10s %8s %8s %9s" %
          ("因子", "年化收益", "年化波动", "IR", "t值", "胜率"))
    market = summary["market"]
    print("%-16s %9.2f%% %9.2f%% %8.3f %8.2f %8.1f%%"
          % (market["factor"], 100 * market["ann_return"],
             100 * market["ann_vol"], market["ir"],
             market.get("t_stat_nw", market["t_stat"]),
             100 * market["win_rate"]))
    print("\n%-16s %10s %10s %8s %8s %9s" %
          ("风格因子", "年化收益", "年化波动", "IR", "t值(NW)", "胜率"))
    for row in summary["style"]:
        print("%-16s %9.2f%% %9.2f%% %8.3f %8.2f %8.1f%%"
              % (row["factor"], 100 * row["ann_return"], 100 * row["ann_vol"],
                 row["ir"], row.get("t_stat_nw", row["t_stat"]),
                 100 * row["win_rate"]))
    print("\n%-16s %10s %10s %8s %8s %9s" %
          ("行业因子", "年化收益", "年化波动", "IR", "t值(NW)", "胜率"))
    for row in summary.get("industry", []):
        print("%-16s %9.2f%% %9.2f%% %8.3f %8.2f %8.1f%%"
              % (row["factor"], 100 * row["ann_return"], 100 * row["ann_vol"],
                 row["ir"], row.get("t_stat_nw", row["t_stat"]),
                 100 * row["win_rate"]))

    coverage = summary.get("coverage_median")
    print("\n回归样本覆盖 中位 %s 只/日 | 截面 R2 均值 %.3f | 特异波动中位数 %.2f%%"
          % (coverage if coverage is not None else "N/A",
             summary["r2_mean"], 100 * summary["specific_vol_median"]))
    if summary["bias"]:
        print("偏差检验: 统计量 %.3f  中位 %.3f  10%%~90%% %.2f~%.2f  2倍内 %.1f%%"
              % (summary["bias"]["bias_statistic"], summary["bias"]["bias_median"],
                 summary["bias"]["bias_q10"], summary["bias"]["bias_q90"],
                 100 * summary["bias"]["bias_within_2x"]))
        print("逐年 实现/预测: " + "  ".join(
            "%d %.2f" % (y, v) for y, v in summary["bias"]["bias_by_year"].items()))
    if summary.get("ebit_ev_median") is not None:
        ic = summary.get("interest_coverage_median")
        print("EBIT/EV 中位 %.2f%% | 利息保障中位 %s"
              % (100 * summary["ebit_ev_median"],
                 "N/A" if ic is None else "%.2f" % ic))

    if weights is None:
        return
    exposure = model.portfolio_exposure(weights)
    attribution = model.portfolio_attribution(weights)
    print("\n组合风格暴露（按日均值）")
    if exposure.is_empty():
        print("  无有效持仓")
    else:
        mean = (exposure.group_by("style")
                .agg(pl.col("exposure").mean())
                .sort("style"))
        for name, value in mean.iter_rows():
            print("%-16s %9.3f" % (name, value))
    if attribution.is_empty():
        print("组合归因：无有效前瞻收益")
        return
    sums = attribution.select(
        pl.col("market").sum().alias("market"),
        pl.col("style").sum().alias("style"),
        pl.col("industry").sum().alias("industry"),
        pl.col("specific").sum().alias("specific"),
        pl.col("total").sum().alias("total"),
        pl.col("invested").mean().alias("invested"),
        pl.len().alias("days")).row(0, named=True)
    print("\n组合收益归因（累计简单收益，%d 日，平均有效权重 %.0f%%）"
          % (sums["days"], 100 * sums["invested"]))
    print("市场 %8.2f%% | 风格 %8.2f%% | 行业 %8.2f%% | 特异 %8.2f%% | 合计 %8.2f%%"
          % (100 * sums["market"], 100 * sums["style"],
             100 * sums["industry"], 100 * sums["specific"],
             100 * sums["total"]))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    ap = argparse.ArgumentParser(description="Barra 风格风险模型")
    ap.add_argument("--start", default="2018-01-01", type=str)
    ap.add_argument("--end", default="2025-12-31", type=str)
    ap.add_argument("--lookback-days", default=900, type=int,
                    help="日历日回看；CNE5 Momentum 需 504+21 个交易日，900 日约 600 交易日")
    ap.add_argument("--halflife", default=90, type=int,
                    help="因子协方差 EWMA 半衰期（CNE5 默认 90）")
    ap.add_argument("--out", default=None, type=Path)
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--max-weight", type=float, default=0.05,
                    help="最小方差组合的单票权重上限")
    ap.add_argument("--weights", default=None, type=Path,
                    help="pickle 组合权重：ndarray (N,)/(T,N)，或长表 "
                         "DataFrame(trade_date, stock_code, weight)")
    ap.add_argument("--financials", default=None, type=Path,
                    help="财务 PIT 面板（默认 conf.json 的 financial_pit_panel）")
    ap.add_argument("--risk-free", default=None, type=Path,
                    help="无风险利率面板（默认 conf.json 的 risk_free_panel）")
    ap.add_argument("--no-financials", action="store_true",
                    help="禁用财务面板，Growth 回退旧 ROE 代理、Leverage 置空")
    ap.add_argument("--no-risk-free", action="store_true",
                    help="禁用无风险利率，Beta 使用零利率")
    args = ap.parse_args(argv)

    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)
    frame = load_panel(start - dt.timedelta(days=args.lookback_days), end)
    panel = MarketPanel(frame, start)
    logger.info("面板 %d 日 × %d 只 | 建模 %d 日 | %s ~ %s",
                len(panel.dates), len(panel.codes), len(panel.build_rows),
                panel.dates[0], panel.dates[-1])

    model = BarraRiskModel(panel, halflife=args.halflife,
                           financials=args.financials,
                           risk_free=args.risk_free,
                           use_financials=not args.no_financials,
                           use_risk_free=not args.no_risk_free)
    model.load()
    model.build()
    logger.info("暴露矩阵 %s", model.exposure.shape)

    if args.optimize:
        model.optimizer = model.optimize(max_weight=args.max_weight)
        print("最小方差组合: %d 只持仓，年化波动 %.2f%%（等权 %.2f%%，降 %.1f%%）"
              % (model.optimizer["holdings"], 100 * model.optimizer["min_var_ann_vol"],
                 100 * model.optimizer["equal_weight_ann_vol"],
                 100 * model.optimizer["risk_reduction"]))
    weights = load_weights(args.weights) if args.weights else None
    report(model, weights)
    if args.out:
        model.save(args.out)
        logger.info("写入 %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
