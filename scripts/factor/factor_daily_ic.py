# -*- coding: utf-8 -*-
"""面板因子的日度 IC / 暴露序列（alpha / gtja / fund）。

对 cleanpanel 的每个 alpha*/gtja*/fund_* 因子，按交易日计算

    corr(rank(factor), rank(target))        # 默认 --ic-mode rank

target 为横截面风格列 STYLES（换手、成交额波动、自由流通股本变动）以及
标签 y_excess_10 / ret_10。mkt_* 为市场级时序列，截面内恒为常数，无法
计算截面相关，不纳入 STYLES。Rank 模式两端都按日 rank，得到
Spearman/Rank IC；`--ic-mode pearson` 时两端都不 rank。`pl.corr` 对空值做
pairwise 删除。输出长表：

    trade_date, year, factor, target, value

另写一个按因子的汇总 CSV（日度 IC 均值、ICIR、HAC t、胜率、年度符号
一致性、平均风格暴露强度）。日度 IC 序列存在重叠（10 日标签），t 值用
Newey-West，lag 默认 20。

同时输出 ``style_daily_corr.parquet``（每日 y/风格、风格/风格相关），
汇总里用 (len(STYLES)+2) 阶相关矩阵的偏相关计算 **风格调整后 IC**（把因子
对 STYLES 各风格做截面线性投影后的残差 IC），作为“扣掉风格后还剩多少”
的指标。Rank 模式下 style_daily_corr 也按日 rank，保证矩阵与因子-target
口径一致。偏相关用 pairwise 相关近似，缺失较多时会有偏差。

用法：
  e:/code/venv/Scripts/python.exe scripts/factor/factor_daily_ic.py
  e:/code/venv/Scripts/python.exe scripts/factor/factor_daily_ic.py \
      --start-year 2015 --end-year 2025 --out runs/factor_daily_ic.parquet
"""
from __future__ import annotations

import argparse
import logging
import sys
import itertools as itr
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common.metrics import summarize_ic_by_factor, hac_t
from scripts.common.panel import (factor_columns, load_target_frame,
                                year_files)
from scripts.common.paths import CLEAN_PANEL
from scripts.common.schema import KEY_COL

logger = logging.getLogger("factor_daily_ic")

KEY = KEY_COL
STYLES = ["turnover_free", "turnover_free_ma20", "amt_cv_20",
          "free_float_share_chg_20"]
LABELS = ["y_excess_10", "ret_10"]
TARGETS = STYLES + LABELS


def daily_ic(panel: Path, target: Path, start_year: int, end_year: int,
             batch_cols: int, min_stocks: int,
             ic_mode: str = "rank") -> tuple[pl.DataFrame, pl.DataFrame]:
    if not year_files(panel, start_year):
        raise FileNotFoundError(f"clean panel 缺少 year={start_year}")
    factors = factor_columns(panel, start_year, ("alpha", "gtja", "fund_"))
    logger.info("面板因子 %d 个 | 年份 %d~%d", len(factors), start_year, end_year)
    tgt = load_target_frame(target, start_year, end_year, LABELS)
    logger.info("标签 %d 行 | %s ~ %s", tgt.height,
                tgt["trade_date"].min(), tgt["trade_date"].max())

    parts: list[pl.DataFrame] = []
    style_parts: list[pl.DataFrame] = []
    for year in range(start_year, end_year + 1):
        files = year_files(panel, year)
        if not files:
            logger.warning("跳过缺失年份 %d", year)
            continue
        ty = tgt.filter(pl.col("trade_date").dt.year() == year)
        # 每日的风格/标签相关：偏相关公式里与因子无关的那几项。
        base = (pl.scan_parquet(files).select(KEY + STYLES).collect()
                .join(ty, on=KEY, how="inner")
                )
        style_cols = ["y_excess_10"] + STYLES
        if ic_mode == "rank":
            base = base.with_columns([
                pl.col(c).rank().over("trade_date").alias(f"__r_{c}")
                for c in style_cols])
            style_cols = [f"__r_{c}" for c in style_cols]
        y_col = style_cols[0]
        s_cols = style_cols[1:]
        y_exprs = [pl.corr(pl.col(y_col), pl.col(s)).alias(f"y_{n}")
                   for n, s in enumerate(s_cols)]
        cross_exprs = [pl.corr(pl.col(a), pl.col(b)).alias(f"self_cross{n}")
                       for n, (a, b) in enumerate(itr.combinations(s_cols, 2))]
        style_parts.append(
            base.group_by("trade_date").agg(y_exprs + cross_exprs)
            .with_columns(pl.lit(year, dtype=pl.Int16).alias("year")))
        for batch in itr.batched(factors, batch_cols):
            batch = list(batch)
            df = (pl.scan_parquet(files)
                  .select(KEY + STYLES + batch)
                  .collect()
                  .join(ty, on=KEY, how="inner")
                  )
            if df.is_empty():
                continue
            if ic_mode == "rank":
                # 因子与 target 都按日 rank 一次，各 target 复用。
                ranked = df.with_columns([
                    pl.col(c).rank().over("trade_date").alias(f"__r_{c}")
                    for c in batch + TARGETS
                ])
                aggs = [pl.len().alias("__n")] + [
                    pl.corr(pl.col(f"__r_{f}"), pl.col(f"__r_{t}"))
                    .alias(f"{f}__{t}")
                    for f in batch for t in TARGETS
                ]
            else:
                ranked = df
                aggs = [pl.len().alias("__n")] + [
                    pl.corr(pl.col(f), pl.col(t)).alias(f"{f}__{t}")
                    for f in batch for t in TARGETS
                ]
            daily = (ranked.group_by("trade_date").agg(aggs)
                     .filter(pl.col("__n") >= min_stocks)
                     .drop("__n"))
            long = (daily.unpivot(index="trade_date", variable_name="pair",
                                  value_name="value")
                    .with_columns(
                        pl.col("pair").str.split("__").list.get(0).alias("factor"),
                        pl.col("pair").str.split("__").list.get(1).alias("target"),
                        pl.lit(year, dtype=pl.Int16).alias("year"))
                    .drop("pair"))
            parts.append(long)
        logger.info("year=%d 完成", year)

    if not parts:
        raise RuntimeError("没有产出任何日度 IC")
    daily = pl.concat(parts).sort(["factor", "target", "trade_date"])
    style = (pl.concat(style_parts).sort("trade_date")
             if style_parts else pl.DataFrame())
    return daily, style


def summarize(daily: pl.DataFrame, style_daily: pl.DataFrame,
              lags: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """按因子汇总：原始 IC + 风格调整后的偏相关 IC。

    偏相关做法：每个交易日构造 [rank(factor), y, *STYLES] 的相关矩阵
    （因子-y、因子-风格来自日度序列，y-风格和风格-风格来自 style_daily），
    求逆后取 -inv[0,1]/sqrt(inv[0,0]*inv[1,1])。在线性投影下等价于因子对
    各风格做截面回归后的残差 IC；pairwise 相关在缺失较多时是近似。
    """
    ic = daily.filter(pl.col("target") == "y_excess_10")
    expo = daily.filter(pl.col("target").is_in(STYLES))
    base = summarize_ic_by_factor(
        ic, value_col="value", factor_col="factor",
        date_col="trade_date", lags=lags, include_year_mean=True)

    # 平均风格暴露强度
    style = (expo.group_by(["factor", "target"]).agg(
        pl.col("value").abs().mean().alias("abs_mean"))
        .pivot(index="factor", on="target", values="abs_mean")
        .rename({i: f"{i}_abs" for i in STYLES}))

    # 风格调整后的偏相关 IC
    style_daily_cols = (["trade_date"]
                        + [f"y_{i}" for i in range(len(STYLES))]
                        + [f"self_cross{n}"
                           for n in range(len(list(itr.combinations(STYLES, 2))))])
    wide = (daily.filter(pl.col("target").is_in(["y_excess_10"] + STYLES))
            .pivot(index=["factor", "trade_date"], on="target", values="value")
            .join(style_daily.select(style_daily_cols),
                  on="trade_date", how="left"))
    rows = []
    partial_parts: list[pl.DataFrame] = []
    need = style_daily_cols[1:]
    corr_cols = ["y_excess_10"] + STYLES + need
    dim = len(STYLES) + 2
    for (factor,), g in wide.group_by(["factor"], maintain_order=True):
        values = g.select(corr_cols).to_numpy()
        g = g.filter(pl.Series(np.isfinite(values).all(axis=1)))
        n = len(g)
        if n < 10:
            rows.append((factor, float("nan"), float("nan"), float("nan"), n))
            continue

        R = np.broadcast_to(np.eye(dim), (n, dim, dim)).copy()
        mat_pairs = (
            [("y_excess_10", 0, 1)]
            + [(s, 0, 2 + i) for i, s in enumerate(STYLES)]
            + [(f"y_{i}", 1, 2 + i) for i in range(len(STYLES))]
            + [(f"self_cross{k}", 2 + i, 2 + j)
               for k, (i, j) in enumerate(
                   itr.combinations(range(len(STYLES)), 2))])
        for col, row, idx in mat_pairs:
            r = g[col].to_numpy().astype(np.float64)
            R[:, row, idx] = r
            R[:, idx, row] = r
        inv = np.linalg.pinv(R)
        denom = np.sqrt(np.clip(inv[:, 0, 0] * inv[:, 1, 1], 1e-12, None))
        raw_p = np.clip(-inv[:, 0, 1] / denom, -1.0, 1.0)
        ok = np.isfinite(raw_p)
        if ok.any():
            partial_parts.append(
                g.select("trade_date").with_columns(
                    pl.lit(factor).alias("factor"),
                    pl.Series("p_ic", raw_p))
                .filter(pl.col("p_ic").is_finite()))
        p = raw_p[ok]
        rows.append((factor,
                     float(p.mean()) if p.size else float("nan"),
                     float(p.std(ddof=1)) if p.size > 1 else float("nan"),
                     hac_t(p, lags), n))
    partial = pl.DataFrame(
        rows, schema=["factor", "p_ic_mean", "p_ic_std", "p_t_hac", "p_n_days"],
        orient="row")

    out = (base.join(style, on="factor", how="left")
           .join(partial, on="factor", how="left"))
    out = out.with_columns(
        (pl.col("ic_mean") / pl.col("ic_std")
         * pl.col("n_days").cast(pl.Float64).sqrt()).alias("t_simple"),
        (pl.col("ic_mean").abs() * 100).round(3).alias("ic_abs_pct"),
        (pl.col("p_ic_mean") / pl.col("p_ic_std")).alias("p_icir"),
    )
    summary = out.sort("factor")
    partial_long = (pl.concat(partial_parts)
                    if partial_parts else pl.DataFrame())
    return summary, partial_long


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="纯量价因子日度 IC 序列")
    ap.add_argument("--panel", default=CLEAN_PANEL, type=Path,
                    help="clean panel 目录（默认 conf.json 的 rankz_factor_panel）")
    ap.add_argument("--target", default=ROOT / "data/target_y_neutralized.parquet",
                    type=Path, help="标签 parquet")
    ap.add_argument("--out", default=ROOT / "runs/factor_daily_ic.parquet",
                    type=Path, help="日度 IC 长表")
    ap.add_argument("--summary", default=ROOT / "runs/factor_daily_ic_summary.csv",
                    type=Path, help="按因子汇总 CSV")
    ap.add_argument("--style-corr",
                    default=ROOT / "runs/style_daily_corr.parquet", type=Path,
                    help="每日 y/风格、风格/风格相关（偏相关用）")
    ap.add_argument("--partial",
                    default=ROOT / "runs/factor_daily_partial_ic.parquet",
                    type=Path, help="风格调整后的日度偏相关 IC 长表")
    ap.add_argument("--start-year", default=2014, type=int)
    ap.add_argument("--end-year", default=2019, type=int)
    ap.add_argument("--batch-cols", default=20, type=int,
                    help="每批计算的因子列数")
    ap.add_argument("--min-stocks", default=300, type=int,
                    help="单日有效股票数下限")
    ap.add_argument("--hac-lags", default=20, type=int)
    ap.add_argument("--ic-mode", choices=("rank", "pearson"), default="rank",
                    help="rank=因子与 target 都按日 rank（Rank IC，默认）；"
                         "pearson=都不 rank")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        force=True)
    args = parse_args(argv)
    logger.info("IC 口径: %s", args.ic_mode)
    daily, style_daily = daily_ic(args.panel, args.target, args.start_year,
                                  args.end_year, args.batch_cols,
                                  args.min_stocks, args.ic_mode)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    daily.write_parquet(args.out, compression="zstd", compression_level=5)
    logger.info("日度 IC 已写出 %s | %d 行", args.out, daily.height)
    args.style_corr.parent.mkdir(parents=True, exist_ok=True)
    style_daily.write_parquet(args.style_corr, compression="zstd",
                              compression_level=5)
    logger.info("风格日度相关已写出 %s | %d 行", args.style_corr,
                style_daily.height)
    summary, partial = summarize(daily, style_daily, args.hac_lags)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_csv(args.summary)
    logger.info("汇总已写出 %s | %d 个因子", args.summary, summary.height)
    args.partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_parquet(args.partial, compression="zstd",
                          compression_level=5)
    logger.info("偏相关 IC 已写出 %s | %d 行", args.partial, partial.height)
    return 0


if __name__ == "__main__":
    sys.exit(main())
