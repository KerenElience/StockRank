# -*- coding: utf-8 -*-
"""面板因子的日度 IC / 暴露序列（alpha / gtja / fund）。

对 cleanpanel 的每个 alpha*/gtja*/fund_* 因子，按交易日计算

    corr(rank(factor), rank(target))        # 默认 --ic-mode rank

target 为 turnover_free_ma20 / amt_cv_20 / free_float_size / y_excess_10 /
ret_10。其中 ``free_float_size = log(close × free_float_share)`` 直接从
股票库读取：clean panel 已把市值投影掉，不能再作为风格列。Rank 模式两端
都按日 rank，得到 Spearman/Rank IC；`--ic-mode pearson` 时两端都不 rank。
`pl.corr` 对空值做 pairwise 删除。输出长表：

    trade_date, year, factor, target, value

另写一个按因子的汇总 CSV（日度 IC 均值、ICIR、HAC t、胜率、年度符号
一致性、平均风格暴露）。日度 IC 序列存在重叠（10 日标签），t 值用
Newey-West，lag 默认 20。

同时输出 ``style_daily_corr.parquet``（每日 y/风格、风格/风格相关），
汇总里用 5x5 相关矩阵的偏相关计算 **风格调整后 IC**（把因子对
turnover/amt_cv/free_float_size 做截面线性投影后的残差 IC），作为“扣掉
风格后还剩多少”的指标。Rank 模式下 style_daily_corr 也按日 rank，保证
5x5 矩阵与因子-target 口径一致。偏相关用 pairwise 相关近似，缺失较多时
会有偏差。

用法：
  e:/code/venv/Scripts/python.exe scripts/factor/factor_daily_ic.py
  e:/code/venv/Scripts/python.exe scripts/factor/factor_daily_ic.py \
      --start-year 2015 --end-year 2025 --out runs/factor_daily_ic.parquet
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common.metrics import summarize_ic_by_factor
from scripts.common.panel import (factor_columns, load_target_frame,
                                year_files)
from scripts.common.paths import CLEAN_PANEL, ORIGIN_DB
from scripts.common.schema import KEY_COL

logger = logging.getLogger("factor_daily_ic")

KEY = KEY_COL
STYLES = ["turnover_free_ma20", "amt_cv_20"]
SIZE = "free_float_size"
LABELS = ["y_excess_10", "ret_10"]
TARGETS = STYLES + [SIZE] + LABELS


def _chunks(items: list[str], size: int):
    for i in range(0, len(items), size):
        yield items[i: i + size]


def load_size(start_year: int, end_year: int) -> pl.DataFrame:
    """从股票库读取 log(自由流通市值)，作为风格控制列与暴露目标。

    clean panel 的市值已被中性化投影掉，不能再用作风格列，因此回到
    ``stock_daily`` 取 ``close × free_float_share`` 的对数。
    """
    con = duckdb.connect(ORIGIN_DB, read_only=True)
    try:
        frame = con.execute(
            "SELECT stock_code, date AS trade_date,"
            " log(close * NULLIF(free_float_share, 0)) AS free_float_size"
            " FROM stock_daily"
            " WHERE EXTRACT(year FROM date) BETWEEN ? AND ?",
            [start_year, end_year]).pl()
    finally:
        con.close()
    return frame.filter(pl.col(SIZE).is_not_null())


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

    def _corr(a: str, b: str) -> pl.Expr:
        """按 ic_mode 生成相关表达式；rank 模式要求两端都 rank。"""
        if ic_mode == "rank":
            return pl.corr(pl.col(a).rank(), pl.col(b).rank())
        return pl.corr(pl.col(a), pl.col(b))

    parts: list[pl.DataFrame] = []
    style_parts: list[pl.DataFrame] = []
    size = load_size(start_year, end_year)
    for year in range(start_year, end_year + 1):
        files = year_files(panel, year)
        if not files:
            logger.warning("跳过缺失年份 %d", year)
            continue
        ty = tgt.filter(pl.col("trade_date").dt.year() == year)
        # 每日的风格/标签相关：偏相关公式里与因子无关的那几项。
        base = (pl.scan_parquet(files).select(KEY + STYLES).collect()
                .join(ty, on=KEY, how="inner")
                .join(size, on=KEY, how="inner"))
        style_parts.append(
            base.group_by("trade_date").agg([
                _corr("y_excess_10", "turnover_free_ma20").alias("y_t"),
                _corr("y_excess_10", "amt_cv_20").alias("y_a"),
                _corr("y_excess_10", SIZE).alias("y_f"),
                _corr("turnover_free_ma20", "amt_cv_20").alias("t_a"),
                _corr("turnover_free_ma20", SIZE).alias("t_f"),
                _corr("amt_cv_20", SIZE).alias("a_f"),
            ]).with_columns(pl.lit(year, dtype=pl.Int16).alias("year")))
        for batch in _chunks(factors, batch_cols):
            df = (pl.scan_parquet(files)
                  .select(KEY + STYLES + batch)
                  .collect()
                  .join(ty, on=KEY, how="inner")
                  .join(size, on=KEY, how="inner"))
            if df.is_empty():
                continue
            if ic_mode == "rank":
                # 因子与 target 都按日 rank 一次，5 个 target 复用。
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

    偏相关做法：每个交易日构造 [rank(factor), y, turnover, amt_cv,
    free_float_size] 的 5x5 相关矩阵（因子-风格、因子-y 来自日度序列，
    y-风格和风格-风格
    来自 style_daily），求逆后取 -inv[0,1]/sqrt(inv[0,0]*inv[1,1])。
    在线性投影下等价于因子对三个风格做截面回归后的残差 IC；pairwise
    相关在缺失较多时是近似。
    """
    ic = daily.filter(pl.col("target") == "y_excess_10")
    expo = daily.filter(pl.col("target").is_in(STYLES + [SIZE]))
    base = summarize_ic_by_factor(
        ic, value_col="value", factor_col="factor",
        date_col="trade_date", lags=lags, include_year_mean=True)

    # 平均风格暴露（原始方向）
    style = (expo.group_by(["factor", "target"]).agg(
        pl.col("value").abs().mean().alias("abs_mean"))
        .pivot(index="factor", on="target", values="abs_mean")
        .rename({"turnover_free_ma20": "turn_abs", "amt_cv_20": "amt_abs",
                 SIZE: "mv_abs"}))

    # 风格调整后的偏相关 IC
    wide = (daily.filter(pl.col("target").is_in(["y_excess_10"] + STYLES + [SIZE]))
            .pivot(index=["factor", "trade_date"], on="target", values="value")
            .join(style_daily.select(
                "trade_date", "y_t", "y_a", "y_f", "t_a", "t_f", "a_f"),
                on="trade_date", how="left"))
    rows = []
    partial_parts: list[pl.DataFrame] = []
    need = ["y_excess_10", "turnover_free_ma20", "amt_cv_20", SIZE,
            "y_t", "y_a", "y_f", "t_a", "t_f", "a_f"]
    for (factor,), g in wide.group_by(["factor"], maintain_order=True):
        g = g.drop_nulls(need)
        n = len(g)
        if n < 10:
            rows.append((factor, float("nan"), float("nan"), float("nan"), n))
            continue
        icv = g["y_excess_10"].to_numpy()
        ft = g["turnover_free_ma20"].to_numpy()
        fa = g["amt_cv_20"].to_numpy()
        fm = g[SIZE].to_numpy()
        yt = g["y_t"].to_numpy()
        ya = g["y_a"].to_numpy()
        yf = g["y_f"].to_numpy()
        ta = g["t_a"].to_numpy()
        tf = g["t_f"].to_numpy()
        af = g["a_f"].to_numpy()
        R = np.ones((n, 5, 5))
        R[:, 0, 1] = R[:, 1, 0] = icv
        R[:, 0, 2] = R[:, 2, 0] = ft
        R[:, 0, 3] = R[:, 3, 0] = fa
        R[:, 0, 4] = R[:, 4, 0] = fm
        R[:, 1, 2] = R[:, 2, 1] = yt
        R[:, 1, 3] = R[:, 3, 1] = ya
        R[:, 1, 4] = R[:, 4, 1] = yf
        R[:, 2, 3] = R[:, 3, 2] = ta
        R[:, 2, 4] = R[:, 4, 2] = tf
        R[:, 3, 4] = R[:, 4, 3] = af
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
    ap.add_argument("--start-year", default=2015, type=int)
    ap.add_argument("--end-year", default=2025, type=int)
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
    summary.write_csv(args.summary)
    logger.info("汇总已写出 %s | %d 个因子", args.summary, summary.height)
    args.partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_parquet(args.partial, compression="zstd",
                          compression_level=5)
    logger.info("偏相关 IC 已写出 %s | %d 行", args.partial, partial.height)
    return 0


if __name__ == "__main__":
    sys.exit(main())
