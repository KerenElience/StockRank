"""【legacy】独立额外基本面库的 raw Rank IC。

独立额外库已并入主面板：``fund_*`` 质量因子已注册到 ``FUND79_REGISTRY``，
随 ``build_feature_panel`` 构建并进入 clean panel。本脚本仅用于对旧
``data/factors/fundamental_extra_by_year`` 产物做对照，不再更新。

读取 ``data/factors/fundamental_extra_by_year``，对每个 ``fund_*`` 因子按日
计算 ``corr(rank(factor), rank(gaussian_rank10))``，输出：

  runs/fundamental_extra_daily_ic.parquet   日度 IC 长表
  runs/fundamental_extra_ic_summary.csv     按因子汇总（均值/ICIR/HAC t/胜率）

用法：
  e:/code/venv/Scripts/python.exe scripts/factor/fundamental_extra_ic.py
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common.metrics import summarize_ic_by_factor
from scripts.common.panel import factor_columns, load_target_frame, year_files
from scripts.common.schema import KEY_COL

logger = logging.getLogger("fundamental_extra_ic")

KEY = KEY_COL


def daily_ic(panel: Path, target: Path, start_year: int, end_year: int,
             min_stocks: int) -> pl.DataFrame:
    tgt = load_target_frame(target, start_year, end_year, ["gaussian_rank10"])
    parts: list[pl.DataFrame] = []
    first = factor_columns(panel, start_year, ("fund_",))
    if not first:
        raise FileNotFoundError(f"额外因子库缺少 year={start_year} 或 fund_* 列")
    factors = first
    logger.info("额外基本面因子 %d 个", len(factors))
    for year in range(start_year, end_year + 1):
        files = year_files(panel, year)
        if not files:
            logger.warning("跳过缺失年份 %d", year)
            continue
        ty = tgt.filter(pl.col("trade_date").dt.year() == year)
        df = (pl.scan_parquet(files).select(KEY + factors).collect()
              .join(ty, on=KEY, how="inner"))
        aggs = [pl.len().alias("__n")] + [
            pl.corr(pl.col(f).rank(), pl.col("gaussian_rank10").rank())
            .alias(f) for f in factors
        ]
        d = df.group_by("trade_date").agg(aggs).filter(
            pl.col("__n") >= min_stocks).drop("__n")
        long = (d.unpivot(index="trade_date", variable_name="factor",
                          value_name="ic")
                .with_columns(pl.lit(year, dtype=pl.Int16).alias("year")))
        parts.append(long)
        logger.info("year=%d 完成", year)
    if not parts:
        raise RuntimeError("没有产出任何日度 IC")
    return pl.concat(parts).sort(["factor", "trade_date"])


def summarize(daily: pl.DataFrame, lags: int) -> pl.DataFrame:
    """按因子汇总日度 IC，按 |IC| 降序。"""
    out = summarize_ic_by_factor(daily, value_col="ic", factor_col="factor",
                                 date_col="trade_date", lags=lags)
    return out.with_columns(pl.col("ic_mean").abs().alias("abs_ic")).sort(
        "abs_ic", descending=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="额外基本面因子 raw IC")
    ap.add_argument("--panel",
                    default=ROOT / "data/factors/fundamental_extra_by_year",
                    type=Path)
    ap.add_argument("--target", default=ROOT / "data/target_y_neutralized.parquet",
                    type=Path)
    ap.add_argument("--start-year", default=2019, type=int)
    ap.add_argument("--end-year", default=2026, type=int)
    ap.add_argument("--min-stocks", default=300, type=int)
    ap.add_argument("--hac-lags", default=20, type=int)
    ap.add_argument("--out", default=ROOT / "runs/fundamental_extra_ic_summary.csv",
                    type=Path)
    ap.add_argument("--daily-out",
                    default=ROOT / "runs/fundamental_extra_daily_ic.parquet",
                    type=Path)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        force=True)
    args = parse_args(argv)
    daily = daily_ic(args.panel, args.target, args.start_year, args.end_year,
                     args.min_stocks)
    args.daily_out.parent.mkdir(parents=True, exist_ok=True)
    daily.write_parquet(args.daily_out, compression="zstd",
                        compression_level=5)
    summary = summarize(daily, args.hac_lags)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.write_csv(args.out)
    logger.info("日度 IC -> %s | %d 行", args.daily_out, daily.height)
    logger.info("汇总 -> %s | %d 个因子", args.out, summary.height)
    with pl.Config(tbl_rows=30, fmt_str_lengths=40):
        print(summary.head(30))
    return 0


if __name__ == "__main__":
    sys.exit(main())
