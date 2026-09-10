#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 universe_mask/year=YYYY.parquet（按年分片的 in_universe 标记）

输入：data/ohlcv.duckdb 的 stock_daily 表（前复权日线，download.py 产出，
      已仅含沪深主板股票）
输出：data/p3_4070_long/universe_mask/year=YYYY.parquet
      schema: (trade_date: date, ts_code: str, in_universe: bool)
      —— 列名用 in_universe（下游 path1_train/path4_features/overnight_long_paths.sh
         的 SQL 均读取该列并过滤 `WHERE in_universe = true`）

判定：调用 src.aurumq_rl.data_loader._is_main_board（SH/SZ 主板正则），
      个股逐行判定；非主板股票 in_universe=False（当前数据源已仅主板，
      此步骤作为契约校验与兜底）。

用法（解释器必须为 venv）：
  e:/code/venv/Scripts/python.exe scripts/data/universe_mask.py
  e:/code/venv/Scripts/python.exe scripts/data/universe_mask.py --out-dir data/p3_4070_long/universe_mask
  e:/code/venv/Scripts/python.exe scripts/data/universe_mask.py --source panel   # 从因子面板读（需已构建）
  e:/code/venv/Scripts/python.exe scripts/data/universe_mask.py --date-from 2026-08-20   # 增量：只追加该日期之后的行

增量模式（--date-from，2026-09-01 追加）：
  只生成 date_from 之后的新行，按年份分片合并写回（幂等：已有 (trade_date, ts_code)
  组合跳过）。universe 判定只依赖股票代码（主板正则），与日期无关。
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "factors" / "universe_mask"
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import polars as pl
from parse import HFQ_DB, RAW_PAENL
from src.data_loader import _is_main_board

logger = logging.getLogger("universe_mask")

def load_stock_days(duckdb_path: str) -> pl.DataFrame:
    """从 DuckDB 读取全部 (ts_code, trade_date)，去重。"""
    import duckdb

    con = duckdb.connect(duckdb_path, read_only=True)
    df = con.execute("""
        SELECT DISTINCT stock_code AS ts_code, date AS trade_date
        FROM stock_daily
        ORDER BY trade_date, ts_code
    """).pl()
    con.close()
    return df.with_columns(pl.col("trade_date").cast(pl.Date))

def build_mask(df: pl.DataFrame) -> pl.DataFrame:
    """逐行判定 in_universe（复用 data_loader._is_main_board）。"""
    return df.with_columns(
        pl.col("ts_code")
        .map_elements(_is_main_board, return_dtype=pl.Boolean)
        .fill_null(False)
        .alias("in_universe")
    )

def write_by_year(mask: pl.DataFrame, out_dir: Path) -> None:
    """按 trade_date 年份分片写入 year=YYYY.parquet。

    分片已存在时合并去重（幂等，支持重跑与增量追加）。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n_true = int(mask["in_universe"].sum())
    logger.info("in_universe=True: %d 行 / 总 %d 行 (%.1f%%)",
                n_true, len(mask), n_true / len(mask) * 100)
    years = sorted(mask["trade_date"].dt.year().unique().to_list())
    for year in years:
        p = out_dir / f"year={year}.parquet"
        sub = mask.filter(pl.col("trade_date").dt.year() == year)
        if p.exists():
            old = pl.read_parquet(p)
            sub = pl.concat([old, sub]).unique(subset=["trade_date", "ts_code"], keep="last")
            sub = sub.sort(["trade_date", "ts_code"])
            logger.info("year=%d: 合并去重后 %d 行（原 %d + 新 %d）", year,
                        len(sub), len(old), len(mask.filter(pl.col("trade_date").dt.year() == year)))
        sub.write_parquet(p, compression="zstd")
        logger.info("year=%d: %d 行 (%s ~ %s)", year, len(sub),
                    sub["trade_date"].min(), sub["trade_date"].max())


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler("universe_mask.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    ap = argparse.ArgumentParser(description="生成 universe_mask/year=*.parquet")
    ap.add_argument("--source", choices=("duckdb", "panel"), default="duckdb",
                    help="数据源：duckdb=stock_daily 表（默认），panel=因子面板（需已构建）")
    ap.add_argument("--duckdb-path", default=str(HFQ_DB))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--date-from", default=None,
                    help="增量模式：只追加该日期(含)之后的新行（按年分片合并，幂等）")
    ap.add_argument("--incremental", action="store_true",
                    help="增量模式（自动探测起点=旧分片最后日期，终点=库中最后日期）")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)

    # 增量判定 + 自动起点 = 旧分片最后日期（旧分片不存在 → 回退全量）
    incremental = args.incremental or args.date_from is not None
    if incremental and args.date_from is None:
        parts = sorted(out_dir.glob("year=*.parquet"))
        if parts:
            old_max = pl.scan_parquet(parts[-1]).select(pl.max("trade_date")).collect().item()
            args.date_from = old_max.isoformat()
            logger.info("--date-from 未指定，自动取旧分片最后日期 %s", args.date_from)
        else:
            logger.warning("旧分片不存在，无法增量，按全量执行")
            incremental = False

    logger.info("=" * 60)
    logger.info("生成 universe_mask | 源: %s | 输出: %s%s",
                args.source, out_dir,
                f" | 增量模式 date_from={args.date_from}" if incremental else "")
    logger.info("=" * 60)

    if args.source == "panel":
        if not RAW_PAENL.exists():
            logger.error("因子面板不存在: %s（请先运行 build_feature_panel.py）", RAW_PAENL)
            return 1
        df = pl.read_parquet(RAW_PAENL).select(["ts_code", "trade_date"])
    else:
        df = load_stock_days(args.duckdb_path)
    if args.date_from:
        df = df.filter(pl.col("trade_date") >= dt.date.fromisoformat(args.date_from))
        logger.info("增量模式: 仅保留 %s 之后的行", args.date_from)
    logger.info("原始 (ts_code, trade_date) 行数: %d", len(df))
    if df.is_empty():
        logger.info("无新行，完成")
        return 0

    mask = build_mask(df)
    write_by_year(mask, out_dir)
    logger.info("完成: %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
