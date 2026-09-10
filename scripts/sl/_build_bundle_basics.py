#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自建 bundle 基础产物生成：realized_returns / market_returns / target_y / baseline 占位。

用法：
  e:/code/venv/Scripts/python.exe scripts/p3/_build_bundle_basics.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import subprocess
import sys
from pathlib import Path

import polars as pl

# 保证 `from data import ...` 可导入（scripts/ 在 sys.path）
SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent))

from data.parse import HFQ_DB, RAW_PAENL
from src.factors.registry import sanitize_factor_series

logger = logging.getLogger("build_bundle_basics")

HDAYS = 3

def _db_max_date(duckdb_path: str):
    """库中 stock_daily 最后交易日。"""
    import duckdb

    con = duckdb.connect(duckdb_path, read_only=True)
    try:
        row = con.execute("SELECT MAX(date) FROM stock_daily").fetchone()
    finally:
        con.close()
    if row is None or row[0] is None:
        return None
    d = row[0]
    return d if isinstance(d, dt.date) else pl.Series([d]).dt.date()[0]

def _file_max_date(p: Path):
    """parquet 文件最后 trade_date（不存在返回 None）。"""
    if not p.exists():
        return None
    return pl.scan_parquet(p).select(pl.max("trade_date")).collect().item()


def build_realized_market(duckdb_path: str, bundle: Path, force: bool = False) -> bool:
    """从 DuckDB 生成 realized_returns + market_returns。

    幂等语义（2026-09-02 修复）：
      原版"缺失时才生成"导致库增量更新后重跑直接跳过，realized 永远停在旧日期。
      改为过期检测：库最后交易日 > 文件最后交易日 时自动重建（--force 强制）。

    Returns:
        是否重建（True=文件被重新生成；调用方据此决定 target_y 是否同步重建）
    """

    out_r = bundle / "realized_returns.parquet"
    out_m = bundle / "market_returns.parquet"
    db_max = _db_max_date(duckdb_path)
    r_max = _file_max_date(out_r)
    stale = r_max is None or (db_max is not None and db_max > r_max)
    if not force and not stale:
        logger.info("realized/market 已是最新（库 %s = 文件 %s），跳过", db_max, r_max)
        return False

    import duckdb

    con = duckdb.connect(duckdb_path, read_only=True)
    df = con.execute("""
        SELECT stock_code AS ts_code, date AS trade_date, close
        FROM stock_daily
        WHERE close > 0 AND volume > 0
        ORDER BY ts_code, date
    """).pl()
    con.close()
    logger.info("读取行情 %d 行（重建）", len(df))

    panel = df.with_columns(
        (pl.col("close").shift(-HDAYS).log() - pl.col("close").log()).over("ts_code").alias("pct_chg"),
        pl.col("trade_date").cast(pl.Date))
    panel = panel.with_columns(
        # 每股日收益（后复权收盘价），T+h 收益 = 组内 shift(-h)
        pl.col("pct_chg").map_batches(sanitize_factor_series)
    )

    # realized_returns: (trade_date, ts_code, pct_chg, pct_chg_t_plus_1)
    # 2026-09-02 修复：不 drop_nulls——库最后交易日无 T+h 收益（t_plus_1=null），
    realized = panel.select(
        ["trade_date", "ts_code", "pct_chg"]
    )
    realized.write_parquet(out_r, compression="zstd", compression_level=9)
    logger.info("realized_returns: %d 行 (%s ~ %s)", len(realized),
                realized["trade_date"].min(), realized["trade_date"].max())

    # market_returns: 未来h日等权收益；保留最后一行（null）
    market = (panel
              .group_by("trade_date").agg(pl.col("pct_chg").mean().alias("eq_pct"))
              ).sort("trade_date").select(
        ["trade_date", "eq_pct"]
    )
    market.write_parquet(out_m, compression="zstd", compression_level=9)
    logger.info("market_returns: %d 行 (%s ~ %s)", len(market),
                market["trade_date"].min(), market["trade_date"].max())
    return True

def build_target(bundle: Path, force: bool = False, realized_changed: bool = False) -> None:
    """调用 path1_target.py 生成 target_y.parquet。

    重建条件：--force，或 realized 刚被重建（target 的数据源是 realized，
    realized 更新后 target 必须同步重建，否则标签停在旧日期）。
    """
    out = bundle / "target_y.parquet"
    if not force and not realized_changed and out.exists():
        logger.info("target_y 已是最新，跳过")
        return
    script = SCRIPTS_DIR / "sl" / "target.py"
    r = subprocess.run([sys.executable, str(script), "--bundle", str(bundle)], check=False)
    if r.returncode != 0:
        raise RuntimeError(f"target.py 失败 rc={r.returncode}")

def build_limit_flags(raw_db: str, bundle: Path, force: bool = False) -> None:
    """从不复权库（ohlcv_origin）计算精确涨/跌停标记 → limit_flags.parquet。

    交易所规则：涨停价 = round(昨收×1.1, 2)（四舍五入到分），收盘 == 涨停价即涨停；
    跌停对称（×0.9）。必须用**不复权** close——hfq 价格在除权日收益失真
    （002679 案例：真实涨停 9.97% 被算成 9.31%），阈值法不可靠。
    ohlcv_origin 覆盖 2001~2026-08-19，训练窗口（2016~2024）全覆盖。

    输出：(trade_date, ts_code, limit_up Int8, limit_down Int8)
    """
    out = bundle / "limit_flags.parquet"
    if out.exists() and not force:
        logger.info("limit_flags 已存在，跳过（--force 重建）")
        return

    import duckdb

    con = duckdb.connect(raw_db, read_only=True)
    df = con.execute("""
        SELECT stock_code AS ts_code, date AS trade_date, close
        FROM stock_daily
        WHERE close > 0
        ORDER BY ts_code, date
    """).pl()
    con.close()
    logger.info("读取不复权行情 %d 行", len(df))

    df = df.with_columns(
        pl.col("close").shift(1).over("ts_code").alias("prev_close"),
    ).filter(pl.col("prev_close").is_not_null()).with_columns(
        # round(2) 即四舍五入到分（Rust round = half away from zero，与 A 股规则一致）
        (pl.col("close") >= (pl.col("prev_close") * 1.1 + 1e-9).round(2)).cast(pl.Int8).alias("limit_up"),
        (pl.col("close") <= (pl.col("prev_close") * 0.9 - 1e-9).round(2)).cast(pl.Int8).alias("limit_down"),
    ).select("trade_date", "ts_code", "limit_up", "limit_down")

    df.write_parquet(out, compression="zstd")
    logger.info("limit_flags: %d 行 | 涨停 %.2f%% | 跌停 %.2f%%（%s ~ %s）",
                len(df), df["limit_up"].mean() * 100, df["limit_down"].mean() * 100,
                df["trade_date"].min(), df["trade_date"].max())


def build_baseline_placeholder(bundle: Path) -> None:
    """生成空 schema 的 baseline_predictions.parquet 占位（缺失时才生成）。"""
    out = bundle / "baseline_predictions.parquet"
    if out.exists():
        logger.info("baseline_predictions 已存在，跳过")
        return
    pl.DataFrame({
        "trade_date": pl.Series([], dtype=pl.Date),
        "ts_code": pl.Series([], dtype=pl.Utf8),
        "p_t3_baseline": pl.Series([], dtype=pl.Float64),
    }).write_parquet(out, compression="zstd")
    logger.info("baseline_predictions 占位已生成（空表，基线对比值为 0）")

def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(RAW_PAENL.parent), type=Path)
    ap.add_argument("--duckdb-path", default=str(HFQ_DB))
    ap.add_argument("--force", action="store_true",
                    help="强制重建（默认自动检测：库比 realized 新则重建，target 随 realized 同步重建）")
    args = ap.parse_args(argv)

    args.bundle.mkdir(parents=True, exist_ok=True)
    realized_changed = build_realized_market(args.duckdb_path, args.bundle, args.force)
    build_target(args.bundle, force=args.force, realized_changed=realized_changed)
    build_baseline_placeholder(args.bundle)
    logger.info("bundle 基础产物就绪: %s", args.bundle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
