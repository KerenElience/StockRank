"""
计算涨/跌停

二值化标签值平滑
"""

import polars as pl
import numpy as np
import duckdb
import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from parse import ORIGIN_DB, STATUS_DB

import logging
logger = logging.getLogger(__name__)

ST_ADJUST_DATE = pl.datetime(2026, 7, 6) # st股即日起涨跌幅度拓宽至±10%

def load_univers_db(db_path: Path, statusdb_path: Path):
    con = duckdb.connect(db_path, read_only=True)
    df = con.execute(f"""
        SELECT stock_code, date AS trade_date, open, low, high, close, pct_chg
        FROM stock_daily
        ORDER BY stock_code, date
    """).pl()
    con.close()
    query = "SELECT stock_code, date AS trade_date, isST FROM st_daily"
    con = duckdb.connect(statusdb_path, read_only=True)
    trade_status = con.execute(query).pl()
    con.close()
    df = df.join(trade_status, on = ["trade_date", "stock_code"], how = "inner")
    return df

def decay_smooth(col: str, window: int = 10) -> pl.Expr:
    """
    Smooth the binary label by bins
    col: feature column
    window: slid window size, default: 10
    """
    terms = [
        pl.col(col).shift(k).over("stock_code").fill_null(0.0) * np.exp(-np.arange(window + 1) / window)[k]
        for k in range(window + 1)
    ]
    return pl.sum_horizontal(terms).cast(pl.Float32)

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    ap = argparse.ArgumentParser(description="从 DuckDB 未复权日线计算涨跌停")
    ap.add_argument("--duckdb-path", default=ORIGIN_DB, type = Path,
                    help="DuckDB 路径（默认 data/ohlcv_origin.duckdb，未复权；conf.json 定义）")
    ap.add_argument("--statusdb-path", default=STATUS_DB, type = Path, help="标记了是否当日是否退市的股票文件")
    ap.add_argument("--out", default=None, help="保存位置")

    args = ap.parse_args()
    df = load_univers_db(args.duckdb_path, args.statusdb_path)
    up_ratio = (
        pl.when(pl.col("isST") == 0).then(9.5)
        .when((pl.col("isST") == 1) & (pl.col("trade_date") < ST_ADJUST_DATE))
        .then(5.0)
        .otherwise(9.5)
    )
    down_ratio = (
        pl.when(pl.col("isST") == 0).then(-9.5)
        .when((pl.col("isST") == 1) & (pl.col("trade_date") < ST_ADJUST_DATE))
        .then(-5.0)
        .otherwise(-9.5)
    )
    eps = 1e-6
    df = df.with_columns(
        (pl.col("pct_chg") >= up_ratio *(1- eps)).cast(pl.Int8).alias("limit_up"), #收盘涨停
        (pl.col("pct_chg") <= down_ratio * (1 + eps)).cast(pl.Int8).alias("limit_down"), #收盘跌停
    ).with_columns(
        (((pl.col("high") - pl.col("low")).abs() <= eps) & pl.col("limit_up")).cast(pl.Int8).alias("one_line_up"), #一字板涨停
        (((pl.col("high") - pl.col("low")).abs() <= eps) & pl.col("limit_down")).cast(pl.Int8).alias("one_line_down"), #一字板跌停
        (((pl.col("open") - pl.col("high")).abs() <= eps) & pl.col("limit_up")).cast(pl.Int8).alias("open_limit_up"), #开盘是否涨停
    ).select("trade_date", "stock_code", "limit_up", "limit_down", "one_line_up", "one_line_down", "open_limit_up")

    df.write_parquet(args.out, compression="zstd", compression_level=5)
    logger.info("总计长度: %d, 涨停数: %d, 跌停数: %d", 
                len(df), len(df.filter(pl.col("limit_up") == 1)), len(df.filter(pl.col("limit_down")==1)),
                )
    logger.info(f"涨跌停已经写入 {args.out}")

if __name__ == "__main__":
    sys.exit(main())