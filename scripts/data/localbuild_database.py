"""
根据本地付费源 CSV 目录构建/追加原始数据库

用法：
  e:/code/venv/Scripts/python.exe scripts/data/localbuild_database.py \
      --db-path data/stock_daily.duckdb --csv-path data/dayk_work/2026
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import duckdb
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent

COLUMN_MAP = {
    '日期': 'date',
    '代码': 'stock_code',
    '名称': 'name',
    '行业': 'industry_name',
    '开盘价': 'open',
    '最高价': 'high',
    '最低价': 'low',
    '收盘价': 'close',
    '昨日收盘价': 'prev_close',
    '涨幅%': 'pct_chg',
    '成交量(手)': 'volume',
    '成交额(千元)': 'amount',
    '复权因子': 'adj_factor',
    '市盈率TTM': 'pe_ttm',
    '市净率': 'pb',
    '市销率TTM': 'ps_ttm',
    '股息率TTM%': 'dv_ttm',
    '总股本(万股)': 'total_share',
    '流通股本(万股)': 'float_share',
    '自由流通股本(万股)': 'free_float_share',
}

TABLE_COLUMNS = [
    'stock_code', 'date', 'open', 'high', 'low', 'close', 'prev_close', 'pct_chg',
    'volume', 'amount', 'adj_factor', 'name', 'leaf_industry', 'industry_lvl2',
    'industry_lvl1', 'pe_ttm', 'pb', 'ps_ttm', 'dv_ttm', 'total_share',
    'float_share', 'free_float_share', 'created_at', 'updated_at',
]

DDL = """
CREATE TABLE IF NOT EXISTS stock_daily (
    stock_code  VARCHAR NOT NULL,
    date        DATE NOT NULL,
    open        DOUBLE,
    high        DOUBLE,
    low         DOUBLE,
    close       DOUBLE,
    prev_close      DOUBLE,
    pct_chg         DOUBLE,
    volume          DOUBLE,      -- 手
    amount          DOUBLE,      -- 千元
    adj_factor      DOUBLE,      -- 后复权因子
    name            VARCHAR,
    leaf_industry        VARCHAR,     -- T010101
    industry_lvl2   VARCHAR,     -- T0101
    industry_lvl1   VARCHAR,     -- T01
    pe_ttm          DOUBLE,
    pb              DOUBLE,
    ps_ttm          DOUBLE,
    dv_ttm          DOUBLE,
    total_share     DOUBLE,      -- 万股
    float_share     DOUBLE,
    free_float_share DOUBLE,
    created_at      TIMESTAMP,
    updated_at      TIMESTAMP,
    PRIMARY KEY (stock_code, date)
)
"""

logger = logging.getLogger("localbuild")

class LocalBuilder:
    def __init__(self, db_path: str | Path, csv_path: str | Path, map_path: str | Path = None):
        self.db_path = Path(db_path)
        self.csv_path = Path(csv_path)
        self.map_path = Path(map_path) if map_path else ROOT / "data/tdx_industry_map.parquet"
        self.con = None

    def connect(self):
        if self.con is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.con = duckdb.connect(str(self.db_path))

    def close(self):
        if self.con is not None:
            self.con.close()
            self.con = None

    def create_table(self):
        self.con.execute(DDL)

    def ensure_primary_key(self) -> None:
        has_pk = self.con.execute(
            "SELECT count(*) FROM duckdb_constraints()"
            " WHERE table_name = 'stock_daily'"
            " AND constraint_type = 'PRIMARY KEY'"
        ).fetchone()[0]
        if not has_pk:
            raise RuntimeError(
                "stock_daily 已存在但缺少 (stock_code, date) 主键；"
                "请重建数据库或先迁移后再写入")

    def load_map(self) -> pl.LazyFrame:
        return pl.read_parquet(self.map_path).select(
            ["industry_name", "tdx_code", "lvl2", "lvl1"]).lazy()

    def pipeline(self, csv_file: list | str, industry_map: pl.LazyFrame) -> pl.LazyFrame:
        lf = pl.scan_csv(csv_file, include_file_paths="__source")
        lf = lf.select(list(COLUMN_MAP) + ["__source"]).rename(COLUMN_MAP)
        lf = lf.with_columns(pl.col("date").cast(pl.Utf8).str.to_date("%Y%m%d"))
        lf = lf.join(industry_map, on = "industry_name", how="left")
        return (lf.rename({"tdx_code": "leaf_industry", "lvl2": "industry_lvl2", "lvl1": "industry_lvl1"})
                  .drop("industry_name"))

    def save(self, df: pl.DataFrame) -> int:
        before = len(df)
        if "__source" in df.columns:
            df = df.sort("__source").unique(
                subset=["stock_code", "date"], keep="last", maintain_order=True)
            if len(df) < before:
                logger.warning("重复键 %d 行，按文件顺序保留最后一条", before - len(df))
        now = datetime.now()
        df = df.with_columns(
            pl.lit(now).alias("created_at"),
            pl.lit(now).alias("updated_at"),
        ).select(TABLE_COLUMNS)
        cols = ", ".join(TABLE_COLUMNS)
        self.con.register("tmp_batch", df)
        self.con.execute(f"INSERT OR REPLACE INTO stock_daily ({cols}) SELECT {cols} FROM tmp_batch")
        self.con.unregister("tmp_batch")
        return len(df)

    def run(self) -> int:
        files = sorted(self.csv_path.rglob("*.csv"))
        if not files:
            logger.error("目录下无 CSV 文件: %s", self.csv_path)
            return 1
        self.connect()
        self.create_table()
        self.ensure_primary_key()
        logger.info("待处理 %d 个文件 -> %s", len(files), self.db_path)

        df = self.pipeline(files, self.load_map()).collect()
        unmatched = int(df["leaf_industry"].is_null().sum())
        if unmatched:
            logger.warning("行业映射未命中 %d 行（industry 为空）", unmatched)
        total = self.save(df)
        logger.info("完成: %d 个文件 -> %d 行入库 | %s ~ %s",
                    len(files), total, df["date"].min(), df["date"].max())
        self.close()
        return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description="从付费源 CSV 目录构建/追加 DuckDB 行情库")
    ap.add_argument("--db-path", type=Path, required=True, help="目标 DuckDB 路径")
    ap.add_argument("--csv-path", type=Path, required=True, help="CSV 所在目录")
    ap.add_argument("--map-path", type=Path, default=ROOT / "data/tdx_industry_map.parquet",
                    help="行业映射表（默认 data/tdx_industry_map.parquet）")
    args = ap.parse_args(argv)

    return LocalBuilder(args.db_path, args.csv_path, args.map_path).run()


if __name__ == "__main__":
    sys.exit(main())
