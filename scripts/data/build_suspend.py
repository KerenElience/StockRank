"""
由行情库推导停牌状态，写入 share_status.duckdb 的 st_daily.suspend。

判据：交易日历（stock_daily 的全部日期）内，个股 [首次出现, 末次出现] 区间中
缺失的交易日记为停牌。--tail-days 内仍有行情的股票视为在市，区间延伸到日历
末尾，用于标记尚未结束的停牌；已退市股票的时间跨度长于该阈值，不受影响。

库中原有的 isST、isDelisting 与 created_at 保持不变，其余行按推导结果覆盖。

用法：
  e:/code/venv/Scripts/python.exe scripts/data/build_suspend.py
  e:/code/venv/Scripts/python.exe scripts/data/build_suspend.py --since 2026-10-01
  e:/code/venv/Scripts/python.exe scripts/data/build_suspend.py --dry-run
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

import duckdb

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from scripts.common.paths import ORIGIN_DB, STATUS_DB  # noqa: E402

TABLE = "st_daily"
UNIVERSES = ("table", "all")

logger = logging.getLogger("build_suspend")


def ensure_schema(con: duckdb.DuckDBPyConnection) -> None:
    """确保状态表包含退市整理期的逐日 PIT 字段。"""
    con.execute(f"ALTER TABLE {TABLE} ADD COLUMN IF NOT EXISTS isDelisting TINYINT")


def span_sql(universe: str) -> str:
    """个股首次/末次行情日期；universe=table 时限定为 st_daily 已有的股票。"""
    clauses = []
    if universe == "table":
        clauses.append("stock_code IN (SELECT stock_code FROM st_daily)")
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return f"""
        CREATE OR REPLACE TEMP TABLE _span AS
        SELECT stock_code, MIN(date) AS first_day, MAX(date) AS last_day
        FROM price.stock_daily {where}
        GROUP BY stock_code
    """

def build_grid(con: duckdb.DuckDBPyConnection, since, tail_days: int) -> None:
    """交易日历 × 个股在市区间，得到待判定的 (stock_code, date) 全集。"""
    cal_end = con.execute("SELECT MAX(date) FROM price.stock_daily").fetchone()[0]
    con.execute("UPDATE _span SET last_day = ? WHERE last_day >= ?",
                [cal_end, cal_end - dt.timedelta(days=int(tail_days))])
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _cal AS
        SELECT DISTINCT CAST(date AS DATE) AS d FROM price.stock_daily
        WHERE date >= DATE '{since.isoformat()}'
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE _grid AS
        SELECT s.stock_code, c.d AS date
        FROM _span s JOIN _cal c ON c.d BETWEEN s.first_day AND s.last_day
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _new AS
        SELECT g.stock_code, g.date,
               CASE WHEN h.stock_code IS NULL THEN 1 ELSE 0 END AS suspend
        FROM _grid g
        LEFT JOIN (SELECT DISTINCT stock_code, date FROM price.stock_daily
                   WHERE date >= DATE '{since.isoformat()}') h
          ON h.stock_code = g.stock_code AND h.date = g.date
    """)


def write_back(con: duckdb.DuckDBPyConnection, since) -> tuple[int, int, int]:
    """删除区间内的旧记录后按推导结果重写，返回 (写入行数, 停牌行数, 丢弃行数)。"""
    lo = f"DATE '{since.isoformat()}'"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _old AS
        SELECT stock_code, date, isST, isDelisting, created_at
        FROM {TABLE} WHERE date >= {lo}
    """)
    dropped = con.execute("""
        SELECT COUNT(*) FROM _old o ANTI JOIN _new n
        ON n.stock_code = o.stock_code AND n.date = o.date
    """).fetchone()[0]
    con.execute(f"DELETE FROM {TABLE} WHERE date >= {lo}")
    con.execute(f"""
        INSERT INTO {TABLE} (
            stock_code, date, isST, isDelisting, suspend, created_at, updated_at
        )
        SELECT n.stock_code, n.date, o.isST, o.isDelisting, n.suspend,
               COALESCE(o.created_at, now()), now()
        FROM _new n
        LEFT JOIN _old o ON o.stock_code = n.stock_code AND o.date = n.date
    """)
    rows, susp = con.execute(
        "SELECT COUNT(*), COALESCE(SUM(suspend), 0) FROM _new").fetchone()
    return rows, susp, dropped


def report(con: duckdb.DuckDBPyConnection) -> None:
    """打印与库中原有 suspend 的差异分布。"""
    diff = con.execute(f"""
        SELECT COALESCE(SUM(CASE WHEN s.suspend <> n.suspend THEN 1 ELSE 0 END), 0)
        FROM _new n JOIN {TABLE} s ON s.stock_code = n.stock_code AND s.date = n.date
    """).fetchone()[0]
    logger.info("与库中 suspend 不一致 %d 行", diff)


def run(price_db: Path, status_db: Path, since, tail_days: int,
        universe: str, dry_run: bool) -> int:
    con = duckdb.connect(str(status_db))
    con.execute(f"ATTACH '{Path(price_db).as_posix()}' AS price (READ_ONLY)")
    try:
        ensure_schema(con)
        con.execute(span_sql(universe))
        build_grid(con, since, tail_days)
        rows, suspended = con.execute(
            "SELECT COUNT(*), COALESCE(SUM(suspend), 0) FROM _new").fetchone()
        logger.info("区间 %s 起：网格 %d 行，其中停牌 %d 行", since, rows, suspended)
        if dry_run:
            report(con)
            return 0
        con.execute("BEGIN TRANSACTION")
        written, susp, dropped = write_back(con, since)
        con.execute("COMMIT")
        logger.info("写入 %d 行，停牌 %d 行，丢弃行情库无对应行情的旧记录 %d 行",
                    written, susp, dropped)
        return 0
    finally:
        con.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="由行情库推导停牌状态写入 st_daily.suspend")
    ap.add_argument("--price-db", type=Path, default=ORIGIN_DB, help="行情库（默认 conf.json 的 olhcv_origin）")
    ap.add_argument("--status-db", type=Path, default=STATUS_DB, help="状态库（默认 conf.json 的 share_status）")
    ap.add_argument("--since", type=str, default=None,
                    help="重算起始日 YYYY-MM-DD（默认全量重建）")
    ap.add_argument("--tail-days", type=int, default=30,
                    help="末次行情在该天数内的股票视为在市，区间延伸到日历末尾（默认 30）")
    ap.add_argument("--universe", choices=UNIVERSES, default="table",
                    help="table=仅 st_daily 已有股票（默认）；all=行情库全部股票")
    ap.add_argument("--dry-run", action="store_true", help="只统计差异不写库")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)
    if args.since is None:
        con = duckdb.connect(str(args.price_db), read_only=True)
        try:
            since = con.execute("SELECT MIN(date) FROM stock_daily").fetchone()[0]
        finally:
            con.close()
    else:
        since = dt.date.fromisoformat(args.since)
    return run(args.price_db, args.status_db, since, args.tail_days,
               args.universe, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
