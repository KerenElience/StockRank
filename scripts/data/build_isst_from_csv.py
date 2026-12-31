"""
从付费源按日 CSV 的名称字段派生 ST 与退市整理状态，写入 share_status.duckdb
的 st_daily.isST、st_daily.isDelisting。

名称以 ST / *ST / SST / S*ST 开头记为 isST=1；名称包含“退”记为
isDelisting=1。付费源的历史文件名称是单一快照（整段历史被重刷成同一批名字），
不能用于历史判定；只有当日留存、逐日追加的 CSV 才是时点名称。因此每个日期写入
前都与库中已有 isST 做混淆比对，库中判为 ST 而名称未体现的比例超过 --max-miss
（或反向超过 --max-false）时拒绝该日期，重刷过的历史目录会在这里暴露。

默认只填状态为空的日期；--force 覆盖已有值。--verify 只比对不写库。

用法：
  e:/code/venv/Scripts/python.exe scripts/data/build_isst_from_csv.py
  e:/code/venv/Scripts/python.exe scripts/data/build_isst_from_csv.py --csv-dir data/new
  e:/code/venv/Scripts/python.exe scripts/data/build_isst_from_csv.py --verify
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

import duckdb
import polars as pl

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from scripts.common.paths import STATUS_DB  # noqa: E402

TABLE = "st_daily"
NAME = "名称"
CODE = "代码"
ST_PATTERN = r"^S?\*?ST"
DELIST_PATTERN = r"退"
MIN_SAMPLES = 100

logger = logging.getLogger("build_isst")


def dated_files(csv_dir: Path) -> dict[dt.date, Path]:
    """目录下文件名形如 YYYYMMDD.csv 的按日文件，{日期: 路径}。"""
    files = {}
    for path in sorted(Path(csv_dir).glob("*.csv")):
        stem = path.stem
        if len(stem) != 8 or not stem.isdigit():
            continue
        files[dt.date(int(stem[:4]), int(stem[4:6]), int(stem[6:]))] = path
    return files


def risk_from_name(frame: pl.DataFrame, day: dt.date) -> pl.DataFrame:
    """单日 CSV → (stock_code, date, isST, isDelisting)。名称缺失行不产出。"""
    return (frame.select(pl.col(CODE).alias("stock_code"),
                         pl.col(NAME).alias("name"))
            .filter(pl.col("name").is_not_null())
            .with_columns(
                pl.col("name").str.strip_chars().str.contains(ST_PATTERN)
                .cast(pl.Int8).alias("isST"),
                pl.col("name").str.strip_chars()
                .str.contains(DELIST_PATTERN).cast(pl.Int8).alias("isDelisting"),
                pl.lit(day, dtype=pl.Date).alias("date"))
            .select("stock_code", "date", "isST", "isDelisting"))


def ensure_schema(con: duckdb.DuckDBPyConnection) -> None:
    """确保状态表包含退市整理期的逐日 PIT 字段。"""
    con.execute(f"ALTER TABLE {TABLE} ADD COLUMN IF NOT EXISTS isDelisting TINYINT")


def name_check(derived: pl.DataFrame, existing: pl.DataFrame) -> dict | None:
    """派生值与库中 isST 的混淆统计；样本不足返回 None。

    miss = 库中判为 ST、名称未体现的比例（历史名称被重刷时的直接症状）；
    false = 名称判为 ST、库中未标的比例。
    """
    joined = derived.join(existing, on=["stock_code", "date"], how="inner",
                          suffix="_old")
    if joined.height < MIN_SAMPLES:
        return None
    st_rows = joined.filter(pl.col("isST_old") == 1)
    ok_rows = joined.filter(pl.col("isST_old") == 0)
    return {
        "rows": joined.height,
        "st": st_rows.height,
        "miss": st_rows.filter(pl.col("isST") == 0).height / st_rows.height
        if st_rows.height else 0.0,
        "false": ok_rows.filter(pl.col("isST") == 1).height / ok_rows.height
        if ok_rows.height else 0.0,
    }


def update_rows(con: duckdb.DuckDBPyConnection, frame: pl.DataFrame,
                force: bool) -> int:
    """把派生值写入库中已存在的 (stock_code, date) 行，返回命中行数。"""
    con.register("_upd", frame.to_arrow())
    cond = "" if force else " AND (s.isST IS NULL OR s.isDelisting IS NULL)"
    affected = con.execute(f"""
        SELECT COUNT(*) FROM {TABLE} s JOIN _upd u
        ON s.stock_code = u.stock_code AND s.date = u.date{cond}
    """).fetchone()[0]
    update_st = "u.isST" if force else f"COALESCE({TABLE}.isST, u.isST)"
    update_delisting = (
        "u.isDelisting" if force
        else f"COALESCE({TABLE}.isDelisting, u.isDelisting)"
    )
    con.execute(f"""
        UPDATE {TABLE} SET isST = {update_st},
                           isDelisting = {update_delisting},
                           updated_at = now()
        FROM _upd u
        WHERE {TABLE}.stock_code = u.stock_code AND {TABLE}.date = u.date
    """ + ("" if force else
           f" AND ({TABLE}.isST IS NULL OR {TABLE}.isDelisting IS NULL)"))
    con.unregister("_upd")
    return affected


def run(csv_dir: Path, status_db: Path, max_miss: float, max_false: float,
        force: bool, verify: bool) -> int:
    files = dated_files(csv_dir)
    if not files:
        logger.error("目录下无按日 CSV: %s", csv_dir)
        return 1

    con = duckdb.connect(str(status_db))
    try:
        ensure_schema(con)
        pending = set(con.execute(
            "SELECT DISTINCT date FROM st_daily"
            " WHERE isST IS NULL OR isDelisting IS NULL").pl()["date"].to_list())
        targets = sorted(d for d in files if force or d in pending)
        logger.info("目录 %s 共 %d 日，待处理 %d 日", csv_dir, len(files), len(targets))
        if not targets:
            return 0

        existing = con.execute("""
            SELECT stock_code, date, isST FROM st_daily
            WHERE isST IS NOT NULL AND date IN (SELECT UNNEST(?))
        """, [targets]).pl()

        kept, rejected, unchecked = [], [], []
        for day in targets:
            frame = pl.read_csv(files[day], encoding="utf8", columns=[CODE, NAME])
            derived = risk_from_name(frame, day)
            check = name_check(derived, existing.filter(pl.col("date") == day))
            if check is None:
                unchecked.append(day)
            elif check["miss"] > max_miss or check["false"] > max_false:
                rejected.append(day)
                logger.error("%s 名称与库中 isST 冲突（漏标 %.1f%% / 误标 %.1f%%，样本 %d），"
                             "判定名称已被重刷，跳过",
                             day, check["miss"] * 100, check["false"] * 100, check["rows"])
                continue
            else:
                logger.info(
                    "%s 名称核对通过（漏标 %.1f%% / 误标 %.1f%%，ST 样本 %d，退市整理 %d）",
                    day, check["miss"] * 100, check["false"] * 100,
                    check["st"], derived["isDelisting"].sum(),
                )
            kept.append(derived)

        if verify:
            logger.info("比对完成：接受 %d 日，拒绝 %d 日", len(kept), len(rejected))
            return 0

        if not kept:
            logger.warning("无可写入的日期")
            return 0
        frame = pl.concat(kept)
        con.execute("BEGIN TRANSACTION")
        rows = update_rows(con, frame, force)
        con.execute("COMMIT")
        logger.info("写入 %d 行（派生 %d 行，库中无对应记录 %d 行；%d 日无原值可校验）",
                    rows, frame.height, frame.height - rows, len(unchecked))
        return 0
    finally:
        con.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="从按日 CSV 的名称派生 isST/isDelisting 写入 st_daily"
    )
    ap.add_argument("--csv-dir", type=Path, default=PROJECT_DIR / "data/new",
                    help="按日 CSV 目录（默认 data/new）")
    ap.add_argument("--status-db", type=Path, default=STATUS_DB,
                    help="状态库（默认 conf.json 的 share_status）")
    ap.add_argument("--max-miss", type=float, default=0.10,
                    help="库中判为 ST 而名称未体现的比例上限，超出拒绝该日期（默认 0.10）")
    ap.add_argument("--max-false", type=float, default=0.05,
                    help="名称判为 ST 而库中未标的比例上限，超出拒绝该日期（默认 0.05）")
    ap.add_argument("--force", action="store_true", help="覆盖库中已有 isST")
    ap.add_argument("--verify", action="store_true", help="只比对不写库")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)
    return run(args.csv_dir, args.status_db, args.max_miss, args.max_false,
               args.force, args.verify)


if __name__ == "__main__":
    sys.exit(main())
