# -*- coding: utf-8 -*-
"""ST 状态同步（baostock 源）——download.py 全量、auto_data_update.py 增量共用。

数据契约（share_status.duckdb，表 st_daily）：
    stock_code | date | isST (Int8: 1=ST/*ST, 0=正常) |
    isDelisting (Int8: 1=退市整理, 0=正常) | suspend (Int8: 1=停牌, 0=正常)
  - 本脚本只写 isST；isDelisting 由 build_isst_from_csv.py 从按日 CSV 派生，
    suspend 由 build_suspend.py 从行情库缺失行推导。
  - baostock 的 isST 为 "0"/"1" 字符串，空串 → null。
  - 无该股票记录 ≠ 错误（区间无交易日）。

多进程拉取 + 单线程写库（连接池写锁），增量幂等（每股票从库中最后日期回拉续拉）。
"""

from __future__ import annotations

import logging
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import polars as pl

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from scripts.common.duckdb_pool import get_db_manager
from scripts.common.paths import STATUS_DB, ORIGIN_DB

logger = logging.getLogger("st_utils")

TABLE = "st_daily"
COLUMNS = ["stock_code", "date", "isST"]

BS_SLEEP = 1.0
# baostock 不允许并发连接：每个 worker 进程各持一个连接，
# workers > 2 会构成并发访问触发黑名单，保持单 worker。
DEFAULT_WORKERS = 1
FLUSH_EVERY = 200      # 每收集 N 只写库一次（单线程串行）
LOOKBACK_DAYS = 30     # 增量回拉窗口（接口补录/修正的历史记录可被覆盖）

# 进程内 baostock 登录状态（每个进程各自 login 一次）
_BS_LOGGED_IN = False

def _bs_set_timeout(seconds: float = 60.0) -> None:
    """给 baostock 的全局 socket 设置收发超时（断线后 recv 不会永久阻塞）。"""
    try:
        from baostock.common import context as bs_ctx
        sock = getattr(bs_ctx, "default_socket", None)
        if sock is not None:
            sock.settimeout(seconds)
    except Exception:  # noqa: BLE001
        pass

def _bs_ensure_login() -> None:
    global _BS_LOGGED_IN
    if _BS_LOGGED_IN:
        return
    try:
        import baostock as bs
    except ImportError as e:
        raise RuntimeError("未安装 baostock，请先 `pip install baostock`") from e
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock login 失败: {lg.error_code} {lg.error_msg}")
    _BS_LOGGED_IN = True
    _bs_set_timeout()

def _bs_reconnect() -> None:
    """重建 baostock 会话（连接断开后 _BS_LOGGED_IN 的缓存不会自动失效）。"""
    global _BS_LOGGED_IN
    _BS_LOGGED_IN = False
    logger.warning("baostock 会话失效，重建连接...")
    _bs_ensure_login()

def to_bs_code(stock_code: str) -> str:
    """'600000.SH' → 'sh.600000'（baostock 代码格式）。"""
    num, suffix = stock_code.split(".")
    return f"{suffix.lower()}.{num}"


def fetch_st_range(stock_code: str, start_date: str, end_date: str) -> pl.DataFrame:
    """拉取单只股票 [start_date, end_date] 的 ST 状态（无数据返回空表）。"""
    import baostock as bs

    last_err: Exception | None = None
    for attempt in range(2):
        try:
            _bs_ensure_login()
            rs = bs.query_history_k_data_plus(
                to_bs_code(stock_code),
                "date,isST",
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag="3",
            )
            time.sleep(BS_SLEEP)
            if rs.error_code != "0":
                raise RuntimeError(f"baostock 返回错误 {rs.error_code}: {rs.error_msg}")
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            break
        except Exception as e:  # noqa: BLE001 首次失败重建会话后重试一次
            last_err = e
            if attempt == 0:
                logger.warning("%s 拉取失败（%s），重建会话后重试...", stock_code, e)
                _bs_reconnect()
                time.sleep(3.0)
    else:
        raise last_err

    if not rows:
        return pl.DataFrame(schema={"date": pl.Date, "stock_code": pl.Utf8,
                                    "isST": pl.Int8})

    df = pl.DataFrame(rows, schema=["date", "isST"], orient="row")
    return df.with_columns(
        pl.col("date").str.to_date("%Y-%m-%d", strict=False),
        pl.col("isST").replace("", None).cast(pl.Int8, strict=False),
        pl.lit(stock_code).cast(pl.Utf8).alias("stock_code"),
    ).select(COLUMNS)


def _fetch_st_worker(task: tuple[str, str, str]) -> dict:
    """单只下载任务：只碰 baostock 不碰 DuckDB，异常回传不中断整体。"""
    stock_code, start_date, end_date = task
    try:
        return {"stock_code": stock_code, "status": "ok",
                "df": fetch_st_range(stock_code, start_date, end_date)}
    except Exception as e:  # noqa: BLE001 单只失败不影响其他股票
        return {"stock_code": stock_code, "status": "fail", "err": str(e)}


class ShareStatus():
    """ST 状态同步器（多进程拉取 + 单线程写库）。"""

    def __init__(self, duckdb_path: str | Path = None, workers: int = DEFAULT_WORKERS):
        self.duckdb_path = str(duckdb_path or STATUS_DB)
        self.workers = workers
        Path(self.duckdb_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_manager = get_db_manager(self.duckdb_path)
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        with self.db_manager.get_write_connection() as con:
            con.execute(f"""
                CREATE TABLE IF NOT EXISTS {TABLE} (
                    stock_code VARCHAR NOT NULL,
                    date       DATE NOT NULL,
                    isST       TINYINT,
                    isDelisting TINYINT,
                    suspend    TINYINT,
                    created_at TIMESTAMP,
                    updated_at TIMESTAMP,
                    PRIMARY KEY (stock_code, date)
                )
            """)
            con.execute(
                f"ALTER TABLE {TABLE} "
                "ADD COLUMN IF NOT EXISTS isDelisting TINYINT"
            )

    def last_dates(self) -> dict[str, date]:
        """{stock_code: 库中最后日期}。"""
        with self.db_manager.get_write_connection() as con:
            rows = con.execute(
                f"SELECT stock_code, MAX(date) FROM {TABLE} GROUP BY stock_code").fetchall()
        return {r[0]: r[1] for r in rows}

    def upsert(self, df: pl.DataFrame) -> int:
        """单线程串行写库：只更新 isST，保留 build_suspend.py 写入的 suspend。"""
        if df is None or df.is_empty():
            return 0
        df = df.select(COLUMNS)
        with self.db_manager.get_write_connection() as con:
            con.register("tmp_st", df.to_arrow())
            con.execute(f"""
                INSERT INTO {TABLE}
                    (stock_code, date, isST, created_at, updated_at)
                SELECT stock_code, date, isST, now(), now()
                FROM tmp_st
                ON CONFLICT (stock_code, date) DO UPDATE SET
                    isST = EXCLUDED.isST,
                    updated_at = now()
            """)
            con.unregister("tmp_st")
        return df.height

    def sync(self, stock_code: list[str], start_date: str, end_date: str,
             incremental: bool = True, progress_every: int = 200) -> dict:
        """拉取 + 单线程写库（幂等）。workers=1 时在主进程串行，>1 时走进程池。

        Args:
            stock_code: 'XXXXXX.SH/SZ'
            start_date: 全量起点（库中无该股票记录时使用）
            end_date: 终点（含）
            incremental: True=每股票从库中最后日期回拉 LOOKBACK_DAYS 天续拉；
                False=忽略已有数据全量重拉
        Returns:
            {"total", "fetched", "skipped", "failed", "rows", "failed_codes"}
        """
        stats = {"total": len(stock_code), "fetched": 0, "skipped": 0,
                 "failed": 0, "rows": 0, "failed_codes": []}
        if not stock_code:
            return stats

        last = self.last_dates() if incremental else {}
        end_d = date.fromisoformat(end_date)
        start_d = date.fromisoformat(start_date)
        tasks: list[tuple[str, str, str]] = []
        for code in stock_code:
            d = last.get(code)
            if d is None:
                tasks.append((code, start_date, end_date))
                continue
            if d >= end_d:
                stats["skipped"] += 1
                continue
            s = max(d - timedelta(days=LOOKBACK_DAYS), start_d)
            tasks.append((code, s.isoformat(), end_date))
        logger.info("ST 同步: 待拉取 %d 只 | 已覆盖跳过 %d 只（%s ~ %s）",
                    len(tasks), stats["skipped"], start_date, end_date)
        if not tasks:
            return stats

        t0 = time.time()
        buf: list[pl.DataFrame] = []

        def _consume(r: dict, done: int) -> None:
            if r["status"] == "ok":
                stats["fetched"] += 1
                if r["df"] is not None and not r["df"].is_empty():
                    buf.append(r["df"])
            else:
                stats["failed"] += 1
                stats["failed_codes"].append(r["stock_code"])
                logger.warning("[%d/%d] %s ST 拉取失败: %s",
                               done, len(tasks), r["stock_code"], r.get("err"))
            if len(buf) >= FLUSH_EVERY:
                stats["rows"] += self.upsert(pl.concat(buf))
                buf.clear()
            if done % progress_every == 0 or done == len(tasks):
                logger.info("--- ST 进度 %d/%d | 成功 %d | 失败 %d | 入库 %d 行 | 已用 %.1f 分 ---",
                            done, len(tasks), stats["fetched"], stats["failed"],
                            stats["rows"], (time.time() - t0) / 60)

        if self.workers == 1:
            # 进程池即使 max_workers=1 也会另起独立进程并在其中 login，
            # 构成并发连接；单 worker 时直接在主进程内串行下载。
            for done, task in enumerate(tasks, 1):
                _consume(_fetch_st_worker(task), done)
        else:
            with ProcessPoolExecutor(max_workers=max(1, self.workers)) as ex:
                futures = [ex.submit(_fetch_st_worker, t) for t in tasks]
                for done, fut in enumerate(as_completed(futures), 1):
                    _consume(fut.result(), done)

        if buf:
            stats["rows"] += self.upsert(pl.concat(buf))
        logger.info("ST 同步完成: %s", stats)
        return stats

def _stock_list(stock_db: str) -> list[str]:
    import duckdb
    con = duckdb.connect(stock_db, read_only=True)
    try:
        rows = con.execute(
            "SELECT DISTINCT stock_code FROM stock_daily ORDER BY stock_code").fetchall()
    finally:
        con.close()
    codes = [r[0] for r in rows]
    return codes

def sync_st_daily(stock_code: list[str], start_date: str, end_date: str,
                  workers: int = DEFAULT_WORKERS, incremental: bool = True,
                  progress_every: int = 200) -> dict:
    """兼容入口（download.py / auto_data_update.py 调用）：见 ShareStatus.sync。"""
    return ShareStatus(workers=workers).sync(
        stock_code, start_date, end_date,
        incremental=incremental, progress_every=progress_every)

def main(argv: list[str] | None = None):
    logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description="ST 状态同步（BaoStock，多进程拉取 + 单线程写库，仅限沪深主板）")
    ap.add_argument("--duckdb-path", default=str(STATUS_DB), help="逐日状态库（默认 conf.json 的 share_status）")
    ap.add_argument("--stock-db", default=str(ORIGIN_DB), help="股票列表来源库")
    ap.add_argument("--start", default="1990-12-19", help="全量起点")
    ap.add_argument("--end", default=None, help="终点（默认今天）")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="进程池并发数")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 只（试跑，0=全部）")
    ap.add_argument("--full", action="store_true", help="忽略库中已有数据，全量重拉")
    args = ap.parse_args(argv)

    codes = _stock_list(args.stock_db)
    if args.limit > 0:
        codes = codes[: args.limit]
    end = args.end or date.today().isoformat()
    logger.info("ST 状态同步 | %d 只 | %s ~ %s | 库: %s",
                len(codes), args.start, end, args.duckdb_path)

    stats = ShareStatus(args.duckdb_path, workers=args.workers).sync(
        codes, args.start, end, incremental=not args.full)
    return 0 if stats["failed"] == 0 else 2

if __name__ == "__main__":
    sys.exit(main())
