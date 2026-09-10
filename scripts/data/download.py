#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
沪深主板股票全量历史日线下载器（2001-01-01 ~ 2026-08-19）

流程：
  1. 从上交所/深交所官网接口（非东财源）获取沪深主板股票列表
     - 沪主板：600/601/603/605 开头（排除科创板 688/689）
     - 深主板：000/001/002/003 开头（排除创业板 300/301）
  2. 逐只调用 universe_duck_db.UnifiedDataInterface.get_stock_data(adjust='front')
     下载前复权日线并存入 DuckDB（数据库仅保存前复权数据）
  3. 断点续传：库中已覆盖到截止日期的股票自动跳过
  4. 全量下载完成后启动 auto_data_update 增量更新服务（每日 15:30 后台自动补当日数据）

用法（解释器必须为 venv）：
  e:/code/venv/Scripts/python.exe scripts/data/download.py                      # 全量下载 + 启动增量服务
  e:/code/venv/Scripts/python.exe scripts/data/download.py --limit 50           # 试跑前 50 只
  e:/code/venv/Scripts/python.exe scripts/data/download.py --skip-update        # 下载完不启动增量服务
  e:/code/venv/Scripts/python.exe scripts/data/download.py --start 2018-01-01   # 自定义起始日期

已知局限：
  - 腾讯日线接口每请求返回一年数据，2001~2026 共 26 年 ≈ 每股票 26 次请求；
    全市场约 3200 只主板股票，估算 13~18 小时，建议隔夜跑（已支持中断后续传）。
  - 已退市股票不在交易所当前列表内，历史数据无法获取。
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

# 保证 `from data import ...`（scripts/ 下的 data 包）可导入
SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import pandas as pd

from data.universe_duck_db import UnifiedDataInterface, DB_PATH

logger = logging.getLogger("download")

# 多进程默认配置：建议 2-4。腾讯接口实测单进程约 3.5 req/s，
# 进程数过多（≥8）容易触发接口限流/断连，失败重试反而更慢。
DEFAULT_WORKERS = 4
MAX_WORKERS = 8


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler("data_download.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


# ---------------------------------------------------------------------------
# 1. 沪深主板股票列表（交易所官网接口）
# ---------------------------------------------------------------------------

def _pick_code_col(df: pd.DataFrame, *preferred: str) -> str:
    """从返回 DataFrame 中挑代码列：优先精确匹配，否则找含「代码」的列。"""
    for name in preferred:
        if name in df.columns:
            return name
    for col in df.columns:
        if "代码" in col or "code" in col.lower():
            return col
    raise ValueError(f"无法识别股票代码列，实际列: {list(df.columns)}")


def get_main_board_stocks() -> list[str]:
    """获取沪深主板股票列表，返回 'XXXXXX.SH' / 'XXXXXX.SZ' 格式。"""
    import akshare as ak

    stocks: list[str] = []
    last_err: Exception | None = None

    # 上交所主板 A 股（symbol='主板A股'）
    for attempt in range(2):
        try:
            sh = ak.stock_info_sh_name_code(symbol="主板A股")
            code_col = _pick_code_col(sh, "证券代码", "A_STOCK_CODE")
            codes = [str(c).zfill(6) for c in sh[code_col].astype(str)]
            # 沪主板号段：600/601/603/605（剔除 688/689 科创板、其他杂项）
            sh_codes = [c for c in codes if c.startswith(("600", "601", "603", "605"))]
            stocks += [f"{c}.SH" for c in sh_codes]
            logger.info("上交所主板 A 股: %d 只", len(sh_codes))
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            logger.warning("上交所列表获取失败（%s），2 秒后重试...", e)
            time.sleep(2.0)
    else:
        logger.error("上交所列表获取失败: %s", last_err)

    # 深交所 A 股列表（symbol='A股列表'，含主板+创业板，需过滤）
    for attempt in range(2):
        try:
            sz = ak.stock_info_sz_name_code(symbol="A股列表")
            code_col = _pick_code_col(sz, "A股代码", "证券代码")
            codes = [str(c).zfill(6) for c in sz[code_col].astype(str)]
            # 深主板号段：000/001/002/003（剔除 300/301 创业板）
            sz_codes = [c for c in codes if c.startswith(("000", "001", "002", "003"))]
            stocks += [f"{c}.SZ" for c in sz_codes]
            logger.info("深交所主板 A 股: %d 只", len(sz_codes))
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            logger.warning("深交所列表获取失败（%s），2 秒后重试...", e)
            time.sleep(2.0)
    else:
        logger.error("深交所列表获取失败: %s", last_err)

    # 去重保序
    seen: set[str] = set()
    stocks = [s for s in stocks if not (s in seen or seen.add(s))]
    return stocks


# ---------------------------------------------------------------------------
# 2. 断点续传检查
# ---------------------------------------------------------------------------

def has_full_coverage(
    con, stock_code: str, end_date: str, grace_days: int = 10,
) -> bool:
    """库中该股票最近数据是否已覆盖到截止日期（放宽 grace_days 天容忍接口滞后）。"""
    try:
        row = con.execute(
            "SELECT MAX(date) AS m, COUNT(*) AS n FROM stock_daily WHERE stock_code = ?",
            [stock_code],
        ).fetchone()
    except Exception:  # noqa: BLE001 表可能不存在
        return False
    if row is None or row[0] is None or (row[1] or 0) == 0:
        return False
    end = pd.to_datetime(end_date).date()
    last = row[0] if isinstance(row[0], date) else pd.to_datetime(row[0]).date()
    return (end - last).days <= grace_days


# ---------------------------------------------------------------------------
# 3. 多进程 worker
# ---------------------------------------------------------------------------

def _download_one(task: tuple) -> dict:
    """单个 worker：只从 akshare 下载一只股票的前复权日线，不碰 DuckDB。

    DuckDB 同一文件跨进程只允许一个写连接，且所有连接 read_only 配置必须一致；
    多进程并发写库必然冲突（"File is already open" / "different configuration"）。
    因此 worker 只做网络下载（真正瓶颈），DataFrame 回传主进程串行写库。

    返回 {code, status('ok'/'fail'), df | None, err}
    """
    code, start_date, end_date, adjust = task
    try:
        # 复用 UnifiedDataInterface 的下载方法（含腾讯源映射/复权/重试），但不连接 DuckDB
        fetcher = UnifiedDataInterface(duckdb_path=str(DB_PATH))
        df = fetcher._read_from_akshare(
            stock_code=code,
            start_date=start_date,
            end_date=end_date,
            period="1d",
            adjust=adjust,  # 前复权
        )
        if df is None or df.empty:
            return {"code": code, "status": "fail", "err": "无数据返回"}
        return {"code": code, "status": "ok", "df": df}
    except Exception as e:  # noqa: BLE001 单只失败不中断整体
        return {"code": code, "status": "fail", "err": str(e)}


# ---------------------------------------------------------------------------
# 4. 主流程
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    setup_logging()
    ap = argparse.ArgumentParser(description="沪深主板股票全量历史日线下载")
    ap.add_argument("--adjust", default='none', help="复权方式，front为qfq, back为hfq")
    ap.add_argument("--start", default="2001-01-01", help="起始日期（默认 2001-01-01）")
    ap.add_argument("--end", default="2026-08-19", help="截止日期（默认 2026-08-19）")
    ap.add_argument("--limit", type=int, default=0, help="只下载前 N 只（试跑用，0=全部）")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                    help=f"并行进程数（默认 {DEFAULT_WORKERS}，建议 2-4，上限 {MAX_WORKERS}）")
    ap.add_argument("--skip-update", action="store_true", help="下载完成后不启动增量更新服务")
    ap.add_argument("--duckdb-path", default=None, help="DuckDB 路径（默认 data/ohlcv.duckdb）")
    args = ap.parse_args(argv)

    adjust = args.adjust
    start_date = args.start
    end_date = args.end
    db_path = args.duckdb_path or str(DB_PATH)
    workers = max(1, min(args.workers, MAX_WORKERS))
    logger.info("=" * 70)
    logger.info("沪深主板全量下载 复权方式: %s | %s ~ %s | 库: %s | workers=%d",
                adjust, start_date, end_date, db_path, workers)
    logger.info("=" * 70)

    # 1. 股票列表
    stocks = get_main_board_stocks()
    if not stocks:
        logger.error("股票列表为空，无法下载")
        return 1
    if args.limit > 0:
        stocks = stocks[: args.limit]
    logger.info("本次扫描 %d 只主板股票（沪+深）", len(stocks))

    # 2. 主进程预扫描：排除已完整覆盖的股票，只派发待下载任务（避免多进程重复下载）
    probe = UnifiedDataInterface(duckdb_path=db_path)
    if not probe.connect(read_only=True):
        logger.error("DuckDB 连接失败")
        return 1
    tasks = []
    skipped_pre = 0
    for code in stocks:
        if has_full_coverage(probe.con, code, end_date):
            skipped_pre += 1
        else:
            tasks.append((code, start_date, end_date, adjust, db_path))
    probe.close()
    logger.info("待下载 %d 只 | 已完整跳过 %d 只", len(tasks), skipped_pre)
    if not tasks:
        logger.info("无需下载，全部已覆盖")
    else:
        logger.info("启动 %d 个下载进程...", workers)

    # 3. 并行下载（worker 只下载）+ 主进程串行写库
    failed: list[str] = []
    downloaded = 0
    skipped = skipped_pre
    t0 = time.time()
    done_count = 0

    if tasks:
        writer = UnifiedDataInterface(duckdb_path=db_path)
        if not writer.connect():  # 读写常驻连接，与 _save_to_duckdb 的写连接配置一致
            logger.error("DuckDB 连接失败")
            return 1

        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(_download_one, (code, start_date, end_date, adjust)): code for code, _, _, _, _ in tasks}
            for fut in as_completed(futures):
                done_count += 1
                r = fut.result()
                code = r["code"]
                if r["status"] == "ok":
                    # 主进程串行写库：无并发写，避免 DuckDB 单写者/配置冲突
                    try:
                        writer._save_to_duckdb(r["df"], code, "1d")
                        downloaded += 1
                        logger.info("[%d/%d] %s 完成：%d 条 (%s ~ %s)",
                                    done_count, len(tasks), code, len(r["df"]),
                                    r["df"].index.min().date(), r["df"].index.max().date())
                    except Exception as e:  # noqa: BLE001
                        logger.error("[%d/%d] %s 写库失败: %s", done_count, len(tasks), code, e)
                        failed.append(code)
                else:
                    logger.error("[%d/%d] %s 下载失败: %s", done_count, len(tasks), code, r.get("err"))
                    failed.append(code)

                # 定期输出进度（每 50 只）
                if done_count % 50 == 0:
                    elapsed = time.time() - t0
                    speed = done_count / elapsed
                    eta = (len(tasks) - done_count) / speed / 3600
                    logger.info("--- 进度 %d/%d | 已用 %.1f 分钟 | 预计剩余 %.1f 小时 ---",
                                done_count, len(tasks), elapsed / 60, eta)
        writer.close()

    # 4. 汇总
    logger.info("=" * 70)
    logger.info("下载完成：成功 %d | 跳过 %d | 失败 %d | 总耗时 %.1f 分钟",
                downloaded, skipped, len(failed), (time.time() - t0) / 60)
    if failed:
        fail_path = SCRIPTS_DIR / "data" / "download_failed.txt"
        fail_path.write_text("\n".join(failed), encoding="utf-8")
        logger.warning("失败 %d 只，列表已写入 %s（可重跑续传）", len(failed), fail_path)

    # 5. 启动增量更新服务
    if not args.skip_update:
        logger.info("启动 auto_data_update 增量更新服务（每日 15:30 自动补当日数据）...")
        try:
            from data.auto_data_update import AutoDataUpdater
            updater = AutoDataUpdater(update_time="15:30")
            updater.start()
            logger.info("增量更新服务已启动（后台运行，Ctrl+C 停止）")
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("收到停止信号，增量更新服务已停止")
        except Exception as e:  # noqa: BLE001
            logger.error("增量更新服务启动失败: %s", e)
            return 2
    else:
        logger.info("--skip-update，不启动增量更新服务")

    return 0


if __name__ == "__main__":
    sys.exit(main())
