# -*- coding: utf-8 -*-
"""
定时自动数据补充模块（增量版 · 多线程 fetch）
实现每日收盘后自动更新数据的功能

参考文档：duckdb.docx
定时数据补充模块：
通过内置的定时补充功能，你可以设定在每日收盘后（例如 15:30）自动运行补数任务。
系统会智能判断当前是否为交易日：
如果是，则自动拉取当日最新行情并入库；
如果是非交易日，则自动跳过。

核心逻辑（2026-08-31 重写）：
  对库中每只股票：
    1. 查 stock_daily 中该股票最后一条记录的日期 last_date
    2. 用 akshare（腾讯源，非东财）拉取 (last_date, 今日] 的日线
    3. 增量写回 DuckDB（_save_to_duckdb 按日期区间 DELETE+INSERT，幂等）

并发策略（与 download.py 同思路）：
  - fetch 阶段多线程并行（下载是 I/O 密集，GIL 影响小；腾讯接口有 0.3s 限速，
    默认 4 线程 ≈ 10 req/s，实测需控制在 2-4，过多会触发接口限流）
  - 写库阶段单线程串行（DuckDB 同一文件单写者，跨线程并发写必然冲突；
    _save_to_duckdb 走连接池写锁，主线程串行调用即安全）

复权方式由 adjust 参数控制，必须与全量下载（download.py --adjust）一致，
否则增量数据与历史序列断裂（默认 back=后复权，与 download.py 一致）。

用法：
  e:/code/venv/Scripts/python.exe scripts/data/auto_data_update.py --once            # 手动跑一次增量更新
  e:/code/venv/Scripts/python.exe scripts/data/auto_data_update.py --once --limit 5  # 试跑前 5 只
  e:/code/venv/Scripts/python.exe scripts/data/auto_data_update.py --start           # 启动定时服务（每日 15:30）
  e:/code/venv/Scripts/python.exe scripts/data/auto_data_update.py --once --fetch-workers 2  # 调低并发防限流
"""

import logging
import sys
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 保证 `from data import ...`（scripts/ 下的 data 包）可导入
SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import duckdb
import pandas as pd

from parse import HFQ_DB
from universe_duck_db import UnifiedDataInterface
from smart_data_detector import TradingCalendar

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_auto_updater.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 多线程 fetch 默认并发数（腾讯接口实测单进程约 3.5 req/s，线程过多易限流）
DEFAULT_FETCH_WORKERS = 4
MAX_FETCH_WORKERS = 8


class AutoDataUpdater:
    """
    自动数据更新器（增量版 · 多线程 fetch + 单线程写库）

    功能：
    1. 定时任务（每日收盘后自动运行）
    2. 智能判断交易日
    3. 增量更新：从库中每只股票的最后日期拉取至今日并入库
    4. 支持后台运行与手动触发
    """

    def __init__(self,
                 duckdb_path: str = None,
                 update_time: str = '15:30',
                 adjust: str = 'back',
                 start_date: str = '2001-01-01',
                 fetch_workers: int = DEFAULT_FETCH_WORKERS):
        """
        初始化自动更新器

        Args:
            duckdb_path: DuckDB 数据库路径
            update_time: 每日更新时间（默认 15:30，收盘后）
            adjust: 复权方式（必须与全量下载一致；back=后复权，front=前复权，none=不复权）
            start_date: 库中无该股票记录时的起始拉取日期（默认 2001-01-01）
            fetch_workers: fetch 阶段并发线程数（默认 4，过多易触发腾讯接口限流）
        """
        if duckdb_path is None:
            duckdb_path = HFQ_DB
        self.duckdb_path = str(duckdb_path)
        self.update_time = update_time
        self.adjust = adjust
        self.start_date = start_date
        self.fetch_workers = max(1, min(fetch_workers, MAX_FETCH_WORKERS))
        self.calendar = TradingCalendar()
        self.running = False
        self.thread = None
        self._fetcher = None  # UnifiedDataInterface（延迟初始化，仅主线程写库用）

        # 统计信息
        self.last_update_time = None
        self.last_update_status = None
        self.total_updates = 0

    # ------------------------------------------------------------------
    # 数据源（akshare 腾讯源，复用 universe_duck_db 的下载/写库逻辑）
    # ------------------------------------------------------------------

    @property
    def fetcher(self) -> UnifiedDataInterface:
        """延迟初始化 UnifiedDataInterface（只用于写库，不建常驻连接）。"""
        if self._fetcher is None:
            self._fetcher = UnifiedDataInterface(duckdb_path=self.duckdb_path)
            logger.info("UnifiedDataInterface 初始化完成（%s, adjust=%s）", self.duckdb_path, self.adjust)
        return self._fetcher

    def _get_stock_last_dates(self) -> Dict[str, Optional[date]]:
        """一次查询取全量 {stock_code: 库中最后交易日}，无记录为 None。"""
        con = duckdb.connect(self.duckdb_path, read_only=True)
        try:
            df = con.execute("""
                SELECT stock_code, MAX(date) AS last_date
                FROM stock_daily
                WHERE period = '1d'
                GROUP BY stock_code
                ORDER BY stock_code
            """).fetchdf()
        finally:
            con.close()
        if df.empty:
            return {}
        result: Dict[str, Optional[date]] = {}
        for _, row in df.iterrows():
            d = row['last_date']
            result[row['stock_code']] = d.date() if isinstance(d, datetime) else (
                d if isinstance(d, date) else pd.to_datetime(d).date()
            )
        return result

    # ------------------------------------------------------------------
    # 交易日判断（保留原逻辑）
    # ------------------------------------------------------------------

    def is_trading_day(self, check_date: date = None) -> bool:
        """判断是否为交易日"""
        if check_date is None:
            check_date = date.today()
        return self.calendar.is_trading_day(check_date)

    def should_update_today(self) -> bool:
        """
        判断今天是否需要更新数据

        条件：
        1. 是交易日
        2. 当前时间已过设定时间
        3. 今天的数据还没有更新过
        """
        today = date.today()

        if not self.is_trading_day(today):
            logger.info(f"今天 {today} 不是交易日，跳过更新")
            return False

        now = datetime.now()
        update_hour, update_minute = map(int, self.update_time.split(':'))
        update_time_today = datetime.combine(today, dt_time(update_hour, update_minute))

        if now < update_time_today:
            logger.info(f"未到设定更新时间 {self.update_time}，当前时间 {now.strftime('%H:%M')}")
            return False

        if self.last_update_time == today:
            logger.info(f"今天 {today} 已更新过，跳过")
            return False

        return True

    # ------------------------------------------------------------------
    # fetch（多线程 worker，只下载不碰 DuckDB）
    # ------------------------------------------------------------------

    def _fetch_one(self, stock_code: str, last_date: Optional[date]) -> Tuple[str, Optional[pd.DataFrame], str]:
        """
        线程 worker：只从 akshare 下载一只股票的增量日线，不写 DuckDB。

        DuckDB 同一文件只允许一个写连接（跨线程并发写必然冲突），
        因此 worker 只做网络下载（真正瓶颈），DataFrame 回传主线程串行写库。

        Returns:
            (stock_code, df | None, message)
            df 为 None 表示无新数据或失败（message 说明原因）
        """
        try:
            # 每线程独立 fetcher 实例（不共享状态；不建 DuckDB 连接）
            fetcher = UnifiedDataInterface(duckdb_path=self.duckdb_path)

            if last_date is None:
                start = self.start_date  # 库中无记录：从起始日期全量拉
            else:
                start = (last_date + timedelta(days=1)).strftime('%Y-%m-%d')
            end = date.today().strftime('%Y-%m-%d')

            if start > end:
                return (stock_code, None, f'已是最新（{last_date}），无需更新')

            df = fetcher._read_from_akshare(
                stock_code=stock_code,
                start_date=start,
                end_date=end,
                period='1d',
                adjust=self.adjust,
            )

            if df is None or df.empty:
                return (stock_code, None, f'无新数据（{start} ~ {end}）')  # 停牌/新上市前，不算失败

            return (stock_code, df, f'下载成功 {len(df)} 条（{df.index.min().date()} ~ {df.index.max().date()}）')

        except Exception as e:  # noqa: BLE001 单只失败不中断整体
            return (stock_code, None, f'下载失败: {e}')

    def _save_one(self, stock_code: str, df: pd.DataFrame) -> str:
        """主线程串行写库（_save_to_duckdb 内部走连接池写锁，幂等）。"""
        self.fetcher._save_to_duckdb(df, stock_code, '1d')
        return f'{len(df)} 条（{df.index.min().date()} ~ {df.index.max().date()}）'

    # ------------------------------------------------------------------
    # 增量更新单只/全量股票
    # ------------------------------------------------------------------

    def update_single_stock(self, stock_code: str, last_date: Optional[date] = None) -> Dict:
        """
        单只股票增量更新（下载 + 写库，串行版；供单只调用/调试用）。

        Args:
            stock_code: 股票代码（如 '600519.SH'）
            last_date: 库中该股票最后交易日；None 表示库中无记录（从 start_date 全量拉）
        """
        result = {
            'stock_code': stock_code,
            'success': False,
            'message': '',
            'records': 0,
            'start_date': None,
            'end_date': None,
        }
        try:
            code, df, msg = self._fetch_one(stock_code, last_date)
            result['message'] = msg
            if df is not None:
                self._save_one(code, df)
                result['success'] = True
                result['records'] = len(df)
                result['start_date'] = df.index.min().strftime('%Y-%m-%d')
                result['end_date'] = df.index.max().strftime('%Y-%m-%d')
            else:
                # 无新数据不算失败；下载失败（msg 含"下载失败"）算失败
                result['success'] = '下载失败' not in msg
            logger.info(f"{stock_code}: {result['message']}")
        except Exception as e:  # noqa: BLE001
            result['message'] = f'更新失败: {e}'
            logger.error(f"{stock_code}: {result['message']}")
        return result

    def update_all_stocks(self, stock_codes: List[str] = None) -> Dict:
        """
        增量更新所有股票：多线程 fetch + 主线程串行写库。

        Args:
            stock_codes: 要更新的股票列表，None 表示更新全部（库中所有股票）

        Returns:
            更新结果汇总
        """
        logger.info("=" * 60)
        logger.info("开始自动数据更新（增量 · fetch_workers=%d）", self.fetch_workers)
        logger.info("=" * 60)

        # 1. 一次查询取全量最后日期
        last_dates = self._get_stock_last_dates()
        logger.info(f"库中共 {len(last_dates)} 只股票（含日期信息）")

        if stock_codes is None:
            stock_codes = sorted(last_dates.keys())
        if not stock_codes:
            logger.info("库中无股票，跳过更新")
            return {'total': 0, 'success': 0, 'failed': 0, 'skipped': 0, 'new_records': 0, 'results': []}

        # 2. 剔除已最新的（不发起请求），只提交待更新任务
        tasks = []
        skipped = 0
        for code in stock_codes:
            last_date = last_dates.get(code)
            if last_date is not None and last_date >= date.today():
                skipped += 1
            else:
                tasks.append((code, last_date))
        logger.info("待更新 %d 只 | 已是最新跳过 %d 只", len(tasks), skipped)
        if not tasks:
            logger.info("无需更新")
            return {'total': len(stock_codes), 'success': 0, 'failed': 0, 'skipped': skipped,
                    'new_records': 0, 'results': []}

        # 3. 多线程 fetch（下载，不碰 DuckDB）+ 主线程串行写库
        results = []
        success_count = 0
        failed_count = 0
        new_records = 0
        t0 = time.time()
        done_count = 0

        with ThreadPoolExecutor(max_workers=self.fetch_workers) as ex:
            futures = {ex.submit(self._fetch_one, code, last): (code, last)
                       for code, last in tasks}
            empty_count = 0
            for fut in as_completed(futures):
                done_count += 1
                code, last_date = futures[fut]
                try:
                    _, df, msg = fut.result()
                    result = {'stock_code': code, 'success': False, 'message': msg,
                              'records': 0, 'start_date': None, 'end_date': None}
                    if df is not None:
                        # 主线程串行写库：无并发写，避免 DuckDB 单写者冲突
                        try:
                            saved = self._save_one(code, df)
                            result['success'] = True
                            result['records'] = len(df)
                            result['start_date'] = df.index.min().strftime('%Y-%m-%d')
                            result['end_date'] = df.index.max().strftime('%Y-%m-%d')
                            result['message'] = f'写库成功：{saved}'
                            success_count += 1
                            new_records += len(df)
                        except Exception as e:  # noqa: BLE001
                            result['message'] = f'写库失败: {e}'
                            failed_count += 1
                    else:
                        # 无新数据/已最新不算失败；下载失败算失败
                        if '下载失败' in msg:
                            failed_count += 1
                        else:
                            if df.empty:
                                empty_count += 1
                    results.append(result)
                    if done_count % 200 == 0 or done_count == len(tasks):
                        elapsed = time.time() - t0
                        rate = done_count / elapsed if elapsed > 0 else 0
                        eta = (len(tasks) - done_count) / rate / 60 if rate > 0 else 0
                        logger.info("--- 进度 %d/%d | 成功 %d | 空数据 %d | 失败 %d | 新增 %d 条 | 已用 %.1f 分 | 预计剩 %.1f 分 ---",
                                    done_count, len(tasks), success_count, empty_count, failed_count,
                                    new_records, elapsed / 60, eta)
                except Exception as e:  # noqa: BLE001 worker 自身异常
                    failed_count += 1
                    results.append({'stock_code': code, 'success': False,
                                    'message': f'worker 异常: {e}', 'records': 0,
                                    'start_date': None, 'end_date': None})

        # 4. 更新统计信息
        self.last_update_time = date.today()
        self.last_update_status = 'success' if failed_count == 0 else 'partial'
        self.total_updates += 1

        # 5. 打印汇总
        logger.info("=" * 60)
        logger.info("更新完成")
        logger.info(f"总计: {len(stock_codes)} 只")
        logger.info(f"成功: {success_count} | 空数据 {empty_count} | 失败: {failed_count} | 已是最新跳过: {skipped}")
        logger.info(f"新增记录: {new_records} 条 | 总耗时 {time.time() - t0:.1f} 秒")
        logger.info("=" * 60)

        return {
            'total': len(stock_codes),
            'success': success_count,
            'failed': failed_count,
            'skipped': skipped,
            'new_records': new_records,
            'results': results,
        }

    # ------------------------------------------------------------------
    # 定时服务（保留原逻辑）
    # ------------------------------------------------------------------

    def run_update_task(self):
        """执行定时更新任务"""
        try:
            logger.info("定时任务触发")

            if not self.should_update_today():
                return

            self.update_all_stocks()

        except Exception as e:
            logger.error(f"更新任务执行失败: {e}", exc_info=True)

    def start(self):
        """启动定时更新服务"""
        import schedule
        import threading

        if self.running:
            logger.warning("定时更新服务已在运行")
            return

        logger.info(f"启动定时更新服务，更新时间: {self.update_time}")

        # 设置定时任务
        schedule.every().day.at(self.update_time).do(self.run_update_task)

        # 启动后台线程
        self.running = True
        self.thread = threading.Thread(target=self._run_scheduler, daemon=True)
        self.thread.start()

        logger.info("定时更新服务已启动（后台运行）")

    def _run_scheduler(self):
        """运行调度器（在后台线程中）"""
        import schedule

        while self.running:
            schedule.run_pending()
            time.sleep(60)  # 每分钟检查一次

    def stop(self):
        """停止定时更新服务"""
        import schedule

        logger.info("停止定时更新服务")
        self.running = False

        if self.thread:
            self.thread.join(timeout=5)
            self.thread = None

        schedule.clear()

    def get_status(self) -> Dict:
        """获取更新服务状态"""
        return {
            'running': self.running,
            'update_time': self.update_time,
            'adjust': self.adjust,
            'fetch_workers': self.fetch_workers,
            'last_update': str(self.last_update_time) if self.last_update_time else None,
            'last_status': self.last_update_status,
            'total_updates': self.total_updates,
            'is_trading_day': self.is_trading_day(),
            'should_update': self.should_update_today()
        }

    def manual_update(self, stock_codes: List[str] = None) -> Dict:
        """手动触发更新（用于测试/手动补数）"""
        logger.info("手动触发数据更新")
        return self.update_all_stocks(stock_codes)


# ------------------------------------------------------------------
# 入口
# ------------------------------------------------------------------

def main(argv: List[str] = None) -> int:
    """命令行入口：
    --start          启动定时服务（每日 update_time 自动增量更新）
    --once           手动跑一次增量更新（默认）
    --adjust         复权方式（默认 back，需与 download.py 一致）
    --fetch-workers  多线程 fetch 并发数（默认 4，过高易触发腾讯接口限流）
    --limit N        只更新前 N 只（试跑用）
    """
    import argparse

    ap = argparse.ArgumentParser(description="DuckDB 行情库增量更新（akshare 腾讯源，多线程 fetch）")
    ap.add_argument("--start", action="store_true", help="启动定时服务（默认 15:30 每日一次）")
    ap.add_argument("--once", action="store_true", help="立即执行一次增量更新（默认行为）")
    ap.add_argument("--adjust", default="back",
                    help="复权方式：back=后复权(默认)/front=前复权/none=不复权，需与 download.py 一致")
    ap.add_argument("--fetch-workers", type=int, default=DEFAULT_FETCH_WORKERS,
                    help=f"多线程 fetch 并发数（默认 {DEFAULT_FETCH_WORKERS}，上限 {MAX_FETCH_WORKERS}）")
    ap.add_argument("--limit", type=int, default=0, help="只更新前 N 只股票（试跑用，0=全部）")
    ap.add_argument("--duckdb-path", default=None, help="DuckDB 路径（默认 data/ohlcv_hfq.duckdb）")
    ap.add_argument("--update-time", default="15:30", help="定时更新时间（默认 15:30）")
    args = ap.parse_args(argv)

    updater = AutoDataUpdater(
        duckdb_path=args.duckdb_path,
        update_time=args.update_time,
        adjust=args.adjust,
        fetch_workers=args.fetch_workers,
    )

    if args.start:
        logger.info("=" * 60)
        logger.info("启动自动数据更新服务（增量）")
        logger.info("=" * 60)
        try:
            updater.start()
            logger.info("服务已启动，按 Ctrl+C 停止")
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("\n收到停止信号")
            updater.stop()
            logger.info("服务已停止")
        return 0

    # --once（默认）：立即增量更新一次
    stocks = None
    if args.limit > 0:
        last_dates = updater._get_stock_last_dates()
        stocks = sorted(last_dates.keys())[: args.limit]
        logger.info("试跑模式：只更新前 %d 只", args.limit)
    updater.manual_update(stocks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
