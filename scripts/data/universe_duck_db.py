#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一数据接口
实现DuckDB和akshare数据源的统一管理
优先使用DuckDB本地数据，自动回退到akshare在线数据（历史日线），并自动保存到DuckDB

akshare 无需券商账号/客户端，直接通过公开接口获取 A 股历史日线（不使用东方财富接口）：
  - 股票/指数: ak.stock_zh_a_hist_tx（腾讯；volume 已统一为股，amount 为元）
  - ETF:       ak.fund_etf_hist_sina（新浪；无复权/无成交额）
存储策略：DuckDB 只落库原始不复权日线；复权数据按需在线获取（不落库），
与旧 QMT API 方案保持一致，避免复权/不复权数据混存污染。

注意：akshare 日线接口仅支持 period='1d'；分钟线/tick 需其他数据源。
参考文档：docs/DUCKDB_COMPARISON_ANALYSIS.md
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, List, Dict
from datetime import datetime, timedelta
from pathlib import Path
import sys
import warnings
from parse import HFQ_DB

import logging

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

# 兼容两种运行方式：`python scripts/data/build_ohlcv_db.py` 直接运行，
# 或作为 data 包成员被其他模块导入。两者取其一，失败再换另一条路径。
try:
    from data.duckdb_connection_pool import get_db_manager  # noqa: F401
except ImportError:  # 直接运行脚本时 data 包不在 sys.path 上
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from duckdb_connection_pool import get_db_manager  # noqa: F401

class UnifiedDataInterface:
    """
    统一数据接口

    功能：
    1. 优先从DuckDB读取原始数据
    2. 如无数据或数据不全，使用akshare在线获取（无需券商账号）
    3. 获取后自动保存到DuckDB（仅不复权原始数据）
    4. 智能检测缺失数据
    5. 复权数据通过 akshare 按需在线获取（qfq/hfq），不落库
    """

    def __init__(self, duckdb_path: str = None):
        """
        初始化统一数据接口

        Args:
            duckdb_path: DuckDB数据库路径
        """
        if duckdb_path is None:
            duckdb_path = HFQ_DB
        self.duckdb_path = duckdb_path
        self.con = None
        self.ak_available = False
        self._tables_initialized = False  # 记录表是否已初始化
        self.db_manager = None  # 使用连接池管理器

        # 尝试导入DuckDB
        try:
            import duckdb
            self.duckdb_available = True
            logger.info("[INFO] DuckDB 可用")
        except ImportError:
            self.duckdb_available = False
            logger.warning("[WARNING] DuckDB 不可用，将仅使用akshare在线数据")

        # 尝试导入 akshare（在线数据源，无需券商账号）
        try:
            import akshare as ak  # noqa: F401
            self.ak_available = True
            logger.info("[INFO] akshare 可用")
        except ImportError:
            self.ak_available = False
            logger.warning("[WARNING] akshare 不可用，将仅能读取本地 DuckDB 数据")

        # akshare 接口限速：每次请求后的休眠秒数（腾讯接口按年循环请求，高频访问易被限流）
        self.ak_sleep = 0.3

    def connect(self, read_only: bool = False):
        """
        连接DuckDB数据库（使用连接池管理器）

        Args:
            read_only: 是否只读模式（首次建表需要写权限）

        修复：首次使用时允许写模式以创建表
        """
        if not self.duckdb_available:
            return False

        try:
            # 使用连接池管理器（解决并发冲突）
            if self.db_manager is None:
                self.db_manager = get_db_manager(self.duckdb_path)

            # 获取连接（注意：这里获取的是非上下文管理器的连接）
            # 为了兼容现有代码，我们这里仍保持self.con
            import duckdb
            from pathlib import Path

            # 确保目录存在
            Path(self.duckdb_path).parent.mkdir(parents=True, exist_ok=True)

            # 首次运行：库文件不存在时，先用写连接建库建表，再回到只读连接
            if not Path(self.duckdb_path).exists():
                with self.db_manager.get_write_connection() as con:
                    self._ensure_tables_exist_with_con(con)
                logger.info("[INFO] DuckDB 首次初始化完成（已创建 stock_daily 表）")

            # 统一使用读写连接：DuckDB 要求同一库文件的所有连接配置一致，
            # 读写连接与连接池的写连接配置相同（read_only=False + 默认 PRAGMA），
            # 否则写连接会被拒绝（"Can't open a connection ... with a different
            # configuration"）。读写并发安全由连接池内部的写锁保证。
            self.con = duckdb.connect(self.duckdb_path, read_only=read_only)

            logger.info("[INFO] DuckDB 连接成功")
            return True
        except Exception as e:
            logger.error(f"[ERROR] DuckDB 连接失败: {e}")
            self.con = None
            return False

    def _ensure_tables_exist(self):
        """确保所有必需的表都存在

        修复：只读模式下跳过创建表，假设表已存在
        """
        if not self.con or self._tables_initialized:
            return

        # 只读模式下不能创建表，跳过并标记为已初始化
        # 假设表已经通过其他方式创建
        self._tables_initialized = True
        return

    def get_stock_data(
        self,
        stock_code: str,
        start_date: str,
        end_date: str,
        period: str = '1d',
        adjust: str = 'None',
        auto_save: bool = True,
        local_only: bool = False
    ) -> pd.DataFrame:
        """
        获取股票数据（统一入口）

        修复：首次使用时自动创建表

        数据获取策略：
        1. 优先从DuckDB读取（原始不复权日线）
        2. 如DuckDB无数据或数据不全，使用akshare在线获取（当local_only=False时）
        3. 获取后自动保存到DuckDB（当auto_save=True时，仅 adjust='none'）
        4. 复权数据（adjust != 'none'）始终在线获取，不落库

        Args:
            stock_code: 股票代码（如 '511380.SH'）
            start_date: 开始日期（'YYYY-MM-DD'）
            end_date: 结束日期（'YYYY-MM-DD'）
            period: 数据周期（'1d'=日线, '1m'=分钟, '5m'=5分钟, 'tick'=tick）
            adjust: 复权类型（'none'=不复权, 'front'=前复权, 'back'=后复权,
                                 'geometric_front'=等比前复权, 'geometric_back'=等比后复权）
            auto_save: 是否自动保存到DuckDB
            local_only: 是否只从本地DuckDB读取（不触发在线获取）

        Returns:
            DataFrame: 包含 OHLCV 数据
        """
        logger.info(f"\n[获取数据] {stock_code} | {start_date} ~ {end_date} | {period} | {adjust}")

        # 确保数据库已连接
        if self.duckdb_available and self.con is None:
            self.connect(read_only=True)

        # 确保表存在（修复首次使用问题）
        self._ensure_tables_exist()

        # Step 1: 从DuckDB读取原始不复权数据（复权数据由 akshare 在线获取，不落库）
        data = None
        if self.duckdb_available and self.con:
            data = self._read_from_duckdb(stock_code, start_date, end_date, period, 'none')
            if data is not None and not data.empty:
                logger.info(f"  [OK] 从DuckDB获取成功 {len(data)} 条记录 [股票:{stock_code}]")

        # Step 2: 复权数据走「本地优先 + 缺失补齐」；复权数据直接在线获取
        if adjust != 'none':
            need_download = False
            if data is None or data.empty:
                logger.info(f"  → DuckDB 无数据，需要从 akshare 获取")
                need_download = True
            else:
                # 检查是否有缺失
                missing_days = self._check_missing_trading_days(data, start_date, end_date)
                if missing_days > 0:
                    logger.info(f"  → DuckDB 数据不完整（缺失 {missing_days} 个交易日），需要补充")
                    need_download = True

            # Step 3: 如需下载，使用akshare获取（仅在local_only=False时）
            if need_download:
                # 如果设置为只读取本地数据，则不进行在线获取
                if local_only:
                    logger.info(f"  [INFO] local_only=True，跳过在线获取，仅返回本地已有数据")
                    return data if data is not None else pd.DataFrame()

                if not self.ak_available:
                    logger.error(f"  [ERROR] akshare 不可用，无法获取在线数据（pip install akshare）")
                    return data if data is not None else pd.DataFrame()

                logger.info(f"  → 从 akshare 获取在线数据...")
                ak_data = self._read_from_akshare(stock_code, start_date, end_date, period, adjust)

                if ak_data is None or ak_data.empty:
                    logger.error(f"  [ERROR] akshare 数据获取失败")
                    return data if data is not None else pd.DataFrame()

                logger.debug(f"  [DEBUG] akshare返回 {len(ak_data)} 条记录")

                # 合并数据（DuckDB有的就用，没有的补充）
                if data is not None and not data.empty:
                    logger.info(f"  → 合并 DuckDB 和 akshare 数据...")
                    logger.debug(f"  [DEBUG] 合并前 - DuckDB: {len(data)}条, akshare: {len(ak_data)}条")
                    try:
                        merged_data = self._merge_data(data, ak_data)
                        logger.debug(f"  [DEBUG] 合并后: {len(merged_data)}条")
                        data = merged_data
                    except Exception as e:
                        logger.error(f"  [ERROR] 合并失败: {e}")
                        import traceback
                        traceback.print_exc()
                        # 降级：只使用akshare数据
                        data = ak_data
                else:
                    data = ak_data

                # Step 4: 保存原始数据到DuckDB
                if auto_save and self.duckdb_available and self.con:
                    logger.info(f"  → 保存数据到 DuckDB...")
                    self._save_to_duckdb(data, stock_code, period)
                    logger.info(f"  [OK] 数据已保存到 DuckDB")
            else:
                logger.info(f"  [OK] 从 DuckDB 读取成功（{len(data)} 条记录）")
        else:
            # 复权数据：akshare 按需在线获取（与旧 QMT API 方案一致——库中只存原始不复权数据）
            if local_only:
                logger.warning(f"  [WARN] local_only=True 时无法提供复权数据（库中仅存不复权），返回原始数据")
                return data if data is not None else pd.DataFrame()

            if not self.ak_available:
                logger.error(f"  [ERROR] akshare 不可用，无法获取复权数据（pip install akshare）")
                return data if data is not None else pd.DataFrame()

            logger.info(f"  → 从 akshare 获取复权数据 (adjust={adjust})...")
            ak_data = self._read_from_akshare(stock_code, start_date, end_date, period, adjust)
            if ak_data is None or ak_data.empty:
                logger.warning(f"  [WARN] akshare 复权数据获取失败，降级返回本地原始数据")
                return data if data is not None else pd.DataFrame()
            return ak_data

        return data

    def _read_from_duckdb(
        self,
        stock_code: str,
        start_date: str,
        end_date: str,
        period: str,
        adjust: str
    ) -> Optional[pd.DataFrame]:
        """从DuckDB读取数据 - 修复版（添加表存在性检查）"""
        try:
            # 确定表名
            table_map = {
                '1d': 'stock_daily',
                '1m': 'stock_1m',
                '5m': 'stock_5m',
                'tick': 'stock_tick'
            }
            table_name = table_map.get(period, 'stock_daily')

            # 检查表是否存在（修复首次使用问题）
            table_exists = self.con.execute(f"""
                SELECT COUNT(*) FROM information_schema.tables
                WHERE table_name = '{table_name}'
            """).fetchone()[0] > 0

            if not table_exists:
                logger.info(f"  [INFO] 表 {table_name} 不存在，返回空数据")
                return None

            # 确定列名（根据复权类型）
            if adjust == 'none':
                price_cols = ['open', 'high', 'low', 'close']
            elif adjust == 'front':
                price_cols = ['open_front', 'high_front', 'low_front', 'close_front']
            elif adjust == 'back':
                price_cols = ['open_back', 'high_back', 'low_back', 'close_back']
            elif adjust == 'geometric_front':
                price_cols = ['open_geometric_front', 'high_geometric_front',
                            'low_geometric_front', 'close_geometric_front']
            elif adjust == 'geometric_back':
                price_cols = ['open_geometric_back', 'high_geometric_back',
                            'low_geometric_back', 'close_geometric_back']
            else:
                price_cols = ['open', 'high', 'low', 'close']

            # 构建SQL
            sql = f"""
                SELECT
                    stock_code,
                    date as datetime,
                    {price_cols[0]} as open,
                    {price_cols[1]} as high,
                    {price_cols[2]} as low,
                    {price_cols[3]} as close,
                    volume,
                    amount
                FROM {table_name}
                WHERE stock_code = '{stock_code}'
                    AND date >= '{start_date}'
                    AND date <= '{end_date}'
                ORDER BY date
            """

            # 执行查询
            df = self.con.execute(sql).df()

            if not df.empty:
                # 转换datetime列
                df['datetime'] = pd.to_datetime(df['datetime'])
                df.set_index('datetime', inplace=True)
                df.index.name = 'datetime'  # 明确命名索引

                # 删除全为NaN的列（某些复权类型可能不存在）
                df = df.dropna(axis=1, how='all')

            return df

        except Exception as e:
            # 可能是表不存在或列不存在
            return None

    @staticmethod
    def _split_akshare_symbol(stock_code: str) -> tuple[str, str, str]:
        """拆分股票代码为 (akshare_symbol, 后缀, 品种类型)

        akshare 各接口要求不带交易所后缀的 6 位代码，不同品种走不同接口：
          - 指数: .SH 以 000 开头（上证指数 000001 等）、.SZ 以 399 开头
          - ETF:  .SH 51/56/58 开头、.SZ 15/16 开头
          - 股票: 其余 A 股代码（主板/科创/创业）
          - bj:    北交所（akshare 日线接口暂不支持，返回后由调用方报错）

        Examples:
            '600519.SH' → ('600519', 'SH', 'stock')
            '511380.SH' → ('511380', 'SH', 'etf')
            '000001.SH' → ('000001', 'SH', 'index')   # 上证指数
            '000001.SZ' → ('000001', 'SZ', 'stock')   # 平安银行
        """
        code = stock_code.strip().upper()
        if '.' in code:
            symbol, suffix = code.split('.', 1)
        else:
            symbol, suffix = code, ''

        if suffix == 'SH' and symbol.startswith('000'):
            kind = 'index'
        elif suffix == 'SZ' and symbol.startswith('399'):
            kind = 'index'
        elif suffix == 'SH' and symbol.startswith(('51', '56', '58')):
            kind = 'etf'
        elif suffix == 'SZ' and symbol.startswith(('15', '16')):
            kind = 'etf'
        elif symbol.startswith(('4', '8')):
            kind = 'bj'
        else:
            kind = 'stock'
        return symbol, suffix, kind

    def _read_from_akshare(
        self,
        stock_code: str,
        start_date: str,
        end_date: str,
        period: str,
        adjust: str = 'none'
    ) -> Optional[pd.DataFrame]:
        """从akshare读取历史日线数据（腾讯/新浪源，无需券商账号，不使用东方财富接口）

        数据源：
          - 股票/指数: ak.stock_zh_a_hist_tx（腾讯；volume 已统一为股，amount 为元）
          - ETF:       ak.fund_etf_hist_sina（新浪；全量历史，本地按日期截取）

        复权参数映射（等比复权自动降级）：
          none            → ''（不复权）
          front           → 'qfq'（前复权）
          back            → 'hfq'（后复权）
          geometric_front → 'qfq'（等比前复权降级为普通前复权）
          geometric_back  → 'hfq'（等比后复权降级为普通后复权）

        已知限制：
          - 指数无复权数据（请求复权时自动按不复权处理）
          - 新浪 ETF 接口无复权、无成交额（amount 置 NaN）

        返回 DataFrame：date 索引（'date' 名），列 stock_code/open/high/low/close/volume/amount。
        """
        if period != '1d':
            logger.error(f"  [ERROR] akshare 数据源仅支持 period='1d' 日线，收到: {period}")
            return None

        import time

        symbol, suffix, kind = self._split_akshare_symbol(stock_code)

        adjust_map = {
            'none': '',
            'front': 'qfq',
            'back': 'hfq',
            'geometric_front': 'qfq',
            'geometric_back': 'hfq',
        }
        if adjust not in adjust_map:
            logger.warning(f"    [WARN] 未知复权类型 {adjust}，按不复权处理")
        adjust_ak = adjust_map.get(adjust, '')
        if adjust.startswith('geometric'):
            logger.warning(f"    [WARN] 等比复权不支持，已降级为普通复权（{adjust} → {adjust_ak}）")

        if kind == 'bj':
            logger.error(f"  [ERROR] 腾讯日线接口暂不支持北交所代码: {stock_code}")
            return None

        if kind == 'index' and adjust != 'none':
            logger.warning(f"    [WARN] 指数无复权数据，{stock_code} 按不复权处理")
            adjust_ak = ''

        try:
            import akshare as ak
        except ImportError:
            logger.error("  [ERROR] akshare 未安装（pip install akshare）")
            return None

        # 失败后重试一次（2 秒后）
        last_err: Optional[Exception] = None
        df = None
        for attempt in range(2):
            try:
                logger.debug(f"    [DEBUG] _read_from_akshare: {stock_code} kind={kind} adjust={adjust_ak} "
                             f"{start_date} ~ {end_date} (attempt={attempt + 1})")
                if kind == 'etf':
                    # 新浪 ETF 日线：无复权、无成交额、返回全量历史，本地截取
                    if adjust != 'none':
                        logger.warning(f"    [WARN] 新浪 ETF 接口不支持复权，{stock_code} 按不复权返回")
                    sina_symbol = f"{'sh' if suffix == 'SH' else 'sz'}{symbol}"
                    df = ak.fund_etf_hist_sina(symbol=sina_symbol)
                else:
                    # 股票/指数共用腾讯日线接口（日期参数需带 '-'）
                    tx_symbol = f"{'sh' if suffix == 'SH' else 'sz'}{symbol}"
                    df = ak.stock_zh_a_hist_tx(symbol=tx_symbol, start_date=start_date,
                                               end_date=end_date, adjust=adjust_ak)
                break
            except Exception as e:
                last_err = e
                if attempt == 0:
                    logger.warning(f"    [WARN] akshare 请求失败（{e}），2 秒后重试...")
                    time.sleep(2.0)
                    continue
        else:
            logger.error(f"  [ERROR] akshare 数据获取失败 [{stock_code}]: {last_err}")
            return None

        time.sleep(self.ak_sleep)  # 限速

        if df is None or df.empty:
            logger.warning(f"    [WARN] akshare返回数据为空: {stock_code}")
            return None

        # 新浪 ETF 返回全量历史，本地按请求区间截取
        if kind == 'etf':
            lo = pd.to_datetime(start_date).date()
            hi = pd.to_datetime(end_date).date()
            df = df[(df['date'] >= lo) & (df['date'] <= hi)]

        # 列名标准化：中文列（如有）→ 统一英文列
        df = df.rename(columns={
            '日期': 'date', '开盘': 'open', '收盘': 'close',
            '最高': 'high', '最低': 'low', '成交量': 'volume', '成交额': 'amount',
        })
        df['date'] = pd.to_datetime(df['date'])
        df['stock_code'] = stock_code
        for c in ('volume', 'amount'):
            if c not in df.columns:
                df[c] = np.nan
        df = df[['stock_code', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount']]
        df = df.dropna(subset=['open', 'high', 'low', 'close'])
        df.set_index('date', inplace=True)
        df.index.name = 'date'
        df.sort_index(inplace=True)
        df = df[~df.index.duplicated(keep='first')]

        if not df.empty:
            logger.debug(f"    [DEBUG] akshare数据日期范围: {df.index.min()} ~ {df.index.max()}")
        logger.info(f"    [OK] _read_from_akshare 完成，返回 {len(df)} 条记录")
        return df

    def _check_missing_trading_days(
        self,
        data: pd.DataFrame,
        start_date: str,
        end_date: str
    ) -> int:
        """检查缺失的交易日数量"""
        if data.empty:
            return 9999  # 返回一个很大的数表示需要下载

        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)

        # 简单估算：假设每天250个交易日/年
        expected_days = (end - start).days * 250 / 365
        actual_days = len(data)

        # 如果实际数据少于预期的80%，认为需要补充
        if actual_days < expected_days * 0.8:
            return int(expected_days - actual_days)

        return 0

    def _merge_data(
        self,
        duckdb_data: pd.DataFrame,
        ak_data: pd.DataFrame
    ) -> pd.DataFrame:
        """合并DuckDB和akshare数据"""
        logger.debug(f"    [DEBUG] _merge_data: 开始合并...")

        # 确保索引类型一致（统一转换为datetime索引）
        def ensure_datetime_index(df, name=""):
            """确保DataFrame有datetime类型的日期索引"""
            if df.empty:
                logger.debug(f"      [DEBUG] {name} 为空，跳过")
                return df

            # 检查是否有datetime/date列
            if 'datetime' in df.columns:
                df['datetime'] = pd.to_datetime(df['datetime'])
                df = df.set_index('datetime')
                df.index.name = 'datetime'  # 明确命名索引
            elif 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
                df = df.set_index('date')
                df.index.name = 'date'  # 明确命名索引
            # 如果已经有索引，确保是datetime类型
            elif not isinstance(df.index, pd.DatetimeIndex):
                # 尝试将当前索引转换为datetime
                try:
                    df.index = pd.to_datetime(df.index)
                    df.index.name = 'date'  # 明确命名索引
                except (ValueError, TypeError):
                    logger.warning(f"  [WARN] 无法转换{name}的索引类型: {type(df.index)}")
            else:
                # 已经是DatetimeIndex，确保有名字
                if df.index.name is None:
                    df.index.name = 'date'

            logger.debug(f"      [DEBUG] {name}: {len(df)}条, 索引类型={type(df.index).__name__}, 索引名={df.index.name}")
            return df

        # 标准化索引
        logger.debug(f"    [DEBUG] 标准化索引...")
        duckdb_data = ensure_datetime_index(duckdb_data, "DuckDB数据")
        ak_data = ensure_datetime_index(ak_data, "akshare数据")

        # 使用akshare数据作为基础
        merged = ak_data.copy()
        logger.debug(f"    [DEBUG] 复制akshare数据作为基础: {len(merged)}条")

        # 找出DuckDB中有但akshare中没有的日期（用DuckDB补充）
        duckdb_dates = set(duckdb_data.index)
        ak_dates = set(ak_data.index)

        logger.debug(f"    [DEBUG] DuckDB日期数: {len(duckdb_dates)}, akshare日期数: {len(ak_dates)}")

        only_in_duckdb = duckdb_dates - ak_dates
        logger.debug(f"    [DEBUG] 仅在DuckDB中的日期数: {len(only_in_duckdb)}")

        if only_in_duckdb:
            # 使用.loc[]选择行
            logger.debug(f"    [DEBUG] 添加 {len(only_in_duckdb)} 条DuckDB独有数据...")
            additional = duckdb_data.loc[list(only_in_duckdb)]
            merged = pd.concat([merged, additional]).sort_index()
            logger.debug(f"    [DEBUG] 合并后总计: {len(merged)}条")

        # 删除重复索引
        before_dedup = len(merged)
        merged = merged[~merged.index.duplicated(keep='first')]
        after_dedup = len(merged)
        if before_dedup != after_dedup:
            logger.debug(f"    [DEBUG] 删除 {before_dedup - after_dedup} 条重复记录")

        logger.info(f"    [OK] _merge_data 完成，返回 {len(merged)} 条记录")
        return merged

    def _save_to_duckdb(
        self,
        data: pd.DataFrame,
        stock_code: str,
        period: str
    ):
        """保存数据到DuckDB - 使用连接池确保原子性"""
        if data is None or data.empty:
            logger.warning(f"    [WARN] {stock_code} 没有可保存的数据，跳过写入")
            return
        try:
            logger.debug(f"    [DEBUG] _save_to_duckdb: 开始保存 {stock_code} 的 {len(data)} 条记录...")

            # 使用连接池的写锁（确保原子性操作）
            if self.db_manager is None:
                self.db_manager = get_db_manager(self.duckdb_path)

            # 使用写连接的上下文管理器（自动处理并发冲突）
            with self.db_manager.get_write_connection() as con:
                logger.debug(f"    [DEBUG] 获取写连接成功")

                # 确保表存在
                self._ensure_tables_exist_with_con(con)

                # 确定表名
                table_map = {
                    '1d': 'stock_daily',
                    '1m': 'stock_1m',
                    '5m': 'stock_5m',
                    'tick': 'stock_tick'
                }
                table_name = table_map.get(period, 'stock_daily')

                # 重置索引，把datetime变成列
                df_to_save = data.reset_index()
                df_to_save = df_to_save.rename(columns={'index': 'date', 'datetime': 'date'})

                logger.debug(f"    [DEBUG] reset_index后列名: {list(df_to_save.columns)[:5]}...")
                logger.debug(f"    [DEBUG] 保存数据日期范围: {df_to_save['date'].min()} ~ {df_to_save['date'].max()}")

                # 确保有stock_code列（并且验证不为None）
                if 'stock_code' not in df_to_save.columns:
                    df_to_save['stock_code'] = stock_code
                else:
                    # 如果已存在stock_code列，检查是否有None值，如果有则替换
                    if df_to_save['stock_code'].isna().any() or (df_to_save['stock_code'] == 'None').any():
                        logger.warning(f"    [WARN] 发现stock_code列包含None值，将替换为: {stock_code}")
                        df_to_save['stock_code'] = stock_code

                # 确保有period列
                if 'period' not in df_to_save.columns:
                    df_to_save['period'] = period

                # 确保有symbol_type列
                if 'symbol_type' not in df_to_save.columns:
                    # 判断是股票、指数还是ETF
                    if stock_code.endswith('.SH'):
                        if stock_code.startswith('5') or stock_code.startswith('51'):
                            df_to_save['symbol_type'] = 'etf'
                        elif stock_code.startswith('688'):
                            df_to_save['symbol_type'] = 'stock'
                        else:
                            df_to_save['symbol_type'] = 'stock'
                    elif stock_code.endswith('.SZ'):
                        if stock_code.startswith('15') or stock_code.startswith('16'):
                            df_to_save['symbol_type'] = 'etf'
                        elif stock_code.startswith('30'):
                            df_to_save['symbol_type'] = 'stock'
                        else:
                            df_to_save['symbol_type'] = 'stock'
                    else:
                        df_to_save['symbol_type'] = 'stock'

                # 过滤掉stock_code为None的行（额外保护）
                before_filter = len(df_to_save)
                df_to_save = df_to_save[df_to_save['stock_code'].notna()]
                df_to_save = df_to_save[df_to_save['stock_code'] != 'None']
                after_filter = len(df_to_save)
                if before_filter != after_filter:
                    logger.warning(f"    [WARN] 过滤掉 {before_filter - after_filter} 条stock_code为None的记录")

                date_min = str(df_to_save['date'].min())
                date_max = str(df_to_save['date'].max())

                logger.debug(f"    [DEBUG] 删除范围: {date_min} ~ {date_max}")

                # 添加缺失的元数据列
                if table_name == 'stock_daily':
                    import time
                    current_time = pd.Timestamp.now()
                    if 'created_at' not in df_to_save.columns:
                        df_to_save['created_at'] = current_time
                    if 'updated_at' not in df_to_save.columns:
                        df_to_save['updated_at'] = current_time

                # 获取表的列顺序
                table_columns = con.execute(f"DESCRIBE {table_name}").fetchdf()['column_name'].tolist()

                # 按表的列顺序重新排列DataFrame
                df_ordered = pd.DataFrame()
                for col in table_columns:
                    if col in df_to_save.columns:
                        df_ordered[col] = df_to_save[col]
                    else:
                        df_ordered[col] = None

                logger.debug(f"    [DEBUG] 准备插入 {len(df_ordered)} 条记录...")

                # 策略：使用DELETE+INSERT确保数据保存成功
                try:
                    # 注册临时表
                    con.register('df_to_save_temp', df_ordered)

                    # 先删除重复数据
                    logger.debug(f"    [DEBUG] 删除重复数据...")
                    con.execute(f"""
                        DELETE FROM {table_name}
                        WHERE stock_code = ? AND period = ?
                            AND date >= ? AND date <= ?
                    """, [stock_code, period, date_min, date_max])

                    # 插入新数据（明确指定所有列，避免列数不匹配）
                    logger.debug(f"    [DEBUG] 插入新数据...")
                    con.execute(f"""
                        INSERT INTO {table_name} (
                            stock_code, symbol_type, date, period,
                            open, high, low, close, volume, amount,
                            created_at, updated_at
                        )
                        SELECT
                            stock_code, symbol_type, CAST(date AS DATE), period,
                            open, high, low, close, volume, amount,
                            created_at, updated_at
                        FROM df_to_save_temp
                    """)

                    con.unregister('df_to_save_temp')
                    logger.info(f"    → 已保存 {len(df_ordered)} 条记录到 {table_name}")

                except Exception as insert_err:
                    logger.error(f"    [ERROR] INSERT失败: {insert_err}")
                    # 当前写连接处于事务中。任何插入错误都必须向外抛出，
                    # 由连接管理器回滚之前的 DELETE，不能继续二次删除。
                    raise

                # 验证保存结果
                verify_sql = f"""
                    SELECT COUNT(*) as count, MIN(date) as min_date, MAX(date) as max_date
                    FROM {table_name}
                    WHERE stock_code = '{stock_code}'
                        AND date >= '{date_min}'
                        AND date <= '{date_max}'
                """
                verify_result = con.execute(verify_sql).fetchdf()
                verify_dict = verify_result.to_dict('records')[0]
                logger.debug(f"    [DEBUG] 验证保存结果（{date_min} ~ {date_max}）: count={verify_dict['count']}, max_date={verify_dict['max_date']}")

                # 检查是否真的保存成功了
                if verify_dict['count'] == 0:
                    raise RuntimeError("保存失败：数据未写入数据库")
                elif verify_dict['count'] != len(df_ordered):
                    raise RuntimeError(
                        f"保存记录数不一致：期望{len(df_ordered)}条，实际{verify_dict['count']}条"
                    )
                else:
                    logger.info(f"    [OK] 数据保存成功！")

        except Exception as e:
            logger.error(f"    [ERROR] 保存失败: {e}")
            import traceback
            traceback.print_exc()
            raise

    def _ensure_tables_exist_with_con(self, con):
        """确保所有必需的表都存在（使用指定连接）

        首次使用时自动创建 stock_daily 表（不复权原始日线）。
        复权数据不落库，由 akshare 按需在线获取。
        """
        con.execute("""
            CREATE TABLE IF NOT EXISTS stock_daily (
                stock_code  VARCHAR NOT NULL,
                symbol_type VARCHAR,
                date        DATE NOT NULL,
                period      VARCHAR NOT NULL,
                open        DOUBLE,
                high        DOUBLE,
                low         DOUBLE,
                close       DOUBLE,
                volume      DOUBLE,
                amount      DOUBLE,
                created_at  TIMESTAMP,
                updated_at  TIMESTAMP,
                PRIMARY KEY (stock_code, period, date)
            )
        """)

    def get_multiple_stocks(
        self,
        stock_codes: List[str],
        start_date: str,
        end_date: str,
        period: str = '1d',
        adjust: str = 'none'
    ) -> Dict[str, pd.DataFrame]:
        """
        批量获取多个股票的数据

        Args:
            stock_codes: 股票代码列表
            start_date: 开始日期
            end_date: 结束日期
            period: 数据周期
            adjust: 复权类型

        Returns:
            Dict: {stock_code: DataFrame}
        """
        result = {}

        logger.info(f"\n[批量获取] {len(stock_codes)} 只股票")

        for i, code in enumerate(stock_codes, 1):
            logger.info(f"\n[{i}/{len(stock_codes)}] {code}")
            data = self.get_stock_data(code, start_date, end_date, period, adjust)
            result[code] = data

        return result

    def close(self):
        """关闭数据库连接"""
        if self.con:
            self.con.close()
            self.con = None
            logger.info("[INFO] DuckDB 连接已关闭")

# 便捷函数
def get_stock_data(
    stock_code: str,
    start_date: str,
    end_date: str,
    period: str = '1d',
    adjust: str = 'none',
    duckdb_path: str = None
) -> pd.DataFrame:
    """
    便捷函数：获取股票数据（统一入口）

    Args:
        stock_code: 股票代码
        start_date: 开始日期（'YYYY-MM-DD'）
        end_date: 结束日期（'YYYY-MM-DD'）
        period: 数据周期（'1d', '1m', '5m'）
        adjust: 复权类型（'none', 'front', 'back'）
        duckdb_path: DuckDB路径

    Returns:
        DataFrame: OHLCV数据
    """
    if duckdb_path is None:
        duckdb_path = DB_PATH
    interface = UnifiedDataInterface(duckdb_path=duckdb_path)
    interface.connect()

    try:
        data = interface.get_stock_data(stock_code, start_date, end_date, period, adjust)
        return data
    finally:
        interface.close()


# 测试代码
if __name__ == "__main__":
    logger.info("="*80)
    logger.info("统一数据接口测试")
    logger.info("="*80)

    # 测试1：获取单只股票数据
    logger.info("\n【测试1】获取600685.SH数据")
    interface = UnifiedDataInterface()
    interface.connect()

    data = interface.get_stock_data(
        stock_code='600685.SH',
        start_date='2026-01-01',
        end_date='2026-12-31',
        period='1d',
        adjust='none'
    )

    if not data.empty:
        logger.info(f"\n[OK] 数据获取成功")
        logger.info(f"  时间范围: {data.index.min()} ~ {data.index.max()}")
        logger.info(f"  总记录数: {len(data)}")
        logger.info(f"  价格范围: {data['close'].min():.2f} ~ {data['close'].max():.2f}")
        logger.info(f"\n前5条数据:")
        logger.info(data.head())
    else:
        logger.error("\n[ERROR] 数据获取失败")

    interface.close()

    # 测试2：使用便捷函数
    logger.info("\n\n【测试2】使用便捷函数")
    data2 = get_stock_data(
        stock_code='511380.SH',
        start_date='2026-01-01',
        end_date='2026-12-31',
        period='1d',
        adjust='front'
    )

    if not data2.empty:
        logger.info(f"\n[OK] 便捷函数测试成功")
        logger.info(f"  获取 {len(data2)} 条记录")