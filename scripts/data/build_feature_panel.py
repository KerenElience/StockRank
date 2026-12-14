#!/usr/bin/env python3
"""因子面板构建：alpha101 + gtja191 + custom（含基本面质量）的全量重算与增量更新。

从 data/ohlcv_origin.duckdb 读取日线，派生 vwap / advN 等基础列后按因子列批
计算，输出按年分区的 year=YYYY/YYYY.parquet。增量更新只计算旧面板最后交易日
之后的行，并向前回补 WARMUP_DATES 个交易日预热滚动窗口，新增日期不触发全量
重算。

用法：
  e:/code/venv/Scripts/python.exe scripts/data/build_feature_panel.py
  e:/code/venv/Scripts/python.exe scripts/data/build_feature_panel.py --incremental
  e:/code/venv/Scripts/python.exe scripts/data/build_feature_panel.py --limit-dates 250
"""
from __future__ import annotations
# import os
# os.environ["POLARS_MAX_THREADS"] = "4"

import argparse
import datetime as dt
import gc
import logging
import shutil
import sys
import time
from pathlib import Path

import duckdb
import json
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
from scripts.common.panel import panel_glob
from scripts.common.paths import FINANCIAL_PIT, ORIGIN_DB, RAW_PAENL, SW_INDUSTRY
from scripts.common.universe import MAINBOARD_PREFIX

logger = logging.getLogger("build_feature_panel")
ADV_WINDOWS = (5, 10, 15, 20, 30, 40, 50, 60, 81, 120, 150, 180)
KEY_COLS = ("trade_date", "stock_code")
DEFAULT_CHUNK_FACTORS = 10
MERGE_BLOCK_ROWS = 200_000
WARMUP_DATES = 450


def registered_factor_ids(skip: list[str] = []) -> tuple[list[str], dict]:
    """导入因子包触发注册，返回 (因子 id 列表, id → FactorEntry)。"""
    from src.factors import alpha101, gtja191, custom  # noqa: F401
    from src.factors.registry import list_all_factors

    factors = {k: v for k, v in list_all_factors().items() if k not in skip}
    ids = list(factors)
    logger.info("注册因子 %d 个（alpha %d + gtja %d + other %d）", len(ids),
                sum(fid.startswith("alpha") for fid in ids),
                sum(fid.startswith("gtja") for fid in ids),
                sum(not fid.startswith(("alpha", "gtja")) for fid in ids))
    return ids, factors

class MarketLoader:
    """日线读取：窗口装载、最新交易日探测、预热起点计算。"""

    CONTRACT = """
    SELECT s.stock_code,
           s.date AS trade_date,
           s.open * s.adj_factor AS open,
           s.high * s.adj_factor AS high,
           s.low * s.adj_factor AS low,
           s.close * s.adj_factor AS close,
           s.close AS close_raw,
           s.pct_chg / 100 AS returns,
           s.volume / 10 AS volume,
           s.amount,
           s.adj_factor,
           close_raw * s.free_float_share AS cap,
           COALESCE(s.pe_ttm, s.close / NULLIF(f.eps_ttm, 0)) AS pe_ttm,
           s.pb,
           COALESCE(s.ps_ttm, s.close / NULLIF(f.revenue_ps, 0)) AS ps_ttm,
           s.dv_ttm,
           s.float_share, s.free_float_share, s.total_share,
           f.roe_report,
           f.np_margin, f.gp_margin, f.ebit_to_or, f.net_profit,
           f.cfo_to_np, f.cfo_to_or, f.dupont_asset_turn,
           f.tangible_asset_to_asset,
           sw.sw_lvl1_code AS industry,
           sw.sw_lvl2_code AS sub_industry
    FROM stock_daily s
    LEFT JOIN read_parquet('{sw_path}') sw
      ON sw.stock_code = s.stock_code AND sw.date = s.date
    {fin_join}
    WHERE s.date >= ? AND s.date <= ?{limit}
    ORDER BY CAST(s.date AS DATE), s.stock_code
    """

    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)

    def connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(self.db_path, read_only=True)

    def max_date(self) -> dt.date | None:
        """库中 stock_daily 的最后交易日；库或表不可读时返回 None。"""
        try:
            con = self.connect()
            try:
                row = con.execute("SELECT MAX(date) FROM stock_daily").fetchone()
            finally:
                con.close()
        except Exception:  # noqa: BLE001  库文件或表缺失
            return None
        if row is None or row[0] is None:
            return None
        value = row[0]
        return value if isinstance(value, dt.date) else dt.date.fromisoformat(str(value))

    def warmup_start(self, first_date: dt.date, n_dates: int) -> dt.date:
        """first_date 之前第 n_dates 个交易日；历史不足时取库中最早交易日。"""
        con = self.connect()
        try:
            row = con.execute(
                "SELECT MIN(date) FROM (SELECT DISTINCT date FROM stock_daily"
                " WHERE date < ? ORDER BY date DESC LIMIT ?)",
                [first_date, n_dates]).fetchone()
        finally:
            con.close()
        if row is None or row[0] is None:
            return first_date
        return row[0] if isinstance(row[0], dt.date) else dt.date.fromisoformat(str(row[0]))

    @staticmethod
    def _financial_join() -> str:
        """财务字段的公告日 as-of join；面板缺失时用空连接占位。

        ``financial_pit.parquet`` 的 profit source 每股票-报告期一行，带
        ``pub_date``；取 ``s.date >= pub_date`` 的最近一条，保证只用当日
        收盘前可见的财报（最近季报的 TTM）。注入 ``roe_report``（TTM ROE）、
        ``eps_ttm`` 与 ``revenue_ps``（TTM 每股营收，用于 pe/ps 缺失兜底），
        以及 ``fund_*`` 质量因子所需的 np_margin / gp_margin / ebit_to_or /
        net_profit / cfo_to_np / cfo_to_or / dupont_asset_turn /
        tangible_asset_to_asset。面板缺失时各列全空。
        """
        if not FINANCIAL_PIT.exists():
            logger.warning("财务 PIT 面板 %s 不存在，财务兜底字段置空", FINANCIAL_PIT)
            return ("LEFT JOIN (SELECT NULL::VARCHAR AS stock_code,"
                    " NULL::DATE AS pub_date, NULL::DOUBLE AS roe_report,"
                    " NULL::DOUBLE AS eps_ttm, NULL::DOUBLE AS revenue_ps,"
                    " NULL::DOUBLE AS np_margin, NULL::DOUBLE AS gp_margin,"
                    " NULL::DOUBLE AS ebit_to_or, NULL::DOUBLE AS net_profit,"
                    " NULL::DOUBLE AS cfo_to_np, NULL::DOUBLE AS cfo_to_or,"
                    " NULL::DOUBLE AS dupont_asset_turn,"
                    " NULL::DOUBLE AS tangible_asset_to_asset) f"
                    " ON FALSE")
        fin_path = FINANCIAL_PIT.as_posix().replace("'", "''")
        # financial_pit 是 5 个 source 的长表，同一 (stock, stat_date, pub_date)
        # 的财务字段分散在不同 source 行；先按报告期合并，再取公告日内最新报告期。
        wide = (
            " SELECT stock_code, stat_date, pub_date,"
            " max(roe_ttm) AS roe_ttm, max(eps_ttm) AS eps_ttm,"
            " max(mb_revenue) AS mb_revenue, max(total_share) AS total_share,"
            " max(np_margin) AS np_margin, max(gp_margin) AS gp_margin,"
            " max(ebit_to_or) AS ebit_to_or, max(net_profit) AS net_profit,"
            " max(cfo_to_np) AS cfo_to_np, max(cfo_to_or) AS cfo_to_or,"
            " max(dupont_asset_turn) AS dupont_asset_turn,"
            " max(tangible_asset_to_asset) AS tangible_asset_to_asset"
            f" FROM read_parquet('{fin_path}')"
            " GROUP BY stock_code, stat_date, pub_date"
        )
        return (
            "ASOF LEFT JOIN ("
            " SELECT stock_code, pub_date,"
            " roe_ttm / 100.0 AS roe_report,"
            " eps_ttm,"
            " mb_revenue / NULLIF(total_share, 0) AS revenue_ps,"
            " np_margin, gp_margin, ebit_to_or, net_profit,"
            " cfo_to_np, cfo_to_or, dupont_asset_turn,"
            " tangible_asset_to_asset"
            f" FROM ({wide})"
            " QUALIFY row_number() OVER ("
            "PARTITION BY stock_code, pub_date ORDER BY stat_date DESC) = 1"
            ") f ON s.stock_code = f.stock_code AND s.date >= f.pub_date")

    def load(self, start: str | dt.date, end: str | dt.date,
             limit_dates: int = 0) -> pl.DataFrame:
        """读取区间日线并派生 vwap / advN，仅保留沪深主板且行业分类非空的股票。"""
        limit_sql = ""
        params: list = [start, end]
        if limit_dates > 0:
            limit_sql = (" AND s.date IN (SELECT DISTINCT date FROM stock_daily"
                         " WHERE date <= ? ORDER BY date DESC LIMIT ?)")
            params += [end, limit_dates]
            logger.info("试算模式: 保留最近 %d 个交易日", limit_dates)

        sw_path = SW_INDUSTRY.as_posix().replace("'", "''")
        fin_join = self._financial_join()
        con = self.connect()
        try:
            panel = con.execute(
                self.CONTRACT.format(limit=limit_sql, sw_path=sw_path,
                                     fin_join=fin_join),
                params).pl()
        finally:
            con.close()

        panel = panel.filter(
            pl.col("stock_code").str.slice(0, 3).is_in(MAINBOARD_PREFIX),
            pl.col("sub_industry").is_not_null(),
            pl.col("industry").is_not_null(),
        )
        
        logger.info("日线装载: %d 行 / %d 只股票", panel.height,
                    panel["stock_code"].n_unique())

        return panel.with_columns(
            pl.when(pl.col("volume").is_not_null() & (pl.col("volume") > 0))
            .then(pl.col("amount") / pl.col("volume"))
            .otherwise(None)
            .alias("vwap"),
            *[pl.col("volume").rolling_mean(w).over("stock_code").alias(f"adv{w}")
              for w in ADV_WINDOWS],
        ).with_columns(
            pl.when(pl.col("vwap").is_infinite() | pl.col('vwap').is_nan())
            .then(None)
            .otherwise(pl.col("vwap").clip(-1e6, 1e6)).name.keep(),
            pl.when(pl.col("returns").is_infinite() | pl.col('returns').is_nan())
            .then(None)
            .otherwise(pl.col("returns").clip(-1e6, 1e6)).name.keep(),
        )


class YearPartitionMerger:
    """把行序一致、按列拆分的批文件横向拼接，写成 year=YYYY/YYYY.parquet。"""

    def __init__(self, out_cols: list[str], block_rows: int = MERGE_BLOCK_ROWS):
        self.out_cols = list(out_cols)
        self.key_cols = list(KEY_COLS)
        self.block_rows = block_rows

    def merge(self, batch_files: list[Path], out_dir: str | Path) -> None:
        """合并批文件到 out_dir，并清理本次未写出的年分区。"""
        out_dir = Path(out_dir)
        # pre_buffer=True（pyarrow 默认）会让 60+ 个 reader 同时缓存整段列页，
        # 合并峰值随输入总量线性增长；关闭后内存只跟当前 row group 有关。
        readers = [pq.ParquetFile(f, pre_buffer=False) for f in batch_files]
        self._check_row_counts(readers, batch_files)

        writers: dict[int, pq.ParquetWriter] = {}
        paths: dict[int, Path] = {}
        ok = False
        try:
            blocks = zip(*(r.iter_batches(batch_size=self.block_rows) for r in readers))
            for index, rows in enumerate(blocks):
                table = self._join(rows, index)
                self._route(table, out_dir, writers, paths)
                del table
            ok = True
        finally:
            for writer in writers.values():
                writer.close()
            if not ok:
                for path in paths.values():
                    path.unlink(missing_ok=True)
        self._drop_stale_years(out_dir, paths)

    @staticmethod
    def _check_row_counts(readers: list[pq.ParquetFile], files: list[Path]) -> None:
        counts = {f.name: r.metadata.num_rows for f, r in zip(files, readers)}
        if len(set(counts.values())) != 1:
            raise RuntimeError(f"批文件行数不一致（索引契约破坏，无法合并）: {counts}")

    def _join(self, rows: list[pa.RecordBatch], index: int) -> pa.Table:
        """按列拼接同一行块的各批数据，索引列只取首块。"""
        base = rows[0]
        for block in rows[1:]:
            if block.num_rows != base.num_rows:
                raise RuntimeError(
                    f"块 {index} 行数不一致: {block.num_rows} != {base.num_rows}")
            if index == 0:
                for name in self.key_cols:
                    if not block.column(name).equals(base.column(name)):
                        raise RuntimeError(
                            f"索引列 {name} 行序不一致（各批文件非同一行序，无法按索引对齐）")
        arrays = list(base.columns)
        names = list(base.schema.names)
        for block in rows[1:]:
            for name, column in zip(block.schema.names, block.columns):
                if name in self.key_cols:
                    continue
                arrays.append(column)
                names.append(name)
        return pa.Table.from_arrays(arrays, names=names).select(self.out_cols)

    def _route(self, table: pa.Table, out_dir: Path,
               writers: dict[int, pq.ParquetWriter], paths: dict[int, Path]) -> None:
        years = (table.column("trade_date").to_numpy()
                 .astype("datetime64[Y]").astype(np.int32) + 1970)
        for year in np.unique(years):
            year = int(year)
            part = table.take(np.flatnonzero(years == year))
            writer = writers.get(year)
            if writer is None:
                dst = out_dir / f"year={year}" / f"{year}.parquet"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.unlink(missing_ok=True)
                writer = writers[year] = pq.ParquetWriter(
                    dst, part.schema, compression="zstd", compression_level=5)
                paths[year] = dst
            writer.write_table(part)
            del part

    @staticmethod
    def _drop_stale_years(out_dir: Path, paths: dict[int, Path]) -> None:
        kept = set(paths)
        for folder in out_dir.glob("year=*"):
            try:
                year = int(folder.name.split("=", 1)[1])
            except ValueError:
                continue
            if year not in kept:
                shutil.rmtree(folder, ignore_errors=True)
                logger.info("清理过期年分区 %s", folder)


class YearPanelStore:
    """按年分区面板的读写：最新日期、列定义与增量追加。"""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def glob(self) -> Path:
        return panel_glob(self.root)

    def exists(self) -> bool:
        return self.root.exists() and any(self.root.glob("year=*"))

    def max_date(self) -> dt.date | None:
        if not self.exists():
            return None
        return pl.scan_parquet(self.glob(), hive_partitioning=False).select(
            pl.max("trade_date")).collect().item()

    def schema(self) -> pl.Schema:
        return pl.scan_parquet(self.glob(), hive_partitioning=False).collect_schema()

    def append(self, new_df: pl.DataFrame, cols: list[str]) -> int:
        """把新日期行并入已有年分区，只重写涉及的年份；返回写入行数。"""
        stored = self.schema()
        added = [c for c in cols if c not in stored]
        dropped = [c for c in stored if c not in cols]
        if added or dropped:
            raise ValueError(
                f"面板列集与当前因子库不一致（新增 {added[:5]}，缺失 {dropped[:5]}），"
                f"请删档全量重建")

        new_df = new_df.select(list(stored.names()))
        casts = [pl.col(name).cast(dtype) for name, dtype in stored.items()
                 if new_df.schema[name] != dtype]
        if casts:
            new_df = new_df.with_columns(casts)

        old_max = self.max_date()
        if old_max is not None:
            new_df = new_df.filter(pl.col("trade_date") > old_max)
        if new_df.is_empty():
            logger.info("无新日期行（面板已覆盖到 %s）", old_max)
            return 0

        for year in new_df["trade_date"].dt.year().unique().sort().to_list():
            part = new_df.filter(pl.col("trade_date").dt.year() == year)
            dst = self.root / f"year={year}" / f"{year}.parquet"
            merged = pl.concat([pl.read_parquet(dst), part]) if dst.exists() else part
            merged = merged.sort(KEY_COLS)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".parquet.tmp")
            merged.write_parquet(tmp, compression="zstd", compression_level=5)
            tmp.replace(dst)
            del merged, part
        return new_df.height


class FactorPanelBuilder:
    """因子面板构建：全量重算与 warmup 增量更新共用同一套列批计算流程。

    增量路径在旧面板最后交易日之后截取输出窗口，向前回补 warmup_dates 个
    交易日预热。滚动窗口与截面类因子在预热段覆盖最长依赖后与全量重算一致；
    跨全序列累积的 gtja_143 无法由局部窗口复现。
    """

    def __init__(self, db_path: str | Path, out_dir: str | Path,
                 batch_cols: int = DEFAULT_CHUNK_FACTORS,
                 skip_col: list = [],
                 warmup_dates: int = WARMUP_DATES):
        self.market = MarketLoader(db_path)
        self.store = YearPanelStore(out_dir)
        self.out_dir = Path(out_dir)
        self.batch_cols = batch_cols
        self.warmup_dates = warmup_dates
        self.ids, self.factors = registered_factor_ids(skip_col)
        self.out_cols = list(KEY_COLS) + self.ids

    def build(self, start: str | dt.date = "2001-01-01", end=None,
              limit_dates: int = 0, limit_stocks: int = 0) -> dict:
        """全量重算 [start, end] 区间并覆盖写出年分区。"""
        end_date = self.resolve_end(end)
        if end_date is None:
            raise ValueError(f"库为空或不可读: {self.market.db_path}")
        panel = self.market.load(start, end_date, limit_dates)
        if limit_stocks > 0:
            keep = panel["stock_code"].unique().sort().to_list()[:limit_stocks]
            panel = panel.filter(pl.col("stock_code").is_in(keep))
            logger.info("试算模式: 仅保留 %d 只股票", len(keep))
        batches = self.compute(panel, None, self.out_dir)
        logger.info("全量构建完成: %d 个列批 → %s", batches, self.out_dir)
        return {"status": "full", "batches": batches, "last": end_date.isoformat()}

    def update(self, end=None) -> dict:
        """增量更新到 end（默认库中最后交易日），返回状态与新增行数。"""
        end_date = self.resolve_end(end)
        if end_date is None:
            return {"status": "error", "msg": f"库为空或不可读: {self.market.db_path}"}

        old_max = self.store.max_date()
        if old_max is None:
            return self.build(end=end_date)
        if old_max >= end_date:
            return {"status": "up-to-date", "last": old_max.isoformat()}

        first_new = old_max + dt.timedelta(days=1)
        warm_start = self.market.warmup_start(first_new, self.warmup_dates)
        logger.info("增量窗口 %s ~ %s（预热 %d 个交易日），输出 %s 之后的行",
                    warm_start, end_date, self.warmup_dates, first_new)

        inc_dir = self.out_dir.with_name(f"{self.out_dir.name}_inc")
        if self.compute(self.market.load(warm_start, end_date), first_new, inc_dir) == 0:
            return {"status": "no-data", "last": old_max.isoformat()}
        try:
            rows = pl.read_parquet(panel_glob(inc_dir))
            appended = self.store.append(rows, self.out_cols)
        finally:
            shutil.rmtree(inc_dir, ignore_errors=True)
        logger.info("增量更新完成: 新增 %d 行，面板更新到 %s", appended, end_date)
        return {"status": "ok", "new_rows": appended, "last": end_date.isoformat()}

    def resolve_end(self, end) -> dt.date | None:
        if end is None:
            return self.market.max_date()
        return end if isinstance(end, dt.date) else dt.date.fromisoformat(str(end))

    def compute(self, panel: pl.DataFrame, keep_from: dt.date | None,
                out_dir: str | Path) -> int:
        """按因子列批计算并合并写出；返回批文件数，0 表示无待写行。"""
        out_dir = Path(out_dir)
        workspace = out_dir.parent / f"_panel_tmp_{out_dir.name}"
        if workspace.exists():
            shutil.rmtree(workspace)
        workspace.mkdir(parents=True, exist_ok=True)

        written: list[Path] = []
        base = self.dump(panel.select(KEY_COLS), workspace / "base.parquet", keep_from)
        if base is not None:
            written.append(base)

        n_batches = (len(self.ids) + self.batch_cols - 1) // self.batch_cols
        for index, offset in enumerate(range(0, len(self.ids), self.batch_cols)):
            batch = self.ids[offset: offset + self.batch_cols]
            series = [self.factors[fid].impl(panel).alias(fid)
                      for fid in batch]
            frame = panel.select(KEY_COLS).with_columns(series)
            path = self.dump(frame, workspace / f"batch_{index:03d}.parquet", keep_from)
            if path is not None:
                written.append(path)
            del series, frame
            gc.collect()
            logger.info("因子列批 %d/%d: [%s .. %s]", index + 1, n_batches,
                        batch[0], batch[-1])

        if not written:
            shutil.rmtree(workspace, ignore_errors=True)
            logger.info("预热窗口内无待写行（keep_from=%s），未生成输出", keep_from)
            return 0
        YearPartitionMerger(self.out_cols).merge(written, out_dir)
        shutil.rmtree(workspace, ignore_errors=True)
        return len(written)

    @staticmethod
    def dump(frame: pl.DataFrame, path: Path, keep_from: dt.date | None) -> Path | None:
        """按 keep_from 过滤后写盘；无剩余行时不写并返回 None。"""
        if keep_from is not None:
            frame = frame.filter(pl.col("trade_date") >= keep_from)
        if frame.is_empty():
            return None
        frame.write_parquet(path, compression="zstd", compression_level=5)
        return path

def update_feature_panel(duckdb_path: str | None = None,
                         panel_path: str | Path | None = None,
                         end_date: str | None = None,
                         batch_cols: int = 20,
                         warmup_days: int | None = None,
                         column_config: str | Path | None = None) -> dict:
    """增量计算量价因子并写回面板，返回 ``{"status", ...}``。

    ``column_config`` 为剔除列 JSON（键 ``drop``），需与全量构建时一致。
    status 取值：full / ok / no-data / up-to-date / error。
    """
    skip = []
    if column_config is not None:
        skip = json.loads(Path(column_config).read_text(encoding="utf-8"))["drop"]
    builder = FactorPanelBuilder(
        duckdb_path or ORIGIN_DB,
        panel_path or RAW_PAENL,
        batch_cols=batch_cols,
        skip_col=skip,
        warmup_dates=WARMUP_DATES if warmup_days is None else warmup_days,
    )
    return builder.update(end_date)

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="因子面板构建（alpha101 + gtja191 + custom）")
    ap.add_argument("--db-path", default=ORIGIN_DB, type = Path, help="DuckDB 日线库路径")
    ap.add_argument("--out", default=RAW_PAENL, type = Path, help="输出目录，按年写成 year=YYYY/YYYY.parquet")
    ap.add_argument("--start", default="2001-01-01", help="全量构建的起始日期")
    ap.add_argument("--end", default=None, help="截止日期（默认库中最后交易日）")
    ap.add_argument("--column-config", default=None, type = Path, 
                    help="需要跳过计算的因子，多数情况下由剔冗余脚本筛选获得保存为json, drop: [...]")
    ap.add_argument("--incremental", action="store_true",
                    help="增量更新到 --end（默认库中最后交易日）")
    ap.add_argument("--batch-cols", type=int, default=DEFAULT_CHUNK_FACTORS,
                    help="每批因子列数（内存控制）")
    ap.add_argument("--warmup-dates", type=int, default=WARMUP_DATES,
                    help="增量更新的预热交易日数")
    ap.add_argument("--limit-dates", type=int, default=0,
                    help="只保留最近 N 个交易日（试算，0=全部）")
    ap.add_argument("--limit-stocks", type=int, default=0,
                    help="只保留前 N 只股票（试算，0=全部）")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler("build_feature_panel.log", encoding="utf-8"),
                  logging.StreamHandler()],
        force=True,
    )
    args = parse_args(argv)
    if args.out is None and (args.limit_dates or args.limit_stocks):
        logger.error("试算模式会覆盖正式面板的年分区，请用 --out 指定临时目录")
        return 1
    skip = (json.loads(args.column_config.read_text())["drop"]
            if args.column_config is not None else [])
    builder = FactorPanelBuilder(args.db_path, args.out, args.batch_cols, skip, 
                                 args.warmup_dates)
    logger.info("输出列清单: %d 列（键列 %d + 因子 %d）", len(builder.out_cols),
                len(KEY_COLS), len(builder.ids))

    t0 = time.time()
    result = builder.update(args.end) if args.incremental else builder.build(
        args.start, args.end, args.limit_dates, args.limit_stocks)
    logger.info("结果: %s（用时 %.1f 分钟）", result, (time.time() - t0) / 60)
    if result["status"] == "error":
        return 1
    if not args.incremental:
        size = sum(p.stat().st_size for p in args.out.glob("year=*/*.parquet"))
        logger.info("面板 %s: %d 个年分区, %.1f MB", args.out,
                    len(list(args.out.glob("year=*"))), size / 1e6)
    return 0

if __name__ == "__main__":
    sys.exit(main())
