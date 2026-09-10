#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 DuckDB 前复权日线构建 feature_panel_v3_344.parquet（量价因子面板）

输入：data/ohlcv_hfq.duckdb 的 stock_daily 表（后复权 OHLCV，download.py 产出，
      可通过 --duckdb-path 指定其他库）
输出：宽表 parquet，列为 trade_date, ts_code + 296 个量价因子
      (alpha001..alpha105 + gtja_001..gtja_191) + 可选私有因子族
      + 涨跌停特征（limit_up/limit_down，one-hot 两列，±9.9% 阈值）
      + 节假日特征（holiday_before/holiday_after，基于交易日序列自推断）

因子计算使用仓库自带 polars 引擎（src/aurumq_rl/factors）：
  - 每个因子 entry.impl(panel) -> pl.Series，import 即自动注册
  - 输出自动 sanitize（inf→null，clip ±1e6）
  - 必需输入列：open/high/low/close/volume/amount/vwap/returns/adv5~adv180/trade_date

私有因子族（mf_/hk_/fund_/ind_/inst_/cyq_/senti_/hm_ 等）：
  - 默认不计算（本脚本只产出量价因子）
  - 已预留接口 build_private_factors()，每个前缀对应一个 builder 函数，
    可在其中填入 akshare 接口实现后自动并入面板（见各 builder docstring）
  - 下游 feature_cols 动态识别，缺私有因子不报错（模型学到常量 0）

用法（解释器必须为 venv）：
  e:/code/venv/Scripts/python.exe scripts/data/build_feature_panel.py                    # 全量
  e:/code/venv/Scripts/python.exe scripts/data/build_feature_panel.py --limit-dates 250  # 试算 1 年
  e:/code/venv/Scripts/python.exe scripts/data/build_feature_panel.py --out data/p3_4070/feature_panel_v3_344.parquet
  e:/code/venv/Scripts/python.exe scripts/data/build_feature_panel.py --date-from 2026-08-20 --offline  # 增量

增量模式（--date-from，2026-09-01 追加）：
  - 只计算 date_from 之后的新增行，并合并写回已有面板（幂等：旧面板已覆盖的日期跳过）
  - 滚动因子需历史预热：读取窗口自动回拉 WARMUP_DAYS 自然日（≥ 最大因子窗口 250 交易日），
    计算完成后丢弃预热行，因此增量行的因子值与全量重算完全一致
  - 私有因子在增量模式强制 offline（只 join 缓存；缓存缺新日期 → 该值 null，
    需更新私有因子时先在线跑一次全量）
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import logging
import sys
import time
from tqdm import tqdm
from pathlib import Path

# 保证 `from data import ...`（scripts/ 下的 data 包）与因子引擎可导入
# 注意：因子引擎统一用 `aurumq_rl` 前缀（其包内源码均为 `from aurumq_rl.factors...`）。
# 本脚本严禁混用 `src.aurumq_rl` 前缀——同一物理包以两个模块名加载会生成
# 双实例，注册表重复注册报 "already registered with a different entry"。
SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
SRC_DIR = SCRIPTS_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import polars as pl

from data import DB_PATH
from data.universe_duck_db import UnifiedDataInterface  # 复用 _split_akshare_symbol
from aurumq_rl.factors.registry import sanitize_factor_series  # 统一无前缀，见上方注释

logger = logging.getLogger("build_feature_panel")

# 因子分批计算的列数（8M 行 × 单批 30 列 × 8B ≈ 2 GB 峰值，防 OOM）
DEFAULT_CHUNK_FACTORS = 20

# adv 窗口集合（alpha101 引擎引用的所有 advN）
ADV_WINDOWS = (5, 10, 15, 20, 30, 40, 50, 60, 81, 120, 150, 180)

# 输出只保留的键列（基础列 open/close 等不进入面板，避免被下游当作特征）
KEY_COLS = ("trade_date", "ts_code")

# 增量模式预热窗口（自然日）：gtja191 最大因子窗口 250 交易日（ts_sum(returns,250)），
# 450 自然日 ≈ 305 交易日，留足余量（含 decay(10)、adv180 等嵌套窗口）
WARMUP_DAYS = 450


# ---------------------------------------------------------------------------
# 1. 加载 DuckDB 日线 + 派生基础列
# ---------------------------------------------------------------------------

def _db_max_date(duckdb_path: str) -> dt.date | None:
    """查询库中 stock_daily 的最后交易日（用于 --end 自动探测）。"""
    import duckdb

    try:
        con = duckdb.connect(duckdb_path, read_only=True)
        try:
            row = con.execute("SELECT MAX(date) FROM stock_daily").fetchone()
        finally:
            con.close()
    except Exception:  # noqa: BLE001 库不存在/表不存在
        return None
    if row is None or row[0] is None:
        return None
    d = row[0]
    return d if isinstance(d, dt.date) else pd.to_datetime(d).date()


def load_panel(duckdb_path: str, start_date: str, end_date: str, limit_dates: int = 0) -> pl.DataFrame:
    """从 stock_daily 读取前复权日线并派生因子引擎需要的基础列。

    派生列（全部按 ts_code 分组）：
      vwap    = amount / volume（精确算法，用户数据含 amount）
      returns = close.pct_change()
      advN    = volume.rolling_mean(N)，N ∈ ADV_WINDOWS
      cap     = 1.0（伪等权；cap_weighted 分类的 3 个因子退化为等权，
               可后续用真实市值替换）
      industry / sub_industry = "SINGLE" 常量（industry_neutral 分类因子需要；
               常量下 ind_neutralize 退化为全市场中性化。有真实行业分类时
               请替换为真实列，如申万一级/申万二级，见 build_ind_factors）
    """
    import duckdb
    import re

    ISST = re.compile(r"(\*?ST|退)")

    logger.info("读取 DuckDB: %s", duckdb_path)
    con = duckdb.connect(duckdb_path, read_only=True)
    con2 = duckdb.connect(DB_PATH.parent / "ohlcv.duckdb", read_only=True)
    # 试算模式（limit_dates）在 SQL 层过滤，避免 pandas 全量中转
    limit_sql = ""
    if limit_dates > 0:
        limit_sql = f"""
            AND date IN (
                SELECT DISTINCT date FROM stock_daily
                WHERE date <= '{end_date}' ORDER BY date DESC LIMIT {limit_dates}
            )
        """
        logger.info("试算模式: 保留最近 %d 个交易日", limit_dates)
    sql = f"""
        SELECT stock_code, date, open, high, low, close, volume, amount
        FROM stock_daily
        WHERE date >= '{start_date}' AND date <= '{end_date}' {limit_sql}
        ORDER BY date
    """
    panel = con.execute(sql).pl()
    code2name = con2.execute("SELECT * FROM stock_names").pl()
    code2name = code2name.filter(pl.col("stock_name").str.contains(ISST.pattern)).select("stock_code")
    con.close()
    con2.close()
    logger.info("原始行数: %d, 退市股票 %d", len(panel), len(code2name))

    panel = panel.rename({"stock_code": "ts_code", "date": "trade_date"})
    panel = panel.with_columns(
        pl.col("trade_date").cast(pl.Date),
        pl.col("ts_code").alias("stock_code"),
        ).join(code2name, on = "stock_code", how = "anti")
    

    # 按 ts_code 排序后再派生，保证时序窗口（pct_change/rolling_mean）不跨股票
    panel = panel.sort(["ts_code", "trade_date"])
    expr = [
        # 每股上市以来交易日序号（1-based）——新股 60 交易日保护（训练侧过滤依据）。
        # 注意：增量模式预热窗口(450 自然日)下老股票计数值被裁剪(≈450)，
        # 但"上市未满 60 交易日"判定在增量/全量下均正确：
        #   新股上市不足 450 天时预热读取覆盖其上市首日，计数为真实天数；
        #   老股票计数≥450 >> 60，不会误滤。
        pl.col("ts_code").cum_count().over("ts_code").cast(pl.Int32).alias("__kdays_listed"),
        (pl.col("amount") / pl.col("volume").replace(0, None)).alias("vwap"),
        pl.col("close").pct_change().over("ts_code").alias("returns"),
        pl.lit(1.0).alias("cap"),
        pl.lit("SINGLE").alias("sub_industry"),  # 行业中性因子的占位分组
        pl.lit("SINGLE").alias("industry"),
    ]
    expr += [pl.col("volume").rolling_mean(w).over("ts_code").alias(f"adv{w}") for w in ADV_WINDOWS]
    panel = panel.with_columns(expr).with_columns(
        # 无成交额（停牌/ETF 等）时 vwap 用典型价 (H+L+C)/3 近似
        pl.col("vwap").fill_null((pl.col("high") + pl.col("low") + pl.col("close")) / 3)
    )

    # 输入侧 sanitize：派生列 inf→null + clip ±1e6（与因子引擎输出侧同标准），
    # 防止上游数据创伤（异常 close/amount）直接传导进因子计算
    panel = panel.with_columns([
        pl.col("vwap").map_batches(sanitize_factor_series),
        pl.col("returns").map_batches(sanitize_factor_series),
    ])

    # 基础列按 float32 压缩（因子引擎输入要求不高，节省内存）
    panel = panel.with_columns(
        [pl.col(c).cast(pl.Float32) for c in
         ("open", "high", "low", "close", "volume", "amount", "vwap", "returns", "cap")]
    )

    # ---- 涨/跌停特征化（one-hot 两列，非涨跌停 = 双 0，避免三列共线）----
    # 二值化进行平滑处理
    # 基于未复权 close 的日收益判断
    raw_db = DB_PATH.parent / "ohlcv_origin.duckdb"
    con = duckdb.connect(raw_db, read_only=True)
    df = con.execute(f"""
        SELECT stock_code AS ts_code, date AS trade_date, high, close
        FROM stock_daily
        WHERE close > 0 and date >= '{start_date}' AND date <= '{end_date}' {limit_sql}
        ORDER BY ts_code, date
    """).pl()
    con.close()
    logger.info("读取不复权行情 %d 行", len(df))
    df = df.with_columns(
        pl.col("close").shift(1).over("ts_code").alias("prev_close"),
        pl.col("high").shift(1).over("ts_code").alias("prev_high")
    ).filter(pl.col("prev_close").is_not_null(),
             pl.col("prev_high").is_not_null()).with_columns(
        # round(2) 即四舍五入到分（Rust round = half away from zero，与 A 股规则一致）
        (pl.col("close") >= (pl.col("prev_close") * 1.1 + 1e-9).round(2)).cast(pl.Int8).alias("BINARY_limit_up"),
        (pl.col("close") <= (pl.col("prev_close") * 0.9 - 1e-9).round(2)).cast(pl.Int8).alias("BINARY_limit_down"),
        (pl.col("high") <=  (pl.col("prev_high") * 1.1 + 1e-9).round(2)).cast(pl.Int8).alias("BINARY_touch_up"),
        (pl.col("high") <= (pl.col("prev_high") * 0.9 - 1e-9).round(2)).cast(pl.Int8).alias("BINARY_touch_down")
    ).select("trade_date", "ts_code", "BINARY_limit_up", "BINARY_limit_down", "BINARY_touch_up", "BINARY_touch_down")

    logger.info("合并特征列limit_up/down")
    panel = panel.join(df, on=["trade_date", "ts_code"], how="left")
    del df
    TAU = 10
    def _decay(col: str) -> pl.Expr:
        terms = [
            pl.col(col).shift(k).over("ts_code").fill_null(0.0) * np.exp(-np.arange(TAU + 1) / TAU)[k]
            for k in range(TAU + 1)
        ]
        return pl.sum_horizontal(terms).cast(pl.Float32)
    
    panel = panel.with_columns(
        _decay("BINARY_limit_up").alias(f"BINARY_limit_up_smooth_{TAU}"),
        _decay("BINARY_limit_down").alias(f"BINARY_limit_down_smooth_{TAU}"),
    )

    # ---- 节假日特征：假期前最后交易日 / 假期后首个交易日 ----
    # 基于交易日序列自推断（offline 友好，无需网络日历）：
    #   与下一交易日间隔 > 1 自然日且中间含工作日 → 假期前最后交易日
    #   与上一交易日间隔 > 1 自然日且中间含工作日 → 假期后首个交易日
    # （周末休市间隔 2 天但中间无工作日，不会被误判为假期）
    panel = _add_holiday_flags(panel)

    logger.info("面板: %d 行 × %d 列", len(panel), len(panel.columns))
    gc.collect()  # 释放 SQL 结果集与派生过程的中间对象
    return panel


def _add_holiday_flags(panel: pl.DataFrame) -> pl.DataFrame:
    """按交易日序列推断 holiday_before / holiday_after 并 join 回面板。"""

    def _has_workday_between(a, b):
        """(a, b) 开区间内是否存在工作日（周一~周五）。"""
        if a is None or b is None:
            return False
        import datetime as _dt
        d = a + _dt.timedelta(days=1)
        while d < b:
            if d.weekday() < 5:
                return True
            d += _dt.timedelta(days=1)
        return False

    tdf = panel.select("trade_date").unique().sort("trade_date").with_columns(
        pl.col("trade_date").shift(-1).alias("next_date"),
        pl.col("trade_date").shift(1).alias("prev_date"),
    )
    tdf = tdf.with_columns([
        pl.struct(["trade_date", "next_date"])
        .map_elements(lambda r: _has_workday_between(r["trade_date"], r["next_date"]),
                      return_dtype=pl.Boolean)
        .alias("holiday_before"),
        pl.struct(["trade_date", "prev_date"])
        .map_elements(lambda r: _has_workday_between(r["prev_date"], r["trade_date"]),
                      return_dtype=pl.Boolean)
        .alias("holiday_after"),
    ]).drop(["next_date", "prev_date"])
    tdf = tdf.with_columns([
        pl.col("holiday_before").cast(pl.Int8),
        pl.col("holiday_after").cast(pl.Int8),
    ])
    n_before = int(tdf["holiday_before"].sum())
    n_after = int(tdf["holiday_after"].sum())
    logger.info("节假日特征: 假期前 %d 日, 假期后 %d 日", n_before, n_after)
    return panel.join(tdf, on="trade_date", how="left")


# ---------------------------------------------------------------------------
# 2. 量价因子计算（alpha101 + gtja191）
# ---------------------------------------------------------------------------

def _registered_factor_ids() -> tuple[list, dict]:
    """导入因子包（触发注册）并返回 (ids, factors)。"""
    from aurumq_rl.factors import alpha101, gtja191  # noqa: F401  import 即注册
    from aurumq_rl.factors.registry import list_all_factors

    factors = list_all_factors()
    ids = [fid for fid in factors if fid.startswith(("alpha", "gtja_"))]
    logger.info("注册因子 %d 个（alpha %d + gtja %d）",
                len(ids), sum(f.startswith("alpha") for f in ids), sum(f.startswith("gtja") for f in ids))
    return ids, factors

def _compute_factors_on(panel: pl.DataFrame, ids: list, factors: dict,
                        chunk_size: int = DEFAULT_CHUNK_FACTORS) -> pl.DataFrame:
    """对单个面板计算全部量价因子（分批 with_columns 控内存，输出转 float32）。"""
    t0 = time.time()
    for i in range(0, len(ids), chunk_size):
        batch = ids[i : i + chunk_size]
        # 计算与 float32 压缩合并为一次 with_columns，少一次全列遍历
        exprs = [factors[fid].impl(panel).cast(pl.Float32).alias(fid) for fid in batch]
        panel = panel.with_columns(exprs)
        if i % (chunk_size * 5) == 0:
            logger.info("    因子批 %d/%d: [%s .. %s] (%.1fs)",
                        i // chunk_size + 1, (len(ids) + chunk_size - 1) // chunk_size,
                        batch[0], batch[-1], time.time() - t0)
    return panel

def compute_panel_chunked(panel: pl.DataFrame, ids: list, factors: dict,
                          out_cols: list[str], out_path: Path,
                          batch_stocks: int = 200,
                          factors_chunk_size: int = 20,
                          keep_from: dt.date | None = None) -> int:
    """按股票分批计算量价因子并流式写入 parquet（控制内存峰值）。

    策略：
      - 基础面板（含私有因子列）全量常驻内存（~1.5 GB，可接受）
      - 按 batch_stocks 只股票分一批：批内计算 296 个量价因子（滚动窗口在
        股票全历史内完整，无跨批边界问题），算完立即用 pyarrow ParquetWriter
        流式追加写盘，释放该批内存
      - 峰值内存 ≈ 单批（约 1.5 GB）+ 基础面板（约 1.5 GB）≈ 3 GB，
        远低于全量 300 列常驻的 ~15 GB；CPU 总成本不变（每行只算一次）

    Args:
        panel: 已含基础列 + 私有因子列的全量面板（不含量价因子列）
        ids: 量价因子 id 列表（_registered_factor_ids 返回）
        factors: id → FactorEntry（_registered_factor_ids 返回）
        out_cols: 输出列清单（KEY_COLS + 私有因子列 + ids，固定顺序保证 schema 一致）
        out_path: 输出 parquet 路径（多批追加写入，最终为单个完整文件）
        batch_stocks: 每批股票数（默认 200）
        keep_from: 增量模式——只写盘 trade_date >= keep_from 的行
            （预热行用于滚动窗口计算但丢弃；批量 filter 在写盘前完成，中间文件更小）

    Returns:
        批次数
    """
    import pyarrow.parquet as pq
    t0 = time.time()
    stocks = panel["ts_code"].unique().to_list()
    logger.info("所有股票代码收集完毕")
    writer: pq.ParquetWriter | None = None
    for i in range(0, len(stocks), batch_stocks):
        stock_list = stocks[i: i+ batch_stocks]
        batch = panel.filter(pl.col("ts_code").is_in(stock_list))
        batch = _compute_factors_on(batch, ids, factors, factors_chunk_size)
        if keep_from is not None:
            batch = batch.filter(pl.col("trade_date") >= keep_from)
        batch = batch.select(out_cols)
        table = batch.to_arrow()
        if writer is None:
            writer = pq.ParquetWriter(out_path, table.schema, compression="zstd", compression_level=5)
        writer.write_table(table)
        logger.info("股票 %d / %d 写入完成", i, len(stocks))
        del batch, table

    logger.info("全部分批写入完成, 用时 %.1f 分钟", (time.time() - t0) / 60)

def merge_incremental(out_path: Path, new_df: pl.DataFrame, out_cols: list[str]) -> None:
    """增量写回：新行合并到已有面板（幂等，旧面板已覆盖的日期自动跳过）。

    策略：新行先落盘 → polars 惰性 concat + sink 全程 streaming，
    旧面板列集为准（新行缺列补 null、多余列丢弃），旧面板不被整体读入内存。
    """
    if new_df.is_empty():
        logger.info("无新日期行，面板未变更")
        return
    if not out_path.exists():
        new_df.select(out_cols).write_parquet(out_path, compression="zstd", compression_level=10)
        logger.info("旧面板不存在，直接写入 %d 行", len(new_df))
        return

    old = pl.scan_parquet(out_path)
    old_schema = old.collect_schema()
    old_cols = list(old_schema.names())
    old_max = old.select(pl.max("trade_date")).collect().item()
    new_df = new_df.filter(pl.col("trade_date") > old_max)  # 幂等：跳过已覆盖日期
    if new_df.is_empty():
        logger.info("无新日期行（旧面板已覆盖到 %s）", old_max)
        return

    # 新行按旧面板 schema 对齐（列集 + dtype 都必须一致，否则 concat 报 schema 不匹配）
    if new_df.columns != old_cols:
        missing = [c for c in old_cols if c not in new_df.columns]
        extra = [c for c in new_df.columns if c not in old_cols]
        if missing:
            # 用旧面板实际 dtype 补 null（硬编码 Float32 会与旧列 dtype 冲突，如 y=Float64）
            logger.warning("新行缺 %d 列（补 null）: %s", len(missing), missing[:5])
            new_df = new_df.with_columns(
                [pl.lit(None).cast(old_schema[c]).alias(c) for c in missing]
            )
        if extra:
            logger.warning("新行多出 %d 列（已丢弃）: %s", len(extra), extra[:5])
        new_df = new_df.select(old_cols)
    # 统一 cast 到旧面板 dtype（免疫上游 dtype 漂移，如私有因子 Float64 → Float32）
    casts = {c: t for c, t in old_schema.items()
             if c in new_df.columns and new_df[c].dtype != t}
    if casts:
        new_df = new_df.with_columns([pl.col(c).cast(t) for c, t in casts.items()])

    tmp_new = out_path.with_name(out_path.stem + "_inc.parquet")
    tmp_out = out_path.with_name(out_path.stem + "_merge_tmp.parquet")
    new_df.write_parquet(tmp_new, compression="zstd")
    try:
        merged = pl.concat([old.select(old_cols), pl.scan_parquet(tmp_new)])
        merged.sink_parquet(tmp_out, compression="zstd", compression_level=10)
        tmp_out.replace(out_path)
    finally:
        for _p in (tmp_new, tmp_out):
            try:
                _p.unlink(missing_ok=True)
            except PermissionError:
                logger.warning("临时文件 %s 删除失败（被占用），残留无害：下次运行会覆盖", _p)
    logger.info("增量合并完成: 新增 %d 行，面板更新到 %s", len(new_df), old_max)


# ---------------------------------------------------------------------------
# 3. 私有因子族实现（akshare 可用源，全部避开东方财富接口）
# ---------------------------------------------------------------------------
# 实现状态：
#   ✅ fund_  百度股市通日频估值（市盈率TTM/市净率）
#   ✅ ind_   申万官网行业分类 + 行业指数日线（相对强弱）
#   ✅ mg_    沪深交易所官网个股融资融券明细（近 N 日）
#   ⏸️ mf_/hk_/inst_  个股级数据仅东方财富源，按项目约束（不用东财接口）未实现，
#      保留 builder 接口与实现提示，后续有替代数据源时填入

import time as _time

# 私有因子拉取结果的 parquet 缓存目录（全市场拉取很慢，避免重复构建）
PRIVATE_CACHE_DIR = Path("data") / "private_cache"

# --offline 模式：私有因子只读本地缓存，缓存缺失时跳过对应族（不发起网络请求）
PRIVATE_OFFLINE: bool = False


def _load_cache(name: str) -> pl.DataFrame | None:
    """读取私有因子长表缓存（(ts_code, trade_date, value)）。"""
    p = PRIVATE_CACHE_DIR / f"{name}.parquet"
    if p.exists():
        return pl.read_parquet(p)
    return None


def _save_cache(name: str, df: pl.DataFrame) -> None:
    PRIVATE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.write_parquet(PRIVATE_CACHE_DIR / f"{name}.parquet", compression="zstd")


def _series_from_long(panel: pl.DataFrame, long_df: pl.DataFrame,
                      value_col: str, out_name: str) -> pl.Series:
    """把 (ts_code, trade_date, value_col) 长表 join 到 panel 并返回对齐的 Series。"""
    if long_df is None or len(long_df) == 0:
        return None
    merged = panel.select(["ts_code", "trade_date"]).join(
        long_df.select(["ts_code", "trade_date", pl.col(value_col).alias(out_name)]),
        on=["ts_code", "trade_date"], how="left")
    return merged[out_name]


def build_mf_factors(panel: pl.DataFrame) -> dict[str, pl.Series]:
    """主力资金因子（mf_*）——未实现。

    现状：个股历史资金流（主力/超大单/大单净流入）在 akshare 中仅
    ``ak.stock_individual_fund_flow``（东方财富源）提供完整历史；
    按项目约束（不使用东财接口）本族暂不产出。
    实现提示：接入替代数据源后，产出形如：
      mf_main_net_inflow（主力净流入，元/日）、mf_main_net_5d（5 日累计）
    """
    return {}


def build_hk_factors(panel: pl.DataFrame) -> dict[str, pl.Series]:
    """北向资金因子（hk_*）——未实现。

    现状：个股北向持股变动在 akshare 中仅东财源（stock_hsgt_hold_stock_em）；
    且 2024-08 起沪深港通实时披露规则调整，历史口径已变。
    按项目约束（不用东财接口）本族暂不产出。
    实现提示：接入港交所 CCASS 或其他数据源后，产出形如：
      hk_hold_pct（北向持股比例）、hk_hold_returns_5d（5 日变化）
    """
    return {}


def build_inst_factors(panel: pl.DataFrame) -> dict[str, pl.Series]:
    """机构/龙虎榜因子（inst_*）——未实现。

    现状：龙虎榜明细（stock_lhb_detail_*）在 akshare 中仅东方财富源。
    按项目约束（不用东财接口）本族暂不产出。
    实现提示：接入替代数据源后，产出形如：
      inst_lhb_cnt_20d（近 20 日上榜次数）、inst_net_buy_20d（机构净买入）
    """
    return {}


# 百度估值指标 → 输出列名
# 总市值同时用于替换 cap 占位列（cap_weighted 因子从等权变市值加权）；
# 单位以百度接口为准（仅用于相对加权，绝对值不敏感）
FUND_INDICATORS: dict[str, str] = {
    "市盈率(TTM)": "fund_pe_ttm",
    "市净率": "fund_pb",
    "总市值": "fund_total_mv",
}
# 百度估值接口限速（秒/请求）
FUND_SLEEP = 0.3

def build_fund_factors(panel: pl.DataFrame) -> dict[str, pl.Series]:
    """基本面/估值因子（fund_*）——百度股市通日频估值，非东财源。

    产出：fund_pe_ttm（市盈率 TTM）、fund_pb（市净率），天然按 trade_date 对齐。
    耗时：约 3200 股 × 每指标 1 请求 ≈ 30~60 分钟/指标（已加 parquet 缓存，
    重复构建直接读缓存）。任何一只失败自动跳过，整体失败返回空 dict。
    局限：百度接口返回的是**约 15 日一条的低频估值快照**（非逐日，实测
    600519 间隔恒为 15 天），历史从 1991 年起覆盖完整；并入面板后由主流程
    对 fund_/mg_ 列做组内前向填充补齐日频行（见 main 中 ffill 逻辑）。
    """
    try:
        import akshare as ak
    except ImportError:
        return {}

    codes = [c for c in panel["ts_code"].unique().to_list()
             if not c.endswith((".BJ",)) and UnifiedDataInterface._split_akshare_symbol(c)[2] == "stock"]
    out: dict[str, pl.Series] = {}

    for indicator, colname in FUND_INDICATORS.items():
        cached = _load_cache(f"fund_{colname}")
        if cached is not None:
            # 缓存完整性检查：试算残留的残缺缓存（只覆盖少量股票）不当作完整缓存
            n_cached = cached["ts_code"].n_unique() if "ts_code" in cached.columns else 0
            if n_cached >= max(1, int(len(codes) * 0.5)):
                logger.info("  [fund_] %s 命中缓存 (%d 行, %d 只股票)", colname, len(cached), n_cached)
                s = _series_from_long(panel, cached, "value", colname)
                if s is not None:
                    out[colname] = s
                continue
            if PRIVATE_OFFLINE:
                logger.warning("  [fund_] %s 缓存残缺（%d 只股票 < 目标 %d）且 --offline，跳过",
                               colname, n_cached, len(codes))
                continue
            logger.warning("  [fund_] %s 缓存残缺（%d 只股票 < 目标 %d），重新拉取",
                           colname, n_cached, len(codes))

        if PRIVATE_OFFLINE:
            logger.warning("  [fund_] %s 缓存缺失且 --offline，跳过", colname)
            continue

        parts = []
        fail = 0
        for i, code in enumerate(codes, 1):
            symbol, _s, _k = UnifiedDataInterface._split_akshare_symbol(code)
            try:
                # 百度估值接口固定返回 ['date', 'value'] 两列，indicator 仅作请求参数
                df = ak.stock_zh_valuation_baidu(symbol=symbol, indicator=indicator, period="全部")
                if df is None or len(df) == 0:
                    continue
                d = df[["date", "value"]].copy()
                d.columns = ["trade_date", "value"]
                d["ts_code"] = code
                d["trade_date"] = pd.to_datetime(d["trade_date"]).dt.date
                parts.append(pl.from_pandas(d))
            except Exception:  # noqa: BLE001 单只失败跳过
                fail += 1
            if i % 500 == 0:
                logger.info("  [fund_] %s %d/%d 已拉取", indicator, i, len(codes))
            _time.sleep(FUND_SLEEP)

        if not parts:
            logger.warning("  [fund_] %s 全市场拉取失败（%d 只异常），跳过", indicator, fail)
            continue
        long_df = pl.concat(parts)
        _save_cache(f"fund_{colname}", long_df)
        logger.info("  [fund_] %s 完成：%d 行（%d 只失败）", colname, len(long_df), fail)
        s = _series_from_long(panel, long_df, "value", colname)
        if s is not None:
            out[colname] = s

    return out


# 申万一级行业指数代码（行业中性因子的真实分组来源）
SW_LEVEL1_INDICES = (
    "801010", "801020", "801030", "801040", "801050", "801080", "801110",
    "801120", "801130", "801140", "801150", "801160", "801170", "801180",
    "801200", "801210", "801230", "801710", "801720", "801730", "801740",
    "801750", "801760", "801770", "801780", "801790", "801880", "801890",
    "801950", "801960", "801970",
)


def build_ind_factors(panel: pl.DataFrame) -> dict[str, pl.Series]:
    """行业相对因子（ind_*）——申万官网，非东财源。

    产出：
      ind_sw_code       申万一级行业代码（int）
      ind_sw_ret_5d     行业指数近 5 个交易日收益
      ind_rel_20d       个股 vs 行业指数 20 日相对强弱（个股收益 - 行业收益）
    局限：行业成分按「当前成分」静态映射（非 PIT，早期日期存在偏差）；
    行业指数日线历史完整（2000+），个股收益取自 panel 内 close。
    """
    try:
        import akshare as ak
    except ImportError:
        return {}

    out: dict[str, pl.Series] = {}

    # ---- 3.1 个股 → 申万一级行业映射（逐行业拉成分股，缓存） ----
    map_cache = _load_cache("ind_stock_map")
    if map_cache is None and PRIVATE_OFFLINE:
        logger.warning("  [ind_] 行业映射缓存缺失且 --offline，跳过")
        return {}
    if map_cache is None:
        rows = []
        for sw_code in SW_LEVEL1_INDICES:
            try:
                comp = ak.index_component_sw(symbol=sw_code)
                # 列名宽匹配代码列
                code_col = next((c for c in comp.columns if "代码" in str(c)), None)
                if code_col is None:
                    continue
                for raw in comp[code_col].astype(str):
                    c6 = raw.split(".")[0].zfill(6)
                    suffix = "SH" if c6.startswith("6") else "SZ"
                    rows.append({"ts_code": f"{c6}.{suffix}", "ind_sw_code": int(sw_code)})
            except Exception as e:  # noqa: BLE001
                logger.warning("  [ind_] 行业 %s 成分拉取失败: %s", sw_code, e)
            _time.sleep(0.3)
        if not rows:
            logger.warning("  [ind_] 行业映射拉取失败，跳过")
            return {}
        map_cache = pl.DataFrame(rows)
        _save_cache("ind_stock_map", map_cache)
        logger.info("  [ind_] 行业映射完成：%d 行", len(map_cache))
    # 行业映射是静态表（无 trade_date），直接按 ts_code join 得到对齐 Series
    if "ts_code" in map_cache.columns and "ind_sw_code" in map_cache.columns:
        out["ind_sw_code"] = panel.select(["ts_code"]).join(
            map_cache.select(["ts_code", "ind_sw_code"]), on="ts_code", how="left"
        )["ind_sw_code"]

    # ---- 3.2 行业指数日线收益（逐行业拉取，缓存） ----
    ind_cache = _load_cache("ind_index_daily")
    if ind_cache is None and PRIVATE_OFFLINE:
        logger.warning("  [ind_] 行业指数缓存缺失且 --offline，仅输出行业映射")
        return out
    if ind_cache is None:
        idx_rows = []
        for sw_code in SW_LEVEL1_INDICES:
            try:
                hist = ak.index_hist_sw(symbol=sw_code, period="day")
                date_col = next((c for c in hist.columns if c in ("日期", "date")), hist.columns[0])
                close_col = next((c for c in hist.columns if c in ("收盘", "close")), None)
                if close_col is None:
                    continue
                d = hist[[date_col, close_col]].copy()
                d.columns = ["trade_date", "close"]
                d["ind_sw_code"] = int(sw_code)
                d["trade_date"] = pd.to_datetime(d["trade_date"]).dt.date
                idx_rows.append(pl.from_pandas(d))
            except Exception as e:  # noqa: BLE001
                logger.warning("  [ind_] 行业指数 %s 拉取失败: %s", sw_code, e)
            _time.sleep(0.3)
        if not idx_rows:
            logger.warning("  [ind_] 行业指数拉取失败，跳过")
            return out
        ind_cache = pl.concat(idx_rows).sort(["ind_sw_code", "trade_date"])
        ind_cache = ind_cache.with_columns(
            (pl.col("close") / pl.col("close").shift(5) - 1).over("ind_sw_code").alias("ret_5d")
        ).with_columns(
            (pl.col("close") / pl.col("close").shift(20) - 1).over("ind_sw_code").alias("ret_20d")
        )
        _save_cache("ind_index_daily", ind_cache)
        logger.info("  [ind_] 行业指数日线完成：%d 行", len(ind_cache))

    ret5 = ind_cache.select(["ind_sw_code", "trade_date", pl.col("ret_5d").alias("value")])
    out["ind_sw_ret_5d"] = _series_from_long(
        panel, map_cache.join(ret5, on="ind_sw_code", how="left"), "value", "ind_sw_ret_5d")

    # ---- 3.3 个股 vs 行业 20 日相对强弱 ----
    try:
        if "close" in panel.columns and out.get("ind_sw_code") is not None:
            tmp = panel.select(["ts_code", "trade_date", "close"]).with_columns(
                (pl.col("close") / pl.col("close").shift(20) - 1).over("ts_code").alias("stock_ret_20d"))
            tmp = tmp.join(
                map_cache.select(["ts_code", "ind_sw_code"]), on="ts_code", how="left"
            ).join(
                ind_cache.select(["ind_sw_code", "trade_date", pl.col("ret_20d").alias("ind_ret_20d")]),
                on=["ind_sw_code", "trade_date"], how="left")
            rel = tmp.with_columns(
                (pl.col("stock_ret_20d") - pl.col("ind_ret_20d")).alias("value")
            ).drop_nulls("value").select(["ts_code", "trade_date", "value"])
            out["ind_rel_20d"] = _series_from_long(panel, rel, "value", "ind_rel_20d")
    except Exception as e:  # noqa: BLE001
        logger.warning("  [ind_] 相对强弱计算失败: %s", e)

    return out


# 融资融券近 N 个交易日（交易所官网接口按日拉取全市场，历史逐日拉取不现实）
MG_DAYS = 60
MG_SLEEP = 0.3


def build_mg_factors(panel: pl.DataFrame) -> dict[str, pl.Series]:
    """融资融券因子（mg_*）——沪深交易所官网，非东财源。

    产出（近 %d 个交易日，更早日期为 null）：
      mg_fin_balance  融资余额（元）
      mg_sec_quantity 融券余量（股）
    实现：stock_margin_detail_szse / stock_margin_detail_sse 按日拉取全市场明细，
    约 %d×2 个请求 ≈ 1~2 分钟（已缓存）。
    局限：仅覆盖融资融券标的池（两市共约 4000 只，非全市场）与近 %d 个交易日
    （历史逐日拉取需 6000+ 请求，不现实）；对 2020-2024 训练窗口基本为 null，
    适合近期/增量训练使用。
    注意：接口列名在 Windows 下返回乱码（UTF-8 字节错解），故按位置取列——
      SZ: [证券代码, 证券名称, 融资买入额, 融资余额, 融券余量, 融券卖出量, 融券余额, 融资融券余额]
      SSE:[信用交易日期, 标的证券代码, 标的证券简称, 融资余额, 融资买入额, 融资偿还额, 融券余量, ...]
    """ % (MG_DAYS, MG_DAYS, MG_DAYS)
    try:
        import akshare as ak
    except ImportError:
        return {}

    # 取 panel 内最近 MG_DAYS 个交易日
    dates = sorted(panel["trade_date"].unique().to_list())
    if len(dates) == 0:
        return {}
    recent = [d for d in dates if d >= dates[-min(MG_DAYS, len(dates))]]
    date_strs = [d.strftime("%Y%m%d") if hasattr(d, "strftime") else str(d).replace("-", "") for d in recent]

    cache = _load_cache("mg_detail")
    if cache is None and PRIVATE_OFFLINE:
        logger.warning("  [mg_] 缓存缺失且 --offline，跳过")
        return {}
    if cache is None:
        rows = []
        # (接口名, 交易所后缀, 代码列位置, 融资余额列位置, 融券余量列位置)
        margin_apis = (
            ("stock_margin_detail_szse", "SZ", 0, 3, 4),
            ("stock_margin_detail_sse", "SH", 1, 3, 6),
        )
        for ds in date_strs:
            for fn_name, suffix, code_idx, fin_idx, sec_idx in margin_apis:
                try:
                    df = getattr(ak, fn_name)(date=ds)
                    if df is None or len(df) == 0:
                        continue
                    keep = {
                        "ts_code": df.iloc[:, code_idx].astype(str).str.split(".").str[0].str.zfill(6)
                                   + "." + suffix,
                        "fin": df.iloc[:, fin_idx].astype(float),
                        "sec": df.iloc[:, sec_idx].astype(float),
                    }
                    rows.append(pl.from_pandas(pd.DataFrame(keep).assign(
                        trade_date=pd.to_datetime(ds).date())))
                except Exception as e:  # noqa: BLE001 单日失败跳过
                    logger.warning("  [mg_] %s %s 拉取失败: %s", fn_name, ds, e)
            _time.sleep(MG_SLEEP)
        if not rows:
            logger.warning("  [mg_] 融资融券拉取失败，跳过")
            return {}
        cache = pl.concat(rows)
        _save_cache("mg_detail", cache)
        logger.info("  [mg_] 融资融券明细完成：%d 行（覆盖 %d 只标的）",
                    len(cache), cache["ts_code"].n_unique())

    out: dict[str, pl.Series] = {}
    for col, out_name in (("fin", "mg_fin_balance"), ("sec", "mg_sec_quantity")):
        if col in cache.columns:
            s = _series_from_long(panel, cache.rename({col: "value"}), "value", out_name)
            if s is not None:
                out[out_name] = s
    return out


# 私有因子 builder 注册表：在此注册后自动并入面板
# 实现中返回空 dict 的族（mf_/hk_/inst_）为「仅东财源，按约束跳过」，见各 docstring
PRIVATE_FACTOR_BUILDERS: dict[str, object] = {
    "mf_": build_mf_factors,      # ⏸️ 仅东财源，未实现
    "hk_": build_hk_factors,      # ⏸️ 仅东财源 + 披露规则调整，未实现
    "inst_": build_inst_factors,  # ⏸️ 仅东财源，未实现
    "fund_": build_fund_factors,  # ✅ 百度股市通日频估值
    "ind_": build_ind_factors,    # ✅ 申万官网行业分类 + 指数
    "mg_": build_mg_factors,      # ✅ 交易所官网融资融券（近 60 日）
}


def build_private_factors(panel: pl.DataFrame) -> dict[str, pl.Series]:
    """汇总所有已实现的私有因子 builder，返回 {列名: Series}。

    调用链：主流程在量价因子之后调用；返回的空实现不会产生任何列。
    新增私有因子族：在 PRIVATE_FACTOR_BUILDERS 注册一个 (prefix, builder) 即可。
    """
    out: dict[str, pl.Series] = {}
    for prefix, builder in PRIVATE_FACTOR_BUILDERS.items():
        try:
            cols = builder(panel)  # type: ignore[operator]
            if cols:
                out.update(cols)
                logger.info("私有因子族 %s: 产出 %d 列", prefix, len(cols))
        except Exception as e:  # noqa: BLE001 私有因子失败不影响量价因子
            logger.warning("私有因子族 %s 计算失败，跳过: %s", prefix, e)
    return out


# ---------------------------------------------------------------------------
# 4. 主流程
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler("build_feature_panel.log", encoding="utf-8"),
                  logging.StreamHandler()],
    )
    ap = argparse.ArgumentParser(description="从 DuckDB 前复权日线构建量价因子面板")
    ap.add_argument("--duckdb-path", default=str(DB_PATH),
                    help="DuckDB 路径（默认 data/ohlcv_hfq.duckdb，后复权）")
    ap.add_argument("--start", default="2001-01-01", help="起始日期（默认 2001-01-01）")
    ap.add_argument("--end", default=None,
                    help="截止日期（默认自动取 ohlcv 库中最后交易日，随数据更新自动前移）")
    ap.add_argument("--out", default=None,
                    help="输出 parquet 路径（默认 data/feature_panel_raw.parquet）")
    ap.add_argument("--batch_stocks", type=int, default=200, help="分批写入的股票个数")
    ap.add_argument("--factors-chunk-size", type = int, default=20, help="分批计算因子")
    ap.add_argument("--limit-dates", type=int, default=0, help="只保留最近 N 个交易日（试算用，0=全部）")
    ap.add_argument("--limit-stocks", type=int, default=0,
                    help="私有因子只拉取前 N 只股票（试算用，0=全部；ind_/mg_ 不受此限制）")
    ap.add_argument("--no-private", action="store_true", help="跳过私有因子钩子（默认会调用）")
    ap.add_argument("--offline", action="store_true",
                    help="私有因子只读本地缓存，缓存缺失时跳过对应族（不发起网络请求）")
    ap.add_argument("--date-from", default=None,
                    help="增量模式：只计算该日期(含)之后的新增行并合并写回已有面板"
                         "（滚动因子自动回拉预热窗口，结果与全量重算一致；"
                         "私有因子强制 offline）")
    ap.add_argument("--incremental", action="store_true",
                    help="增量模式（自动探测：起点=旧面板最后日期，终点=库中最后日期；"
                         "--date-from/--end 可显式覆盖）")
    args = ap.parse_args(argv)

    out_path = Path(args.out or SCRIPTS_DIR.parent / "data" / "feature_panel_v3_344.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # --end 缺省自动 = 库中最后交易日（随 auto_data_update 增量更新自动前移）
    if args.end is None:
        db_max = _db_max_date(args.duckdb_path)
        if db_max is None:
            logger.error("无法确定库中最后交易日（库为空或表不存在）：%s", args.duckdb_path)
            return 1
        args.end = db_max.isoformat()
        logger.info("--end 未指定，自动取库中最后交易日 %s", args.end)

    # 增量模式判定：显式 --date-from 或 --incremental 标志
    incremental = args.incremental or args.date_from is not None
    if incremental and args.date_from is None:
        # 自动起点 = 旧面板最后日期（旧面板不存在 → 回退全量模式）
        if out_path.exists():
            old_max = pl.scan_parquet(out_path).select(pl.max("trade_date")).collect().item()
            args.date_from = old_max.isoformat()
            logger.info("--date-from 未指定，自动取旧面板最后日期 %s", args.date_from)
        else:
            logger.warning("旧面板不存在，无法增量，按全量模式执行")
            incremental = False

    # 增量模式：私有因子强制 offline（只 join 缓存；缓存缺新日期 → null）
    if incremental and not args.offline:
        logger.warning("增量模式强制 --offline：私有因子只读缓存；"
                       "如需更新私有因子数据请单独在线跑一次全量")
    global PRIVATE_OFFLINE
    PRIVATE_OFFLINE = args.offline or incremental
    if incremental and args.limit_dates > 0:
        logger.error("--date-from/--incremental 与 --limit-dates 互斥（增量模式不可试算）")
        return 2

    logger.info("=" * 70)
    logger.info("构建 feature_panel | %s ~ %s | 输出: %s%s",
                args.start, args.end, out_path,
                f" | 增量模式 date_from={args.date_from}" if incremental else "")
    logger.info("=" * 70)

    # 1. 加载 + 派生（基础面板，含 OHLCV/派生列，全量常驻 ~1.5 GB）
    #    增量模式：读取窗口回拉预热（滚动因子需要历史），计算后丢弃预热行
    t0 = time.time()
    if incremental:
        date_from = dt.date.fromisoformat(args.date_from)
        warm_start = (date_from - dt.timedelta(days=WARMUP_DAYS)).isoformat()
        logger.info("增量预热: 读取 %s 起（滚动窗口完整），只输出 %s 之后的行",
                    warm_start, args.date_from)
        panel = load_panel(args.duckdb_path, warm_start, args.end, args.limit_dates)
    else:
        panel = load_panel(args.duckdb_path, args.start, args.end, args.limit_dates)

    # 试算模式：同时截断分批计算的股票范围（--limit-stocks 对量价因子同样生效）
    if args.limit_stocks > 0:
        keep = panel["ts_code"].unique().to_list()[: args.limit_stocks]
        panel = panel.filter(pl.col("ts_code").is_in(keep))
        logger.info("试算模式: 仅保留 %d 只股票", len(keep))

    # 2. 私有因子（可选钩子，全量一次计算后并入基础面板；量价因子在分批阶段算）
    if not args.no_private:
        private_cols = build_private_factors(panel)
        if private_cols:
            # 私有因子列统一 sanitize（inf→null，clip ±1e6），与因子引擎输出同标准
            from aurumq_rl.factors.registry import sanitize_factor_series
            panel = panel.with_columns(
                [sanitize_factor_series(s).alias(name) for name, s in private_cols.items()]
            )
            # fund_/mg_ 是低频快照（百度估值约 15 日一条、交易所两融约 60 日窗口），
            # 在面板中天然稀疏——估值/余额为慢变量，组内前向填充（只用过去值，
            # 无未来泄露；每股上市前保持 null 由模型处理），覆盖率 12% → ~100%。
            ffill_cols = [name for name in private_cols
                          if name.startswith(("fund_", "mg_"))]
            if ffill_cols:
                panel = panel.with_columns([
                    pl.col(c).fill_null(strategy="forward").over("ts_code")
                    for c in ffill_cols
                ])
            del private_cols
            gc.collect()
    else:
        logger.info("--no-private，跳过私有因子")

    # 2.5 真实化占位列（需在量价因子计算前完成，industry/sub_industry 是引擎输入）
    # cap ← 百度总市值（缺失日回退占位 1.0）
    if "fund_total_mv" in panel.columns:
        panel = panel.with_columns(
            pl.when(pl.col("fund_total_mv") > 0)
            .then(pl.col("fund_total_mv"))
            .otherwise(pl.col("cap"))
            .alias("cap")
        )
        logger.info("cap 已替换为真实市值（fund_total_mv）")
    # industry/sub_industry ← 申万一级（ind_stock_map 缓存；无申万二级，sub_industry 降级同值）
    ind_map_path = PRIVATE_CACHE_DIR / "ind_stock_map.parquet"
    if ind_map_path.exists():
        ind_map = pl.read_parquet(ind_map_path).select(
            ["ts_code", pl.col("ind_sw_code").cast(pl.Utf8).alias("industry")]
        )
        panel = panel.drop(["industry", "sub_industry"]).join(ind_map, on="ts_code", how="left")
        panel = panel.with_columns([
            pl.col("industry").fill_null("SINGLE").alias("industry"),
            pl.col("industry").alias("sub_industry"),
        ])
        logger.info("industry/sub_industry 已替换为申万一级行业")
    else:
        logger.info("ind_stock_map 缓存不存在，industry/sub_industry 保持占位 SINGLE")

    # 3. 注册量价因子，确定输出列清单（KEY_COLS + __kdays_listed + 私有因子列 + 因子 id，固定顺序）
    ids, factors = _registered_factor_ids()
    private_cols_out = [c for c in panel.columns
                        if c not in KEY_COLS + ("stock_code", "sub_industry", "industry",
                                                "__kdays_listed")
                        and not c.startswith(("open", "high", "low", "close", "volume", "amount",
                                              "vwap", "returns", "cap", "adv"))
                        and c not in ids]
    out_cols = list(KEY_COLS) + ["__kdays_listed"] + private_cols_out + ids
    logger.info("输出列清单: %d 列（量价 %d + 私有 %d）",
                len(out_cols), len(ids), len(private_cols_out))

    # 4. 量价因子分批计算 + 流式写入 parquet（控制内存峰值与 CPU 负载）
    if incremental:
        # 增量：因子计算后只保留新日期行 → 合并写回已有面板（幂等）
        inc_out = out_path.with_name(out_path.stem + "_inc_tmp.parquet")
        compute_panel_chunked(panel, ids, factors, out_cols, inc_out, args.batch_stocks, args.factors_chunk_size,
                              keep_from=date_from)
        if not inc_out.exists():
            # 库中无 date_from 之后的数据（全部被 keep_from 过滤空，
            # ParquetWriter 从未创建输出文件）→ 无新行，面板未变更
            db_max = panel["trade_date"].max()
            logger.info("无新日期行: 库中数据截至 %s, date_from=%s, 面板未变更",
                        db_max, args.date_from)
            return 0
        new_rows = pl.read_parquet(inc_out)
        logger.info("增量计算完成: %d 个新日期行（%s ~ %s）",
                    len(new_rows), new_rows["trade_date"].min(), new_rows["trade_date"].max())
        merge_incremental(out_path, new_rows, out_cols)
        # 先释放 read_parquet 的内存映射句柄再删临时文件：
        # Windows 下 DataFrame 存活期间文件被 mmap 锁定，unlink 报 WinError 5
        del new_rows
        gc.collect()
        try:
            inc_out.unlink(missing_ok=True)
        except PermissionError:
            logger.warning("临时文件 %s 删除失败（被占用），残留无害：下次运行会覆盖", inc_out)
    else:
        compute_panel_chunked(panel, ids, factors, out_cols, out_path, args.batch_stocks, args.factors_chunk_size)

    logger.info("已写入 %s (%.1f MB, 用时 %.1f 分钟)",
                out_path, out_path.stat().st_size / 1e6, (time.time() - t0) / 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
