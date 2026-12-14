#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在训练窗口上扫描「事前波动率分位下限」，选出使 top50 超额最稳的阈值。

做法：
  1. 加载已训练的 LightGBM 模型（不重训）
  2. 对训练窗口分块推理（pyarrow 逐 row group 读，memory_map=False，避开 mmap 撑爆 RSS）
  3. 逐日按「波动率分位 >= 阈值」过滤后取 score 前 50
  4. 按年汇总超额，用「跨年 ICIR = 年超额均值 / 年超额标准差」作为稳健性指标

用法：
  e:/code/venv/Scripts/python.exe scripts/model/scan_vol_floor.py \
      --model runs/tdx_no_extra_202610141019/lgb_model.pt \
      --start 2016-01-01 --end 2022-12-04 --top-k 50
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import polars as pl
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.common.paths import ORIGIN_DB, RAW_PAENL

logger = logging.getLogger(__name__)

BY = ["trade_date", "stock_code"]
KEY = ("trade_date", "stock_code")
BATCH_ROWS = 50_000
CANDIDATES = [i/100 for i in range(0, 76)]


def predict_window(model: lgb.Booster, panel: Path, start, end,
                   batch_rows: int = BATCH_ROWS) -> pl.DataFrame:
    """对 [start, end] 窗口分块推理，返回 (trade_date, stock_code, score)。

    特征顺序必须与训练时一致 = parquet 列顺序去掉 by 列（lgb_train 用 df.drop(by).to_numpy()）。
    """
    pf = pq.ParquetFile(panel, memory_map=False)
    feats = [c for c in pf.schema_arrow.names if c not in BY]
    need = list(KEY) + feats
    if len(feats) != model.num_feature():
        raise RuntimeError(f"特征数不匹配: 面板 {len(feats)} vs 模型 {model.num_feature()}")

    parts, done = [], 0
    for batch in pf.iter_batches(batch_size=batch_rows, columns=need):
        d = pl.from_arrow(batch)
        d = d.filter(pl.col("trade_date").is_between(start, end))
        if d.height == 0:
            continue
        score = model.predict(d.drop(BY).select(feats).to_numpy(), num_iteration=model.best_iteration)
        parts.append(d.select(BY).with_columns(pl.Series("score", score)))
        done += d.height
        del d, batch
        if done % 500_000 < batch_rows:
            logger.info("  已推理 %d 行", done)

    out = pl.concat(parts).sort(BY)
    logger.info("推理完成: %d 行 (%s ~ %s)", len(out), start, end)
    return out


def load_vol_and_ret(start, end) -> pl.DataFrame:
    """取 20 日波动率（前置窗口多取 40 个自然日做 warm-up）与 10 日前瞻收益。"""
    con = duckdb.connect(str(ORIGIN_DB), read_only=True)
    px = con.execute(
        """
        SELECT stock_code, date AS trade_date, pct_chg
        FROM stock_daily WHERE date >= ?::DATE - 60  AND date <= ?::DATE ORDER BY stock_code, date
        """, [str(start), str(end)]).pl()
    con.close()
    px = px.with_columns(pl.col("pct_chg").rolling_std(20).over("stock_code").alias("vol20"))
    return px.select(["stock_code", "trade_date", "vol20"])


def scan(pred: pl.DataFrame, vol: pl.DataFrame, label: pl.DataFrame,
         top_k: int, candidates: list[float]) -> pl.DataFrame:
    """逐候选阈值：逐日选 top_k，按年汇总超额收益。"""
    df = (pred.join(vol, on=list(KEY), how="left")
          .join(label, on=list(KEY), how="left")
          .drop_nulls(["vol20", "ret_10"]))
    df = df.with_columns(
        (pl.col("vol20").rank().over("trade_date") / pl.len().over("trade_date")).alias("vp"),
        pl.col("trade_date").dt.year().alias("yr"),
    )
    # 每日基准（等权全市场）
    bench = df.group_by("trade_date").agg(pl.col("ret_10").mean().alias("bench"))
    df = df.join(bench, on="trade_date")

    rows = []
    for thr in candidates:
        picks = []
        for (_,), g in df.group_by(["trade_date"], maintain_order=True):
            pool = g.filter(pl.col("vp") >= thr) if thr > 0 else g
            if pool.height < top_k:          # 池子不足则退回全市场，避免当日缺仓
                pool = g
            picks.append(pool.sort("score", descending=True).head(top_k))
        sel = pl.concat(picks)
        yearly = (sel.group_by("yr")
                  .agg((pl.col("ret_10").mean() - pl.col("bench").mean()).alias("excess"))
                  .sort("yr"))
        e = yearly["excess"].to_numpy()
        daily_excess = sel["ret_10"] - sel["bench"]
        rows.append({
            "阈值": thr,
            "年均超额%": float(e.mean() * 100),
            "年std%": float(e.std(ddof=1) * 100),
            "跨年ICIR": float(e.mean() / (e.std(ddof=1) + 1e-12)),
            "最差年%": float(e.min() * 100),
            "正超额年数": int((e > 0).sum()),
            "年数": len(e),
            "日胜率%": float((daily_excess > 0).mean() * 100),
            "top50波动分位": float(sel["vp"].median()),
        })
    return pl.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    ap = argparse.ArgumentParser(description="训练窗口上扫描波动率分位下限")
    ap.add_argument("--model", required=True, type=Path, help="lgb_model.pt")
    ap.add_argument("--panel", default=RAW_PAENL, type=Path, help="因子面板 parquet")
    ap.add_argument("--target", default=ROOT / "data" / "target_y.parquet", type=Path)
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default="2022-12-04")
    ap.add_argument("--top-k", default=50, type=int)
    ap.add_argument("--out", default=None, type=Path)
    args = ap.parse_args(argv)

    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)

    model = lgb.Booster(model_file=str(args.model))
    logger.info("模型载入: %d 棵树, best_iter=%d, %d 特征",
                model.num_trees(), model.best_iteration, model.num_feature())

    pred = predict_window(model, args.panel, start, end)
    vol = load_vol_and_ret(start, end)
    label = (pl.scan_parquet(args.target)
             .select(["stock_code", "trade_date", "ret_10"])
             .filter(pl.col("trade_date").is_between(start, end)).collect())
    
    out = scan(pred, vol, label, args.top_k, CANDIDATES)
    print(out)
    if args.out:
        out.write_csv(args.out)
        # out.write_json(args.out)
        logger.info("已写出 %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
