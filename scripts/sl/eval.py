"""Path 1 eval metrics (spec §3).

All metrics here are pure functions over polars DataFrames or numpy arrays.
The CLI at the bottom is a thin wrapper that joins (predictions, target_y,
realized_returns) and prints the metric block.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Pure metric functions
# ------------------------------------------------------------------ #

def compute_mean_top50_proximity_excess(df: pl.DataFrame, top_k: int = 50) -> float:
    """Mean across days of the daily mean-actual-y over top-k by score.

    df: (trade_date, ts_code, score, actual_y). NaN actual_y rows excluded.
    """
    df = df.drop_nulls(["score", "actual_y"])
    if len(df) == 0:
        return 0.0
    daily_means = (
        df.sort(["trade_date", "score"], descending=[False, True])
          .group_by("trade_date", maintain_order=True)
          .head(top_k)
          .group_by("trade_date", maintain_order=True)
          .agg(pl.col("actual_y").mean().alias("topk_mean"))
    )
    return float(daily_means["topk_mean"].mean())


def compute_spearman(df: pl.DataFrame) -> float:
    """Spearman rank correlation between score and actual_y across all rows."""
    df = df.drop_nulls(["score", "actual_y"])
    if len(df) < 2:
        return 0.0
    rho, _ = spearmanr(df["score"].to_numpy(), df["actual_y"].to_numpy())
    if not np.isfinite(rho):
        return 0.0
    return float(rho)


def compute_top50_hit_rates(df: pl.DataFrame, top_k: int = 50) -> dict[str, float]:
    """Top-k hit decomposition (spec §3.3).

    df must have columns: trade_date, ts_code, score, e1 (T+1 excess), e2, e3.
    """
    df = df.drop_nulls(["score", "e1", "e2", "e3"])
    if len(df) == 0:
        return {"top50_T1_hit_rate": 0.0, "top50_T13_hit_rate": 0.0, "top50_T1_avg_excess": 0.0}
    topk = (
        df.sort(["trade_date", "score"], descending=[False, True])
          .group_by("trade_date", maintain_order=True)
          .head(top_k)
    )
    return {
        "top50_T1_hit_rate": float((topk["e1"] > 0).mean()),
        "top50_T13_hit_rate": float(((topk["e1"] > 0) | (topk["e2"] > 0) | (topk["e3"] > 0)).mean()),
        "top50_T1_avg_excess": float(topk["e1"].mean()),
    }


def compute_ece_10bin(pred: np.ndarray, actual: np.ndarray) -> float:
    """Expected Calibration Error binned to 10 quantiles of predictions.

    For each prediction-quantile bin, compare bin's mean prediction vs bin's
    mean actual. Weighted by bin size. Standard ECE definition.
    """
    pred = np.asarray(pred, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    mask = np.isfinite(pred) & np.isfinite(actual)
    pred, actual = pred[mask], actual[mask]
    if len(pred) < 10:
        return 0.0

    quantiles = np.quantile(pred, np.linspace(0, 1, 11))
    quantiles[0] -= 1e-9
    quantiles[-1] += 1e-9
    bin_idx = np.digitize(pred, quantiles[1:-1], right=False)
    n = len(pred)
    ece = 0.0
    for b in range(10):
        in_bin = bin_idx == b
        if not in_bin.any():
            continue
        ece += (in_bin.sum() / n) * abs(pred[in_bin].mean() - actual[in_bin].mean())
    return float(ece)


# ------------------------------------------------------------------ #
# CLI
# ------------------------------------------------------------------ #

H1 = (dt.date(2025, 7, 1), dt.date(2025, 9, 30))
H2 = (dt.date(2025, 10, 1), dt.date(2025, 12, 31))


def _load_is_limit_up() -> pl.DataFrame | None:
    """读 raw 面板的 BINARY_limit_up（当日 close vs 前收，不复权判定）→ is_limit_up。

    判定与 build_feature_panel 同源（ohlcv_origin 现算），面板覆盖 2001~最新，
    VAL/H1/H2 全窗口可用；面板不存在/缺列时返回 None（evaluate 退化为仅全市场）。
    """
    # parents[2] = 项目根（本文件在 scripts/p3/ 下）
    p = Path(__file__).resolve().parents[2] / "data" / "p3_4070_long" / "feature_panel_raw.parquet"
    if not p.exists():
        return None
    lf = pl.scan_parquet(p)
    if "BINARY_limit_up" not in lf.collect_schema():
        return None
    return (
        lf.select(["trade_date", "ts_code", "BINARY_limit_up"])
        .collect()
        .with_columns(
            pl.col("BINARY_limit_up").cast(pl.Boolean).alias("is_limit_up")
        )
        .select(["trade_date", "ts_code", "is_limit_up"])
    )


def compute_top50_limit_split(df: pl.DataFrame, top_k: int = 50) -> dict:
    """全市场每日 top-k by score → 按当日是否涨停拆两桶 → 各组日先均指标。

    口径（2026-09 用户指定）：**先取全市场 top-k（不预滤任何组）再按组拆**——
    回答"模型在可交易（非涨停）股票上的选股质量"。涨停 = 预测锚定日 T 已涨停
    （次日无法按模型买入），与推理端剔除逻辑一致。

    df 须含列: trade_date, ts_code, score, actual_y, e1, is_limit_up(布尔)。
    每组指标: n_rows(行数) / n_dates(有样本的交易日数) /
              mean_actual_y 与 mean_e1(每日组内均值 → 对日平均，与 primary 同口径) /
              t1_hit_rate(组内行级 e1>0 占比)。
    """
    if df.is_empty() or "is_limit_up" not in df.columns:
        return {"limit_up_top50": None, "non_limit_up_top50": None,
                "limit_up_share_in_top50": None}
    topk = (
        df.sort(["trade_date", "score"], descending=[False, True])
        .group_by("trade_date", maintain_order=True)
        .head(top_k)
    )

    def _bucket(flag: bool) -> dict:
        sub = topk.filter(pl.col("is_limit_up") == flag)
        if sub.height == 0:
            return {"n_rows": 0, "n_dates": 0,
                    "mean_actual_y": 0.0, "mean_e1": 0.0, "t1_hit_rate": 0.0}
        daily = sub.group_by("trade_date", maintain_order=True).agg(
            pl.col("actual_y").mean().alias("m_y"),
            pl.col("e1").mean().alias("m_e1"),
        )
        return {
            "n_rows": int(sub.height),
            "n_dates": int(daily.height),
            "mean_actual_y": float(daily["m_y"].mean()),
            "mean_e1": float(daily["m_e1"].mean()),
            "t1_hit_rate": float((sub["e1"] > 0).mean()),
        }

    share = float(
        topk.group_by("trade_date", maintain_order=True)
        .agg(pl.col("is_limit_up").mean().alias("s"))["s"].mean()
    )
    return {
        "limit_up_top50": _bucket(True),
        "non_limit_up_top50": _bucket(False),
        "limit_up_share_in_top50": share,
    }


def evaluate(
    predictions: pl.DataFrame,
    target_y: pl.DataFrame,
    realized: pl.DataFrame,
    market: pl.DataFrame,
    window: tuple[dt.date, dt.date],
    top_k: int = 50,
) -> dict:
    """Compute the §3 metric block on a (predictions, target_y) join over `window`.

    Joins predictions ⨝ target_y on (trade_date, ts_code) inner; restricts
    to ``window``. Computes T+1/T+2/T+3 excess returns inline for hit-rate.
    Output: 全市场指标 + limit_up_split（全市场 top-k 按当日涨停拆组，面板可用时）。
    """
    lo, hi = window
    pred_w = predictions.filter((pl.col("trade_date") >= lo) & (pl.col("trade_date") <= hi))
    y_w = target_y.filter((pl.col("trade_date") >= lo) & (pl.col("trade_date") <= hi))
    df = pred_w.join(y_w, on=["trade_date", "ts_code"], how="inner")
    df = df.rename({"y": "actual_y"})
    limit_df = _load_is_limit_up()
    if limit_df is not None:
        df = df.join(limit_df, on=["trade_date", "ts_code"], how="left").with_columns(
            # 面板缺记录的行(理论只有停牌边界)保守归入非涨停桶
            pl.col("is_limit_up").fill_null(False)
        )

    all_dates = realized.select("trade_date").unique().sort("trade_date").with_row_index("date_idx")
    realized_w_idx = realized.join(all_dates, on="trade_date")
    market_w_idx = market.join(all_dates, on="trade_date")

    def _shift(rdf: pl.DataFrame, k: int, alias: str) -> pl.DataFrame:
        return rdf.select(
            (pl.col("date_idx") - k).alias("anchor_idx"),
            pl.col("ts_code"),
            pl.col("pct_chg_t_plus_1").alias(alias),
        )

    def _shift_market(mdf: pl.DataFrame, k: int, alias: str) -> pl.DataFrame:
        return mdf.select(
            (pl.col("date_idx") - k).alias("anchor_idx"),
            pl.col("eq_weight_pct_chg_t_plus_1").alias(alias),
        )

    df = df.join(all_dates, on="trade_date").rename({"date_idx": "anchor_idx"})
    df = df.join(_shift(realized_w_idx, 0, "pct_t_plus_1"), on=["anchor_idx", "ts_code"], how="left")
    df = df.join(_shift(realized_w_idx, 1, "pct_t_plus_2"), on=["anchor_idx", "ts_code"], how="left")
    df = df.join(_shift(realized_w_idx, 2, "pct_t_plus_3"), on=["anchor_idx", "ts_code"], how="left")
    df = df.join(_shift_market(market_w_idx, 0, "market_t_plus_1"), on="anchor_idx", how="left")
    df = df.join(_shift_market(market_w_idx, 1, "market_t_plus_2"), on="anchor_idx", how="left")
    df = df.join(_shift_market(market_w_idx, 2, "market_t_plus_3"), on="anchor_idx", how="left")
    df = df.with_columns(
        (pl.col("pct_t_plus_1") - pl.col("market_t_plus_1")).alias("e1"),
        (pl.col("pct_t_plus_2") - pl.col("market_t_plus_2")).alias("e2"),
        (pl.col("pct_t_plus_3") - pl.col("market_t_plus_3")).alias("e3"),
    )

    df = df.drop_nulls(["e1", "e2", "e3", "actual_y", "score"])

    primary = compute_mean_top50_proximity_excess(df, top_k=top_k)
    spearman = compute_spearman(df)
    hit = compute_top50_hit_rates(df, top_k=top_k)
    ece = compute_ece_10bin(df["score"].to_numpy(), df["actual_y"].to_numpy())
    split = compute_top50_limit_split(df, top_k=top_k)

    return {
        "n_rows": len(df),
        "n_dates": df["trade_date"].n_unique(),
        "primary_mean_top50_proximity_excess": primary,
        "spearman": spearman,
        "ece_10bin": ece,
        **hit,
        "limit_up_split": split,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: print eval metrics for a predictions parquet on H1 and H2."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True, type=Path,
                    help="Parquet with (trade_date, ts_code, score) columns")
    ap.add_argument("--bundle", default="data/p3_4070_long", type=Path)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--out", type=Path, default=None,
                    help="Optional JSON output of the metric blocks")
    args = ap.parse_args(argv)

    predictions = pl.read_parquet(args.predictions)
    target_y = pl.read_parquet(args.bundle / "target_y.parquet")
    realized = pl.read_parquet(args.bundle / "realized_returns.parquet").select(
        ["trade_date", "ts_code", "pct_chg_t_plus_1"]
    )
    market = pl.read_parquet(args.bundle / "market_returns.parquet").select(
        ["trade_date", "eq_weight_pct_chg_t_plus_1"]
    )

    h1 = evaluate(predictions, target_y, realized, market, H1, args.top_k)
    h2 = evaluate(predictions, target_y, realized, market, H2, args.top_k)

    out = {"H1": h1, "H2": h2}
    print(json.dumps(out, indent=2, default=str))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, default=str))
        logger.info("wrote %s", args.out)
    return 0

if __name__ == "__main__":
    sys.exit(main())
