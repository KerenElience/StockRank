"""Compute proximity-weighted target_y from realized_returns + market_returns.

Per spec §2:
    y_t = (1.0 * max(0, excess_T+1)
         + 0.6 * max(0, excess_T+2)
         + 0.3 * max(0, excess_T+3)) / 1.9

where excess_T+d = pct_chg_T+d - eq_weight_market_pct_T+d for each (date, stock).

T+1 comes directly from realized_returns. T+2 and T+3 are obtained by
self-shifting the same table on trade_date: at anchor trade_date D,
T+2 == realized_returns[trade_date == D's next trading day]'s pct_chg_t_plus_1.

Rows where T+3 (i.e. anchor date's third forward trading day) is missing
in the panel are DROPPED — no partial-window y is emitted.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from scipy.stats import norm

import polars as pl


logger = logging.getLogger(__name__)


W1, W2, W3 = 0.3, 0.6, 1.0
W_SUM = W1 + W2 + W3  # 1.9

def compute_target_y(
    realized: pl.DataFrame,
    market: pl.DataFrame,
) -> pl.DataFrame:
    """Build (trade_date, ts_code, y) frame from realized + market frames.

    Parameters
    ----------
    realized : pl.DataFrame
        Schema: trade_date, ts_code, pct_chg_t_plus_1 (float).
        Each row's ``pct_chg_t_plus_1`` is the t+1 close-to-close return for
        that stock from the next trading day after ``trade_date``.
    market : pl.DataFrame
        Schema: trade_date, eq_weight_pct_chg_t_plus_1 (float).

    Returns
    -------
    pl.DataFrame  schema: trade_date, ts_code, y (float)
        Anchored at the original trade_date. Rows missing T+2 or T+3 in
        the panel are dropped.
    """
    # 1. Build a (date → ordinal index) for self-shift via inner-join.
    cal = (
        realized.select("trade_date").unique().sort("trade_date")
        .with_row_index("d")
    )
    realized = realized.join(cal, on="trade_date")
    market = market.join(cal, on="trade_date")

    def shift(df, offset, value_col, alias, with_code):
        cols = [ (pl.col("d") - offset).alias("d") ]
        if with_code:
            cols.append("ts_code")
        cols.append( pl.col(value_col).alias(alias))
        return df.select(cols)
    
    # 2. Per-stock self-join at date_idx + 1 (T+2 anchor) and date_idx + 2 (T+3 anchor).
    r1 = shift(realized, 1, "pct_chg", "pct_t_plus_1", True)
    r2 = shift(realized, 2, "pct_chg", "pct_t_plus_2", True)
    m1 = shift(market, 1, "eq_pct", "mkt_t_plus_1", False)
    m2 = shift(market, 2, "eq_pct", "mkt_t_plus_2", False)

    # 3. Anchor on realized's original rows; inner-join shifts (drops boundaries).
    base = (
        realized.select(["trade_date", "ts_code", "d", "pct_chg"])
        .join(market.select(["d", "eq_pct"]),
              on = "d", how = "inner")
        .join(r1, on = ["d", "ts_code"], how="inner")
        .join(r2, on = ["d", "ts_code"], how="inner")
        .join(m1, on = "d", how="inner")
        .join(m2, on = "d", how="inner")
    )
    excess = lambda p, mk: pl.max_horizontal(0.0, pl.col(p) - pl.col(mk))

    # 4. Compute excess per horizon, clip max(0, ·), weight + sum.
    y = (
        W1*excess("pct_chg", "eq_pct")
        + W2 * excess("pct_t_plus_1", "mkt_t_plus_1")
        + W3 * excess("pct_t_plus_2", "mkt_t_plus_2")
    ) / W_SUM

    out = (base.with_columns(y.alias("y"))
           .select(["trade_date", "ts_code", "y"])
           .filter(pl.col("y").is_not_null()))
    return out

def compute_gaussian_rank(
    realized: pl.DataFrame
):
    panel = realized.with_columns(
        pl.col("pct_chg").rank(method="average").over("trade_date").alias("rank"),
        pl.col("pct_chg").count().over("trade_date").alias("N")
    ).with_columns(
        (pl.col("rank") / (pl.col("N")+1)).alias("percentile")
    ).with_columns(
        pl.col("percentile")
        .map_batches(lambda s: norm.ppf(s.to_numpy()), return_dtype=pl.Float32)
        .alias("gaussian_rank")
    )
    return panel.select(["trade_date", "ts_code", "rank", "gaussian_rank"])

def main(argv: list[str] | None = None) -> int:
    """CLI: read realized_returns + market_returns from a bundle dir, write target_y.parquet."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="data/factors", type=Path)
    ap.add_argument("--out", type=Path, default=None,
                    help="Defaults to <bundle>/target_y.parquet")
    args = ap.parse_args(argv)

    out_path = args.out or (args.bundle / "target_y.parquet")
    realized = pl.read_parquet(args.bundle / "realized_returns.parquet").select(
        ["trade_date", "ts_code", "pct_chg"]
    )
    market = pl.read_parquet(args.bundle / "market_returns.parquet").select(
        ["trade_date", "eq_pct"]
    )
    logger.info("realized: %d rows  market: %d rows", len(realized), len(market))

    rank_y = compute_gaussian_rank(realized)
    out = compute_target_y(realized, market)
    out = out.join(rank_y, on= ["trade_date", "ts_code"], how = "left")
    logger.info("output: %d rows  dates=%d  stocks=%d  y_mean=%.6f  y_std=%.6f" \
                "rank: gaussian_rank_mean=%.6f gaussian_rank_std=%.6f",
                len(out), out["trade_date"].n_unique(), out["ts_code"].n_unique(),
                out["y"].mean(), out["y"].std(),
                out["gaussian_rank"].mean(), out["gaussian_rank"].std())
    
    out.write_parquet(out_path, compression="zstd", compression_level=10)
    logger.info("wrote %s (%.1f MB)", out_path, out_path.stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
