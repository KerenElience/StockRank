"""Compute proximity-weighted target_y from realized_returns + market_returns.

与 `target.py` 的唯一区别在中性化口径：

    target.py               y_resid = y_valid - mean over (trade_date, industry, cap_bucket)
    target_y_neutralized    y_resid = y_valid - P_[行业哑变量, log(自由流通市值)] y_valid（逐日）

后者与 rankz 特征面板的 `design_q`（`rankz_features.py`）使用同一投影基，
标签与特征落在同一子空间，避免标签比特征多删一层（原桶策略日均 202 个参数，
线性投影日均 58 个）。上市不足 `MIN_LISTED_DAYS` 自然日的次新股不参与中性化
样本（其标签置 null），与 rankz 的行级剔除口径一致。

Per spec §2:
    buy in t+1,
    sell in t+1+d,
    y_t = log(open_adj[t+1+d] / open_adj[t+1])

y_excess = log(open[t+1+d]/open[t+1]) - log(benchmark[t+1+d]/benchmark[t+1])
benchmark use daily averge returns

输出每个持有期 d 的 ret_d、y_excess_d、y_resid d、gaussian_rank{d} 与
等频分桶 relevance{d}（0 最差、n_buckets-1 最好）；中间列 y_rank_pct{d} 不落盘。

T+1 comes directly from realized_returns. T+2 and T+3 are obtained by
self-shifting the same table on trade_date: at anchor trade_date D,
T+2 == realized_returns[trade_date == D's next trading day]'s pct_chg_t_plus_1.

Rows where T+3 (i.e. anchor date's third forward trading day) is missing
in the panel are DROPPED — no partial-window y is emitted.
"""
from __future__ import annotations

import argparse
import duckdb
import logging
import sys
import numpy as np
from pathlib import Path

import polars as pl
from scipy.stats import norm

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
from scripts.common.paths import ORIGIN_DB, STATUS_DB, SW_INDUSTRY
from scripts.common.universe import (MIN_LISTED_DAYS, first_seen_join,
                                     listed_days_expr, mainboard_sql)
from scripts.common.windows import HOLD_DAYS

logger = logging.getLogger(__name__)

N_BUCKETS = 32
DEFAULT_PRICE_LIMIT = PROJECT_DIR / "data" / "price_limit.parquet"
DEFAULT_OUT = PROJECT_DIR / "data" / "target_y_neutralized.parquet"


def load_suspend(duckdb_path: str):
    """
    Load ST/suspend status for calculate returns
    """
    con = duckdb.connect(duckdb_path, read_only=True)
    query = f"""
    SELECT stock_code, date as trade_date, suspend
    FROM st_daily
    WHERE {mainboard_sql()}
    ORDER BY stock_code, CAST(date AS DATE)
    """
    df = con.execute(query).pl()
    con.close()
    logger.info("加载停牌(suspend)信息完成")
    return df

def linear_neutral_resid(y: pl.Expr, lc: pl.Expr) -> pl.Expr:
    """逐日对 [行业哑变量, log(cap)] 取残差（FWL：先组内去均值，再回归 lc）。

    null / inf 行不参与均值与回归，其残差为 null（与 rankz 的 isfinite 判据一致）。
    """
    ok = y.is_finite() & lc.is_finite()
    y = pl.when(ok).then(y).otherwise(None)
    lc = pl.when(ok).then(lc).otherwise(None)
    y_ind = y - y.mean().over(["trade_date", "industry"])
    lc_ind = lc - lc.mean().over(["trade_date", "industry"])
    denom = (lc_ind ** 2).sum().over("trade_date")
    beta = (
        pl.when(denom > 0)
        .then((y_ind * lc_ind).sum().over("trade_date") / denom)
        .otherwise(None)
    )
    return y_ind - beta * lc_ind


def compute_returns(db_path: Path, status_path: Path,
                    price_limit_path: Path,
                    entry_lag: int = 1, shift_days: list = None,
                    n_buckets: int = N_BUCKETS):
    """
    Calculate returns

    Args:
        - db_path: database which contain the price for daily, suggest use hfq data
        - status_path: database contained isST, suspend
        - price_limit_path: parquet contained limit_up, limit_down
        - entry_lag: how many days will buy the stock.
        - shift_days: used future D days to calculate the profit.
        - n_buckets: relevance 等频分桶数（2~127）。

    Return:
        - returns pl.DataFrame
    """
    if not 2 <= n_buckets <= 127:
        raise ValueError(f"n_buckets 必须在 2~127 之间，当前 {n_buckets}")
    if shift_days is None:
        shift_days = list(HOLD_DAYS)
    logger.info(f"默认计算{shift_days}持仓日对数收益及其rank（n_buckets={n_buckets}）")
    sw_path = SW_INDUSTRY.as_posix().replace("'", "''")
    con = duckdb.connect(db_path)
    query = f"""
    SELECT s.stock_code, s.date AS trade_date,
    s.open * s.adj_factor AS open,
    s.close * s.free_float_share AS cap,
    sw.sw_lvl1_code AS industry,
    {listed_days_expr('s.date')} AS listed_days
    FROM stock_daily s
    LEFT JOIN read_parquet('{sw_path}') sw
      ON sw.stock_code = s.stock_code AND sw.date = s.date
    {first_seen_join('fs', 's.stock_code')}
    WHERE {mainboard_sql('s.stock_code')}
    """
    df = con.execute(query).pl()
    con.close()
    suspend = load_suspend(status_path)
    price_limit = pl.read_parquet(price_limit_path)

    df = (df.join(suspend, on=["trade_date", "stock_code"], how="full", coalesce=True)
          .join(price_limit, on=["trade_date", "stock_code"], how="left")
          )
    ## 修复suspend（防御性）
    df = df.with_columns(
        pl.when((pl.col("suspend") == 1) & pl.col("open").is_not_null())
        .then(0)
        .otherwise(pl.col("suspend"))
        .alias("suspend")
    )
    df = df.sort(["trade_date", "stock_code"])
    #停牌日入场
    is_suspend = (pl.col("suspend") == 1).fill_null(False)

    #t+1日入场时涨停或t+1日一字板涨跌停无法买进(跌停视为买不到)
    entry_limit_up = (
        (pl.col("open_limit_up").shift(-1).over("stock_code").fill_null(0) == 1)
        | (pl.col("one_line_up").shift(-1).over("stock_code").fill_null(0) == 1)
        | (pl.col("one_line_down").shift(-1).over("stock_code").fill_null(0) == 1)
    )

    # 中性化样本：市值、行业与上市天数均有效
    base = (
        pl.col("cap").is_not_null() & (pl.col("cap") > 0)
        & pl.col("industry").is_not_null()
        & (pl.col("listed_days").fill_null(0) >= MIN_LISTED_DAYS)
    )
    lc = pl.when(base).then(pl.col("cap").log()).otherwise(None)

    for d in shift_days:
        # t+d日跌停，无法卖出
        exit_limit_down = (
            pl.col("limit_down").shift(-d-entry_lag).over("stock_code").fill_null(0) == 1
        )
        # 持有日内停牌(t+1 到 t+d)
        hold_suspend = pl.sum_horizontal([
            is_suspend.shift(-i).over("stock_code").fill_null(True).cast(pl.Int8)
            for i in range(entry_lag, entry_lag + d + 1)
        ]).alias(f"hold_suspened_{d}days")

        # 标签计算
        entry_open = pl.col("open").shift(-entry_lag).over("stock_code")
        exit_open = pl.col("open").shift(-entry_lag-d).over("stock_code")
        ratio = exit_open / entry_open
        df = df.with_columns(
            hold_suspend,
            pl.when(ratio.is_finite() & ratio.is_not_null() & (ratio > 0))
            .then(ratio.log())
            .otherwise(None).alias(f"ret_{d}")
        )
        invalid = (
            entry_limit_up |
            exit_limit_down |
            (pl.col(f"hold_suspened_{d}days") > 0) |
            pl.col(f"ret_{d}").is_null() |
            pl.col("open").is_null()  #停牌空数据剔除
        ).alias(f"y_invalid{d}")
        df = df.with_columns(
            invalid,
            pl.col(f"ret_{d}").mean().over("trade_date").alias("benchmark")
        ).with_columns(
            (pl.col(f"ret_{d}") - pl.col(f"benchmark")).alias(f"y_excess_{d}")
        ).drop([f"hold_suspened_{d}days", "benchmark"])
        logger.info("总数据: %d 条, 持仓日: %d 天, 无效数据: %d 条, 占比 %.3f",
                    len(df), d, len(df.filter(pl.col(f"y_invalid{d}")==1)),
                    len(df.filter(pl.col(f"y_invalid{d}")==1))/len(df) *100)

        # 逐日对 [行业哑变量, log(cap)] 线性投影取残差
        df = df.with_columns(
            pl.when(pl.col(f"y_invalid{d}") == 0)
            .then(pl.col(f"ret_{d}"))
            .otherwise(None)
            .alias(f"y_valid{d}"),
            pl.when(pl.col(f"y_invalid{d}") == 1)
            .then(None)
            .otherwise(pl.col(f"y_excess_{d}"))
            .alias(f"y_excess_{d}")
        ).with_columns(
            linear_neutral_resid(
                pl.when(base).then(pl.col(f"y_valid{d}")).otherwise(None), lc
            ).alias(f"y_resid{d}")
        ).with_columns(
            pl.col(f"y_resid{d}").rank().over("trade_date").alias(f"y_rank{d}"),
            pl.col(f"y_resid{d}").is_not_null().sum().over("trade_date").alias(f"N_valid{d}")
        )

        df = df.with_columns(
            ((pl.col(f"y_rank{d}") - 0.5) / pl.col(f"N_valid{d}")).alias(f"__rank_pct{d}")
        )
        rank_pct = df[f"__rank_pct{d}"].to_numpy()
        gaussian_rank_series = pl.Series(
            f"gaussian_rank{d}", norm.ppf(rank_pct).astype(np.float32)
        ).fill_nan(None)
        df = df.with_columns(
            gaussian_rank_series,
            (pl.col(f"__rank_pct{d}") * n_buckets)
            .floor().clip(0, n_buckets - 1).cast(pl.Int8)
            .alias(f"relevance{d}"),
        ).drop([f"y_invalid{d}", f"y_valid{d}", f"y_rank{d}",
                f"__rank_pct{d}", f"N_valid{d}"])
        logger.info("output: %d rows  dates=%d  stocks=%d hold days: %d\n" \
                    "rank: gaussian_rank_mean=%.6f gaussian_rank_std=%.6f",
                    len(df), df["trade_date"].n_unique(), df["stock_code"].n_unique(), d,
                    df[f"gaussian_rank{d}"].mean(), df[f"gaussian_rank{d}"].std())
    return df.with_columns(
            [pl.col(c).cast(pl.Float32)
             for c,t in df.schema.items()
             if t == pl.Float64]
        ).drop(["open", "cap", "industry", "listed_days", "limit_up", "limit_down",
                    "one_line_up", "one_line_down", "open_limit_up", "suspend"])


def main(argv: list[str] | None = None) -> int:
    """CLI: build target_y with per-day [industry, log(cap)] linear neutralization."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-path", default=ORIGIN_DB, type=Path)
    ap.add_argument("--status", default=STATUS_DB, type=Path)
    ap.add_argument("--price-limit", default=DEFAULT_PRICE_LIMIT, type=Path)
    ap.add_argument("--entry-lag", default=1, type=int)
    ap.add_argument("--shift-days", default=None, type=int, nargs="+",
                    help=f"If is None, will fill with {list(HOLD_DAYS)}")
    ap.add_argument("--n-buckets", default=N_BUCKETS, type=int,
                    help="relevance 等频分桶数（2~127，默认 32）")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help="Defaults to data/target_y_neutralized.parquet")
    args = ap.parse_args(argv)

    out = compute_returns(args.db_path, args.status, args.price_limit, args.entry_lag, args.shift_days, args.n_buckets)
    out.write_parquet(args.out, compression="zstd", compression_level=8)
    logger.info("wrote %s (%.1f MB)", args.out, args.out.stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
