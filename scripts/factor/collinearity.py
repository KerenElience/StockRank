import sys
import json
import argparse
import time
import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common.schema import KEY_COL  # noqa: E402
from scripts.common.windows import TRAIN_EFF  # noqa: E402


def factor_frame(panel: Path, extra_panel: Path, start_time: dt.datetime, end_time: dt.datetime,
                 cfg: dict, date_col: str = "trade_date", n_sample: int = 20_000,
                 days_per_year: int = 10) -> pl.DataFrame:
    lf = pl.scan_parquet(panel / "*" / "*.parquet",
                         hive_partitioning=True,
                         low_memory=True).filter(
                             pl.col("year").is_between(start_time.year, end_time.year)
                         ).drop("year")

    dates = lf.select(date_col).unique().sort(date_col).collect()[date_col]
    buckets = pl.DataFrame({date_col: dates}).with_columns(
        pl.col(date_col).dt.year().alias("year_bucket"))
    sample_dates = []
    for _, sub in buckets.group_by("year_bucket", maintain_order=True):
        ds = sub[date_col].sort().to_list()
        if not ds:
            continue
        step = max(1, len(ds) // days_per_year)
        sample_dates.extend(ds[::step][:days_per_year])
    if not sample_dates:
        raise ValueError("选定的日期窗口内没有数据")
    lf = lf.filter(pl.col(date_col).is_in(pl.Series(sample_dates, dtype=pl.Date)))

    if extra_panel is not None:
        extra = pl.scan_parquet(extra_panel, low_memory=True).filter(
            pl.col(date_col).is_between(start_time, end_time)
        )
        lf = lf.join(extra, on=KEY_COL, how="left", maintain_order="left")

    schema = [c for c in lf.collect_schema().names() if c not in KEY_COL]
    exclude_cols = [c for c in cfg.get("drop", []) if c in schema]
    for prefix in cfg.get("drop_prefix", []):
        exclude_cols += [c for c in schema
                         if c.startswith(prefix) and c not in exclude_cols]

    df = lf.drop(exclude_cols).collect()
    if n_sample == -1:
        return df
    if df.height > n_sample:
        per_day = max(1, n_sample // len(sample_dates))
        rng = np.random.default_rng(0)
        parts = []
        for day in df.partition_by(date_col, maintain_order=True):
            idx = rng.choice(day.height, min(per_day, day.height), replace=False)
            parts.append(day.gather(np.sort(idx).tolist()))
        df = pl.concat(parts)
    return df

def correlation_matrix(df: pl.DataFrame, method: str = "pearson", min_periods: int | None = None):
    cols = [c for c in df.columns if c not in KEY_COL]
    if min_periods is None:
        min_periods = max(50, len(df) // 10)
    return df.select(cols).to_pandas().corr(method=method,min_periods=min_periods)

def hierarch_factor(panel: Path, extra_panel: Path,
                    start_time: dt.datetime, end_time: dt.datetime,
                    cfg: dict,
                    method: str,
                    date_col: str = "trade_date",
                    n_sample: int = 20_000, threshold: float = 0.2) -> pl.DataFrame:
    df = factor_frame(panel, extra_panel, start_time, end_time, cfg, date_col, n_sample)

    C = np.abs(np.nan_to_num(correlation_matrix(df, method).to_numpy(), nan=0.0))
    np.fill_diagonal(C, 1.0)
    Z = linkage(squareform(1.0 - C, checks=False), method="average")
    label = fcluster(Z, t=threshold, criterion="distance")

    cols = [c for c in df.columns if c not in KEY_COL]
    return pl.DataFrame({"factors": cols, "label": label})

def duplicated_factor(df: pl.DataFrame):
    cluster = (
        df.group_by("label", maintain_order=True)
        .agg(pl.col("factors").slice(1))
        .select(pl.col("factors").explode())
        .drop_nulls()
        .to_series()
        .to_list()
    )
    return cluster

def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--factor-panel", default="data/factors/cleanpanel_by_year", type=Path)
    ap.add_argument("--extra-panel", default=None, type = Path)
    ap.add_argument("--date-col", default="trade_date", type=str)
    ap.add_argument("--column-config", default=None, type=Path)
    ap.add_argument("--method", default="spearman", type=str, choices=['pearson', 'kendall', 'spearman'])
    ap.add_argument("--start", default=None, help="ISO date; overrides TRAIN_EFF[0]")
    ap.add_argument("--end", default=None, help="ISO date; overrides TRAIN_EFF[1]")
    ap.add_argument("--n-sample", default=14_000, type=int, help="If value is -1, will use all data")
    ap.add_argument("--threshold", default=0.2, type=float)
    ap.add_argument("--out", default=None, type=Path, required=True)
    ap.add_argument("--family-json", default=None, type=Path,
                    help="可选：输出族配置 JSON（label -> factors），供族内合成使用")

    args = ap.parse_args(argv)
    cfg = json.loads(args.column_config.read_text(encoding="utf-8")) if args.column_config else {}
    start_time = dt.datetime.fromisoformat(args.start) if args.start is not None else TRAIN_EFF[0]
    end_time = dt.datetime.fromisoformat(args.end) if args.end is not None else TRAIN_EFF[1]
    df = hierarch_factor(args.factor_panel, args.extra_panel, 
                         start_time, end_time, 
                         cfg, args.method, args.date_col, 
                         args.n_sample, args.threshold)
    df.write_csv(args.out)
    need_drop = duplicated_factor(df)
    print(f"剔除高相关性因子个数: {len(need_drop)}, 具体如下: \n{need_drop}"
          "\n注意高相关性不代表冗余，需要数据消融验证")
    if args.family_json is not None:
        grouped = (df.group_by("label", maintain_order=True)
                   .agg(pl.col("factors"))
                   .sort("label"))
        families = {str(row["label"]): row["factors"]
                    for row in grouped.iter_rows(named=True)}
        args.family_json.parent.mkdir(parents=True, exist_ok=True)
        args.family_json.write_text(
            json.dumps(families, ensure_ascii=False, indent=1), encoding="utf-8")
        n_multi = sum(1 for fs in families.values() if len(fs) > 1)
        print(f"写出族配置 {args.family_json}: {len(families)} 个簇 "
              f"（多因子 {n_multi}，单因子 {len(families) - n_multi}）")

if __name__ == "__main__":
    sys.exit(main())
