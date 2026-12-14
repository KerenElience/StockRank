# -*- coding: utf-8 -*-
"""把日度 IC 汇总分成候选剔除层，供滚动训练做消融。

输入是三份产物：
  runs/factor_daily_ic_summary.csv      按因子的日度 IC / 偏相关汇总
  runs/factor_daily_ic.parquet          日度 IC 长表（用于冗余聚类）
  runs/factor_daily_partial_ic.parquet  风格调整后的日度偏相关

输出：
  runs/factor_daily_ic_candidates.csv   每个因子的 tier / 簇 / 统计
  runs/factor_exact_duplicates.csv      |r|>=0.999 的精确重复簇
  runs/factor_near_duplicates.csv       |r|>=0.95 的近重复簇

分层（优先级从上到下）：
  T0_exact_dup  |r|>=0.999 且非簇代表：同一公式的重复实现，最安全
  T1_near_dup   |r|>=0.95 且非簇代表：信号高度重复，需滚动训练验证
  T2_weak       |IC|<0.01 且 |偏相关 IC|<0.01：原始和风格调整后都没信号
  T3_style      |IC|>=0.015 且 |偏相关 IC|<0.008：原始 IC 主要来自风格
  T4_unstable   偏相关年度符号一致性<0.6 且 |偏相关 IC|>=0.005
  T5_marginal   |偏相关 IC|<0.01，但不在以上层：边际候选
  keep          其余；按 |偏相关 IC| 排序
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _partial_consistency(partial: pl.DataFrame) -> pd.DataFrame:
    y = (partial.with_columns(pl.col("trade_date").dt.year().alias("year"))
         .group_by(["factor", "year"]).agg(pl.col("p_ic").mean().alias("py")))
    return (y.with_columns(
        (pl.col("py").sign()
         == pl.col("py").mean().over("factor").sign()).alias("same"))
        .group_by("factor").agg(
            pl.col("same").mean().alias("p_year_sign_consistency"))
        .to_pandas().set_index("factor"))


def _clusters(daily: pl.DataFrame, threshold: float) -> tuple[pd.Series, dict]:
    w = (daily.filter(pl.col("target") == "y_excess_10")
         .pivot(index="trade_date", on="factor", values="value")
         .sort("trade_date").drop("trade_date"))
    cols = list(w.columns)
    corr = w.to_pandas().corr(min_periods=1500).fillna(0.0).to_numpy()
    dist = np.clip(np.abs(corr), 0.0, 1.0)
    np.fill_diagonal(dist, 1.0)
    z = linkage(squareform(1.0 - dist, checks=False), method="average")
    labels = fcluster(z, t=1.0 - threshold, criterion="distance")
    groups = pd.Series(cols).groupby(labels).apply(list).to_dict()
    return pd.Series(labels, index=cols), groups


def _representatives(groups: dict, stats: pd.DataFrame) -> dict[str, str]:
    out: dict[str, str] = {}
    for members in groups.values():
        sub = stats.loc[members]
        score = pd.DataFrame({
            "p": sub["p_ic_mean"].abs(),
            "ir": sub["p_icir"].abs(),
            "alpha": [0 if x.startswith("alpha") else 1 for x in members],
        }, index=members)
        rep = score.sort_values(["p", "ir", "alpha"],
                                ascending=[False, False, True]).index[0]
        for f in members:
            out[f] = rep
    return out


def _group_frame(groups: dict, reps: dict[str, str], name: str) -> pd.DataFrame:
    rows = []
    for cid, members in groups.items():
        if len(members) < 2:
            continue
        rows.append({"cluster": cid, "size": len(members),
                     "representative": reps[members[0]],
                     "members": ";".join(members)})
    return pd.DataFrame(rows).sort_values(
        ["size", "cluster"], ascending=[False, True])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="因子候选剔除分层")
    ap.add_argument("--summary", type=Path,
                    default=ROOT / "runs/factor_daily_ic_summary.csv")
    ap.add_argument("--daily", type=Path,
                    default=ROOT / "runs/factor_daily_ic.parquet")
    ap.add_argument("--partial", type=Path,
                    default=ROOT / "runs/factor_daily_partial_ic.parquet")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "runs/factor_daily_ic_candidates.csv")
    ap.add_argument("--exact-out", type=Path,
                    default=ROOT / "runs/factor_exact_duplicates.csv")
    ap.add_argument("--near-out", type=Path,
                    default=ROOT / "runs/factor_near_duplicates.csv")
    ap.add_argument("--exact-threshold", type=float, default=0.999)
    ap.add_argument("--near-threshold", type=float, default=0.95)
    args = ap.parse_args(argv)

    stats = pl.read_csv(args.summary).to_pandas().set_index("factor")
    partial = pl.read_parquet(args.partial)
    stats = stats.join(_partial_consistency(partial), how="left")
    daily = pl.read_parquet(args.daily)

    exact_labels, exact_groups = _clusters(daily, args.exact_threshold)
    near_labels, near_groups = _clusters(daily, args.near_threshold)
    exact_reps = _representatives(exact_groups, stats)
    near_reps = _representatives(near_groups, stats)

    stats["exact_cluster"] = exact_labels.reindex(stats.index)
    stats["exact_size"] = stats["exact_cluster"].map(
        pd.Series(exact_labels).value_counts())
    stats["near_cluster"] = near_labels.reindex(stats.index)
    stats["near_size"] = stats["near_cluster"].map(
        pd.Series(near_labels).value_counts())
    stats["exact_rep"] = stats.index.map(exact_reps)
    stats["near_rep"] = stats.index.map(near_reps)
    stats["exact_dup"] = (stats["exact_size"] > 1) & (stats.index != stats["exact_rep"])
    stats["near_dup"] = (stats["near_size"] > 1) & (stats.index != stats["near_rep"])
    stats["weak"] = ((stats["ic_mean"].abs() < 0.01)
                     & (stats["p_ic_mean"].abs() < 0.01))
    stats["style_flag"] = ((stats["ic_mean"].abs() >= 0.015)
                           & (stats["p_ic_mean"].abs() < 0.008))
    stats["unstable"] = ((stats["p_year_sign_consistency"] < 0.6)
                         & (stats["p_ic_mean"].abs() >= 0.005))
    stats["marginal"] = ((stats["p_ic_mean"].abs() < 0.01)
                         & (~stats["weak"]) & (~stats["style_flag"]))
    stats["tier"] = np.select(
        [stats["exact_dup"], stats["near_dup"], stats["weak"],
         stats["style_flag"], stats["unstable"], stats["marginal"]],
        ["T0_exact_dup", "T1_near_dup", "T2_weak",
         "T3_style", "T4_unstable", "T5_marginal"],
        default="keep")

    stats.reset_index().to_csv(args.out, index=False)
    _group_frame(exact_groups, exact_reps, "exact").to_csv(args.exact_out, index=False)
    _group_frame(near_groups, near_reps, "near").to_csv(args.near_out, index=False)
    print(stats["tier"].value_counts().to_string())
    print(f"\n写出 {args.out}\n写出 {args.exact_out}\n写出 {args.near_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
