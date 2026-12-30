# -*- coding: utf-8 -*-
"""把日度 IC 汇总分成候选剔除层，供滚动训练做消融。

输入：
  runs/factor_daily_ic_summary.csv      按因子的日度 IC / 偏相关汇总
  runs/factor_daily_ic.parquet          日度 IC 长表（用于冗余聚类）
  runs/factor_daily_partial_ic.parquet  风格调整后的日度偏相关

输出：
  runs/factor_daily_ic_candidates.csv   每个因子的 tier / 簇 / 统计
  runs/factor_exact_duplicates.csv      |r|>=0.999 的精确重复簇
  runs/factor_near_duplicates.csv       |r|>=0.90 的近重复簇

分层（优先级从上到下）：
  T0_exact_dup  |r|>=0.999 且非簇代表：同一公式的重复实现，最安全
  T1_near_dup   |r|>=0.90 且非簇代表：信号高度重复，需滚动训练验证
  T2_weak       |IC|<0.01 且 |偏相关 IC|<0.01：原始和风格调整后都没信号
  T3_style      |IC|>=0.015 且 |偏相关 IC|<0.008：原始 IC 主要来自风格
  T4_unstable   偏相关年度符号一致性<0.6 且 |偏相关 IC|>=0.005
  T5_marginal   |偏相关 IC|<0.01，但不在以上层：边际候选
  keep          其余；按 |偏相关 IC| 排序
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CandidateConfig:
    """因子候选分层配置：输入输出路径、聚类参数与各 tier 阈值。"""
    summary: Path = ROOT / "runs/factor_daily_ic_summary.csv"
    daily: Path = ROOT / "runs/factor_daily_ic.parquet"
    partial: Path = ROOT / "runs/factor_daily_partial_ic.parquet"
    out: Path = ROOT / "runs/factor_daily_ic_candidates.csv"
    exact_out: Path = ROOT / "runs/factor_exact_duplicates.csv"
    near_out: Path = ROOT / "runs/factor_near_duplicates.csv"
    corr_target: str = "y_excess_10"
    exact_threshold: float = 0.999
    near_threshold: float = 0.90
    min_periods: int = 0
    weak_ic: float = 0.01
    weak_p_ic: float = 0.01
    style_ic: float = 0.015
    style_p_ic: float = 0.008
    unstable_consistency: float = 0.6
    unstable_p_ic: float = 0.005
    marginal_p_ic: float = 0.01

    def validate(self) -> None:
        """检查阈值与配置项的合法性。"""
        if not 0 < self.near_threshold <= 1 or not 0 < self.exact_threshold <= 1:
            raise ValueError("聚类阈值必须在 (0, 1] 内")
        if self.exact_threshold < self.near_threshold:
            raise ValueError("exact_threshold 不能小于 near_threshold")
        if self.min_periods < 0:
            raise ValueError("min_periods 不能为负")
        if self.out in (self.exact_out, self.near_out) or self.exact_out == self.near_out:
            raise ValueError("输出路径不能重复")


def partial_consistency(partial: pl.DataFrame) -> pd.DataFrame:
    """按因子计算偏相关年度均值符号与跨年均值符号的一致比例。

    Args:
        partial: 含 factor / trade_date / p_ic 的偏相关长表。

    Returns:
        以 factor 为索引、含 p_year_sign_consistency 列的 DataFrame。
    """
    if partial.is_empty():
        return pd.DataFrame(columns=["p_year_sign_consistency"])
    yearly = (partial.with_columns(pl.col("trade_date").dt.year().alias("year"))
              .group_by(["factor", "year"]).agg(pl.col("p_ic").mean().alias("py")))
    out = (yearly.with_columns(
        (pl.col("py").sign()
         == pl.col("py").mean().over("factor").sign()).alias("same"))
        .group_by("factor").agg(
            pl.col("same").mean().alias("p_year_sign_consistency"))
        .to_pandas().set_index("factor"))
    return out


def load_daily_wide(path: Path, target: str) -> pd.DataFrame:
    """读取日度 IC 长表并透视为交易日 × 因子的宽表。

    Args:
        path: factor_daily_ic.parquet 路径。
        target: 用于冗余聚类的目标列名。

    Returns:
        行索引为 0..T-1、列为因子名的 pandas DataFrame。
    """
    daily = (pl.scan_parquet(path)
             .filter(pl.col("target") == target)
             .select(["trade_date", "factor", "value"])
             .collect())
    if daily.is_empty():
        raise ValueError(f"日度 IC 表 {path} 没有 target={target} 的记录")
    wide = (daily.pivot(index="trade_date", on="factor", values="value")
            .sort("trade_date").drop("trade_date"))
    return wide.to_pandas()


def correlation_matrix(wide: pd.DataFrame, min_periods: int = 0) -> np.ndarray:
    """计算因子日度 IC 的截面相关矩阵（缺失相关置 0）。

    Args:
        wide: 交易日 × 因子宽表。
        min_periods: 每对因子最少共同有效交易日；0 表示自动取
            ``min(252, max(20, T // 4))``。

    Returns:
        与 wide 列顺序一致的对称相关矩阵，缺失与越界值填充/裁剪到 [-1, 1]。
    """
    n_obs = len(wide)
    if n_obs < 2:
        raise ValueError(f"日度 IC 至少需要 2 个交易日，当前 {n_obs}")
    if min_periods <= 0:
        min_periods = min(252, max(20, n_obs // 4))
    if min_periods > n_obs:
        raise ValueError(f"min_periods={min_periods} 超过可用交易日数 {n_obs}")
    logger.info("相关性聚类：%d 因子 × %d 交易日 | min_periods=%d",
                wide.shape[1], n_obs, min_periods)
    corr = wide.corr(min_periods=min_periods).fillna(0.0).to_numpy(dtype=np.float64)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(corr, -1.0, 1.0)


def cluster_labels(corr: np.ndarray, cols: list[str],
                   threshold: float) -> tuple[pd.Series, dict[int, list[str]]]:
    """按 |corr| 距离做平均链层次聚类。

    Args:
        corr: 因子相关矩阵，列顺序与 cols 一致。
        cols: 因子名列表。
        threshold: |corr| 聚类阈值，越大簇越严格。

    Returns:
        (因子到 cluster 标签的 Series, cluster 标签到成员列表的 dict)。
    """
    if not cols:
        return pd.Series(dtype="int64"), {}
    dist = np.clip(np.abs(corr), 0.0, 1.0)
    np.fill_diagonal(dist, 1.0)
    tree = linkage(squareform(1.0 - dist, checks=False), method="average")
    labels = fcluster(tree, t=1.0 - threshold, criterion="distance")
    groups: dict[int, list[str]] = defaultdict(list)
    for factor, label in zip(cols, labels):
        groups[int(label)].append(factor)
    series = pd.Series(labels, index=cols, name="cluster")
    return series, dict(groups)


def cluster_representatives(groups: dict[int, list[str]],
                            stats: pd.DataFrame) -> dict[str, str]:
    """为每个簇选出 |偏相关 IC| 最高（并列取 |ICIR| 高、alpha 优先）的代表。

    Args:
        groups: cluster 标签到成员因子列表的映射。
        stats: 以因子为索引的统计表，需含 p_ic_mean 与 p_icir 列。

    Returns:
        因子名到代表因子名的映射（单元素簇映射到自身）。
    """
    reps: dict[str, str] = {}
    known = set(stats.index)
    for members in groups.values():
        present = [factor for factor in members if factor in known]
        if not present:
            continue
        sub = stats.loc[present]
        score = pd.DataFrame({
            "p": sub["p_ic_mean"].abs().fillna(-1.0),
            "ir": sub["p_icir"].abs().fillna(-1.0),
            "alpha": [0 if factor.startswith("alpha") else 1 for factor in present],
            "name": present,
        }, index=present)
        rep = score.sort_values(["p", "ir", "alpha", "name"],
                                ascending=[False, False, True, True]).index[0]
        for factor in present:
            reps[factor] = rep
    return reps


def write_cluster_groups(groups: dict[int, list[str]], reps: dict[str, str],
                         name: str, savepath: Path) -> None:
    """把成员数 >=2 的重复簇写成 CSV；无重复簇时写表头空表。

    Args:
        groups: cluster 标签到成员因子列表的映射。
        reps: 因子名到代表因子名的映射。
        name: 输出标签（exact / near），仅用于日志。
        savepath: 输出 CSV 路径。
    """
    rows = []
    for cid, members in groups.items():
        if len(members) < 2:
            continue
        known = [factor for factor in members if factor in reps]
        representative = reps[known[0]] if known else members[0]
        rows.append({"cluster": cid, "size": len(members),
                     "representative": representative,
                     "members": ";".join(members)})
    columns = ["cluster", "size", "representative", "members"]
    if rows:
        frame = (pd.DataFrame(rows)
                 .sort_values(["size", "cluster"], ascending=[False, True]))
    else:
        frame = pd.DataFrame(columns=columns)
    savepath.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(savepath, index=False)
    logger.info("%s 重复簇 %d 个 → %s", name, len(rows), savepath)


def classify_factors(stats: pd.DataFrame, exact_labels: pd.Series,
                     near_labels: pd.Series, exact_reps: dict[str, str],
                     near_reps: dict[str, str],
                     cfg: CandidateConfig) -> pd.DataFrame:
    """附加重复簇信息并按优先级划分 tier。

    Args:
        stats: 以因子为索引的统计表。
        exact_labels: 精确重复聚类标签。
        near_labels: 近重复聚类标签。
        exact_reps: 精确重复簇代表映射。
        near_reps: 近重复簇代表映射。
        cfg: 候选分层阈值配置。

    Returns:
        含簇信息、布尔标记与 tier 列的新 DataFrame。
    """
    result = stats.copy()
    result["exact_cluster"] = exact_labels.reindex(result.index)
    result["exact_size"] = result["exact_cluster"].map(exact_labels.value_counts())
    result["near_cluster"] = near_labels.reindex(result.index)
    result["near_size"] = result["near_cluster"].map(near_labels.value_counts())
    result["exact_rep"] = result.index.map(exact_reps)
    result["near_rep"] = result.index.map(near_reps)
    result["exact_dup"] = ((result["exact_size"] > 1)
                           & (result.index != result["exact_rep"]))
    result["near_dup"] = ((result["near_size"] > 1)
                          & (result.index != result["near_rep"]))
    result["weak"] = ((result["ic_mean"].abs() < cfg.weak_ic)
                      & (result["p_ic_mean"].abs() < cfg.weak_p_ic))
    result["style_flag"] = ((result["ic_mean"].abs() >= cfg.style_ic)
                            & (result["p_ic_mean"].abs() < cfg.style_p_ic))
    result["unstable"] = ((result["p_year_sign_consistency"] < cfg.unstable_consistency)
                          & (result["p_ic_mean"].abs() >= cfg.unstable_p_ic))
    result["marginal"] = ((result["p_ic_mean"].abs() < cfg.marginal_p_ic)
                          & (~result["weak"]) & (~result["style_flag"]))
    result["tier"] = np.select(
        [result["exact_dup"], result["near_dup"], result["weak"],
         result["style_flag"], result["unstable"], result["marginal"]],
        ["T0_exact_dup", "T1_near_dup", "T2_weak",
         "T3_style", "T4_unstable", "T5_marginal"],
        default="keep")
    return result


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """注册候选分层参数；缺省值由 CandidateConfig 提供。"""
    parser.add_argument("--summary", type=Path, default=argparse.SUPPRESS,
                        help="日度 IC 汇总 CSV（默认 runs/factor_daily_ic_summary.csv）")
    parser.add_argument("--daily", type=Path, default=argparse.SUPPRESS,
                        help="日度 IC 长表 parquet（默认 runs/factor_daily_ic.parquet）")
    parser.add_argument("--partial", type=Path, default=argparse.SUPPRESS,
                        help="偏相关长表 parquet（默认 runs/factor_daily_partial_ic.parquet）")
    parser.add_argument("--out", type=Path, default=argparse.SUPPRESS,
                        help="候选分层 CSV 输出路径")
    parser.add_argument("--exact-out", type=Path, default=argparse.SUPPRESS,
                        help="精确重复簇 CSV 输出路径")
    parser.add_argument("--near-out", type=Path, default=argparse.SUPPRESS,
                        help="近重复簇 CSV 输出路径")
    parser.add_argument("--corr-target", type=str, default=argparse.SUPPRESS,
                        help="聚类所用日度 IC 的 target 列（默认 y_excess_10）")
    parser.add_argument("--exact-threshold", type=float, default=argparse.SUPPRESS,
                        help="精确重复 |r| 阈值（默认 0.999）")
    parser.add_argument("--near-threshold", type=float, default=argparse.SUPPRESS,
                        help="近重复 |r| 阈值（默认 0.90）")
    parser.add_argument("--min-periods", type=int, default=argparse.SUPPRESS,
                        help="相关性最少共同交易日（0=自动）")
    parser.add_argument("--weak-ic", type=float, default=argparse.SUPPRESS,
                        help="T2_weak 的 |IC| 阈值（默认 0.01）")
    parser.add_argument("--weak-p-ic", type=float, default=argparse.SUPPRESS,
                        help="T2_weak 的 |偏相关 IC| 阈值（默认 0.01）")
    parser.add_argument("--style-ic", type=float, default=argparse.SUPPRESS,
                        help="T3_style 的 |IC| 下限（默认 0.015）")
    parser.add_argument("--style-p-ic", type=float, default=argparse.SUPPRESS,
                        help="T3_style 的 |偏相关 IC| 上限（默认 0.008）")
    parser.add_argument("--unstable-consistency", type=float,
                        default=argparse.SUPPRESS,
                        help="T4_unstable 的年度符号一致性上限（默认 0.6）")
    parser.add_argument("--unstable-p-ic", type=float, default=argparse.SUPPRESS,
                        help="T4_unstable 的 |偏相关 IC| 下限（默认 0.005）")
    parser.add_argument("--marginal-p-ic", type=float, default=argparse.SUPPRESS,
                        help="T5_marginal 的 |偏相关 IC| 上限（默认 0.01）")


def build_parser() -> argparse.ArgumentParser:
    """构造因子候选分层的 CLI 解析器。"""
    parser = argparse.ArgumentParser(description="因子候选剔除分层")
    add_arguments(parser)
    return parser


def build_config(args: argparse.Namespace) -> CandidateConfig:
    """从 CLI 参数构造并校验 CandidateConfig。"""
    defaults = CandidateConfig()
    values = {}
    for field in fields(defaults):
        values[field.name] = (getattr(args, field.name)
                              if hasattr(args, field.name)
                              else getattr(defaults, field.name))
    cfg = CandidateConfig(**values)
    cfg.validate()
    return cfg


def main(argv: list[str] | None = None) -> int:
    """读取汇总与日度 IC，输出候选分层表和重复簇清单。"""
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        force=True)
    cfg = build_config(build_parser().parse_args(argv))

    stats = pl.read_csv(cfg.summary).to_pandas().set_index("factor")
    stats = stats.drop(columns=["p_year_sign_consistency"], errors="ignore")
    partial = pl.read_parquet(cfg.partial)
    stats = stats.join(partial_consistency(partial), how="left")

    wide = load_daily_wide(cfg.daily, cfg.corr_target)
    unknown = [c for c in wide.columns if c not in stats.index]
    if unknown:
        logger.warning("日度 IC 中 %d 个因子不在 summary 中，已忽略: %s",
                       len(unknown), unknown[:10])
        wide = wide.drop(columns=unknown)
    missing = [f for f in stats.index if f not in wide.columns]
    if missing:
        logger.warning("summary 中 %d 个因子不在日度 IC 中: %s",
                       len(missing), missing[:10])
    if wide.shape[1] == 0:
        raise ValueError("没有可用于相关性聚类的因子")

    corr = correlation_matrix(wide, cfg.min_periods)
    cols = list(wide.columns)
    exact_labels, exact_groups = cluster_labels(corr, cols, cfg.exact_threshold)
    near_labels, near_groups = cluster_labels(corr, cols, cfg.near_threshold)
    exact_reps = cluster_representatives(exact_groups, stats)
    near_reps = cluster_representatives(near_groups, stats)

    result = classify_factors(stats, exact_labels, near_labels,
                              exact_reps, near_reps, cfg)
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    result.reset_index().to_csv(cfg.out, index=False)
    write_cluster_groups(exact_groups, exact_reps, "exact", cfg.exact_out)
    write_cluster_groups(near_groups, near_reps, "near", cfg.near_out)
    print(result["tier"].value_counts().to_string())
    return 0

if __name__ == "__main__":
    sys.exit(main())
