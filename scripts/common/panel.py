"""分区面板的通用读取与横截面归一化。"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import polars as pl

from scripts.common.schema import KEY_COL


def panel_glob(path: str | Path) -> Path:
    """面板路径 → polars 扫描路径：目录返回 ``**/*.parquet``，文件原样返回。"""
    path = Path(path)
    return path / "**" / "*.parquet" if path.is_dir() else path


def scan_panel(panel: str | Path, *, hive_partitioning: bool = True
               ) -> pl.LazyFrame:
    """按 ``panel/*/*.parquet`` 扫描分区面板。"""
    return pl.scan_parquet(Path(panel) / "*" / "*.parquet",
                           hive_partitioning=hive_partitioning, low_memory=True)


def panel_columns(panel: str | Path,
                  exclude: Sequence[str] = tuple(KEY_COL) + ("year",)
                  ) -> list[str]:
    """读取分区面板的列顺序，默认剔除键列与分区列。"""
    excluded = set(exclude)
    return [c for c in scan_panel(panel).collect_schema().names()
            if c not in excluded]


def year_files(panel: str | Path, year: int) -> list[Path]:
    """返回 ``year=YYYY`` 分区下的 parquet 文件。"""
    return sorted((Path(panel) / f"year={year}").glob("*.parquet"))


def factor_columns(panel: str | Path, year: int,
                   prefixes: tuple[str, ...]) -> list[str]:
    """返回指定年份分区中以 ``prefixes`` 开头的因子列。"""
    files = year_files(panel, year)
    if not files:
        return []
    names = pl.scan_parquet(files).collect_schema().names()
    return sorted(c for c in names if c.startswith(prefixes))


def load_target_frame(path: str | Path, start_year: int, end_year: int,
                      columns: Sequence[str]) -> pl.DataFrame:
    """读取年份区间内的标签面板（键列 + 指定标签列）。"""
    return (pl.scan_parquet(path)
            .filter(pl.col("trade_date").dt.year().is_between(start_year, end_year))
            .select(list(KEY_COL) + list(columns)).collect())


def rank_pct(frame: pl.DataFrame, *, score_col: str = "score",
             out_col: str = "rank_pct", date_col: str | None = "trade_date"
             ) -> pl.DataFrame:
    """计算截面 rank 分位（rank / 有效样本数）；``date_col=None`` 时按整表。"""
    expr = (pl.col(score_col).rank() / pl.len()).alias(out_col)
    if date_col is not None:
        expr = expr.over(date_col)
    return frame.with_columns(expr)


def mean_rank_score(frames: list[pl.DataFrame], *,
                    by: Sequence[str] = KEY_COL,
                    score_col: str = "score") -> pl.DataFrame:
    """多个模型分数各自转 rank 分位后等权平均，返回键列 + ``score``。"""
    ranked = [rank_pct(frame, score_col=score_col) for frame in frames]
    return ranked[0].select(list(by)).with_columns(
        pl.concat_list([f["rank_pct"] for f in ranked])
        .list.mean().alias(score_col))
