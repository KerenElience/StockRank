"""
KFold training for 
"""

from typing import Iterator, Tuple
import numpy as np
import polars as pl

class PurgedKFold():
    """
    Purged K-Fold for time-series labels with overlap.

    Args:
        n_splits: number of folds.
        t1: pandas Series indexed by sample id (or row order),
            value is the label end time t1_i for each sample.
        embargo_pct: fraction of total bars used as embargo.
    """

    def __init__(self, n_splits: int = 5, date_col: str = "date", label_end_col: str = "label_end",
                 pct_embargo: float = 0.0, embargo_days: int | None = None,
                 row_idx_col: str = "row_idx"):
        self.n_splits = n_splits
        self.date_col = date_col
        self.label_end_col = label_end_col
        self.pct_embargo = pct_embargo
        self.embargo_days = embargo_days
        self.row_idx_col = row_idx_col

    def split(self, df: pl.DataFrame):
        """
        Input df must sort by `date_col`, and contain the `row_idx_col` column

        Args:
            - df: feature panel dataframe
        
        Returns:
            tuple(train_row_indices, test_row_indices) numpy ndarray
        """
        if self.row_idx_col not in df.columns:
            df = df.with_row_index(self.row_idx_col)

        if self.label_end_col not in df.columns:
            raise ValueError("Need every sample label end time `label_end_col`")

        # 1. 日期级信息：每个交易日的最大 label_end 和该日所有行号
        date_info = (
            df.group_by(self.date_col)
            .agg([
                pl.col(self.label_end_col).max().alias("label_end"),
                pl.col(self.row_idx_col).alias("row_indices")
            ])
            .sort(self.date_col)
            .with_row_index("date_idx")
        )
        n_dates = date_info.height
        # 2. 每折日期数（连续切分，不 shuffle）
        fold_sizes = [n_dates // self.n_splits] * self.n_splits
        for i in range(n_dates % self.n_splits):
            fold_sizes[i] += 1

        # 3. Embargo 交易日数量
        if self.embargo_days is not None:
            embargo_count = self.embargo_days
        else:
            embargo_count = int(np.ceil(n_dates * self.pct_embargo))

        start = 0
        for fold_size in fold_sizes:
            end = start + fold_size
            test_date_indices = list(range(start, end))
            test_dates_df = date_info.slice(start, fold_size)

            test_start_date = test_dates_df[self.date_col].min()
            test_end_date = test_dates_df["label_end"].max()

            test_row_indices = (
                test_dates_df.select(pl.col("row_indices").explode())
                .to_series()
                .to_numpy()
            )

            # 4. 标记测试、Purge、Embargo
            date_info_marked = date_info.with_columns([
                pl.col("date_idx").is_in(test_date_indices).alias("is_test"),
                (
                    (pl.col(self.date_col) <= test_end_date)
                    & (pl.col("label_end") >= test_start_date)
                ).alias("is_purged"),
            ])
            embargo_start_idx = end
            embargo_end_idx = min(end + embargo_count, n_dates)
            embargo_date_indices = list(range(embargo_start_idx, embargo_end_idx))

            date_info_marked = date_info_marked.with_columns(
                pl.col("date_idx").is_in(embargo_date_indices).alias("is_embargo")
            )

            # 5. 训练集：非测试、非 purge、非 embargo
            train_dates_df = date_info_marked.filter(
                ~pl.col("is_test") & ~pl.col("is_purged") & ~pl.col("is_embargo")
            )
            train_row_indices = (
                train_dates_df.select(pl.col("row_indices").explode())
                .to_series()
                .to_numpy()
            )

            yield train_row_indices, test_row_indices

            start = end