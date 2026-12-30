"""训练公用对象：面板切片、预测拼装与产物写出（独立训练 / 滚动训练共用）。"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common.panel import panel_columns, scan_panel  # noqa: E402
from scripts.common.schema import KEY_COL  # noqa: E402
from scripts.common.windows import (HOLD_DAYS, TRAIN_EFF,  # noqa: E402
                                     VAL_EFF)
from scripts.portfolio.eval import evaluate  # noqa: E402

logger = logging.getLogger(__name__)
DEFAULT_TARGET_COL = "gaussian_rank10"
DEFAULT_MODEL_FILE = "model.bin"


@dataclass
class Split:
    key: pl.DataFrame
    x: np.ndarray | None
    y: np.ndarray | None = None
    feature: list[str] | None = None

    def release(self, keep_x: bool = False) -> None:
        if not keep_x:
            self.x = None
        self.y = None

    def dropna_label(self) -> "Split":
        mask = np.isfinite(self.y)
        if mask.all():
            return self
        return Split(key=self.key.filter(pl.Series(mask)),
                     x=self.x[mask] if self.x is not None else None,
                     y=self.y[mask],
                     feature=self.feature)


@dataclass
class TrainResult:
    model: Any
    train_time: float
    best_iter: int = 0
    evals_result: dict | None = None


def slice_split(split: Split, rows: slice) -> Split:
    start, stop = rows.start, rows.stop
    return Split(key=split.key.slice(start, stop - start),
                 x=None if split.x is None else split.x[start:stop],
                 y=None if split.y is None else split.y[start:stop],
                 feature=split.feature)


def trade_date_groups(trade_dates: pl.Series) -> np.ndarray:
    """按升序交易日返回每个 query（单日截面）的样本数。

    Args:
        trade_dates: 已按 trade_date 升序排列的交易日序列。

    Returns:
        长度等于交易日数的 int32 数组，元素为每日样本数；组长度之和等于序列长度。
    """
    if not trade_dates.is_sorted():
        raise ValueError("trade_dates 必须按 trade_date 升序排列")
    values = trade_dates.to_numpy()
    if values.size == 0:
        return np.zeros(0, dtype=np.int32)
    bounds = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, values.size]
    return np.diff(bounds).astype(np.int32)


def label_horizon(label_col: str) -> int | None:
    """提取标签列名末尾的期限数字（如 gaussian_rank10 -> 10）。"""
    match = re.search(r"(\d+)$", label_col)
    return int(match.group(1)) if match else None


def ensure_integer_label(split: Split) -> Split:
    """把排序模型的 relevance 标签转为非负 int32 并校验。

    Args:
        split: 已 dropna_label 的样本切片。

    Returns:
        标签转为 int32 的新 Split。
    """
    if split.y is None:
        return split
    values = np.asarray(split.y)
    if not np.all(np.isfinite(values)):
        raise ValueError("ranking 标签存在非有限值，请先 dropna_label")
    rounded = np.round(values)
    if not np.all(values == rounded):
        raise ValueError("ranking 目标需要整数 relevance 标签（请使用 relevance{d} 列）")
    if rounded.size and rounded.min() < 0:
        raise ValueError("ranking relevance 标签不能为负")
    return Split(key=split.key, x=split.x, y=rounded.astype(np.int32),
                 feature=split.feature)


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--factor-panel", default="data/factors/cleanpanel_by_year", type=Path)
    ap.add_argument("--extra-panel", default=None, type=Path)
    ap.add_argument("--target", required=True, type=Path)
    ap.add_argument("--target-col", default=None, type=str)
    ap.add_argument("--column-config", default=None, type=Path)
    ap.add_argument("--hold-days", default=10, type=int, choices=list(HOLD_DAYS))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-iterations", type=int, default=1000)
    ap.add_argument("--early-stopping-rounds", type=int, default=0,
                    help="0 disables early stopping (fixed-round training)")
    ap.add_argument("--train-start", default=None, help="ISO date")
    ap.add_argument("--train-end", default=None, help="ISO date")
    ap.add_argument("--val-start", default=None, help="ISO date")
    ap.add_argument("--val-end", default=None, help="ISO date")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--cuda", action="store_true",
                    help="使用 CUDA 训练（模型/环境需支持）")
    ap.add_argument("--gpu-use-dp", action="store_true",
                    help="LightGBM CUDA 双精度 (gpu_use_dp)")


def apply_runtime_params(args: argparse.Namespace, params: dict, *,
                         thread_key: str, cuda_params: dict | None = None,
                         drop_on_cuda: tuple[str, ...] = ()) -> dict:
    """用 CLI 的线程数与 CUDA 开关覆盖模型参数。"""
    merged = dict(params)
    merged[thread_key] = args.n_jobs
    if getattr(args, "cuda", False):
        merged.update(cuda_params or {})
        for key in drop_on_cuda:
            merged.pop(key, None)
    return merged


def load_model_params(args: argparse.Namespace, default_params: dict, *,
                      iterations_key: str | None = None,
                      early_stopping_key: str | None = None,
                      thread_key: str = "n_jobs",
                      cuda_params: dict | None = None,
                      drop_on_cuda: tuple[str, ...] = ()) -> dict:
    """读取 ``--params-json``；缺省用 ``default_params``。

    ``iterations_key`` 指定轮数键（LightGBM 轮数不在参数字典中，传 None）；
    ``early_stopping_key`` 非空时把 CLI 早停轮数写入参数。
    """
    if args.params_json is None:
        params = dict(default_params)
    else:
        params = json.loads(args.params_json.read_text(encoding="utf-8"))
    if iterations_key is not None:
        params.setdefault(iterations_key, args.num_iterations)
    if early_stopping_key is not None and args.early_stopping_rounds > 0:
        params[early_stopping_key] = args.early_stopping_rounds
    return apply_runtime_params(args, params, thread_key=thread_key,
                                cuda_params=cuda_params,
                                drop_on_cuda=drop_on_cuda)


def resolve_window(start: str | None,
                   end: str | None,
                   default: tuple[dt.date, dt.date]) -> tuple[dt.date, dt.date]:
    """解析 ISO 起止日期，缺省时回落到 default。"""
    start_date = dt.date.fromisoformat(start) if start else default[0]
    end_date = dt.date.fromisoformat(end) if end else default[1]
    return start_date, end_date


def load_column_config(path: Path | None) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path else {}


def drop_columns(cfg: dict, schema: list[str]) -> list[str]:
    excluded = [c for c in cfg.get("drop", []) if c in schema]
    for prefix in cfg.get("drop_prefix", []):
        excluded += [c for c in schema if c.startswith(prefix) and c not in excluded]
    return excluded

def load_slice(panel: Path,
               extra_panel: Path | None,
               start_time: dt.date,
               end_time: dt.date,
               label: Path | None = None,
               label_col: str | None = None,
               by: list[str] | None = None,
               cfg: dict | None = None,
               date_col: str = "trade_date",
               load_label: bool = True,
               drop_null_label: bool = False) -> Split:
    by = list(by or KEY_COL)
    cfg = cfg or {}
    lf = scan_panel(panel).filter(
        pl.col("year").is_between(start_time.year, end_time.year))

    lf = lf.filter(pl.col(date_col).is_between(start_time, end_time))

    extra_df = None
    if extra_panel is not None:
        extra_df = pl.scan_parquet(extra_panel, low_memory=True).filter(
            pl.col(date_col).is_between(start_time, end_time)
            ).collect()
        logger.info("Loaded extra factors")

    label_lf = None
    if load_label:
        label_lf = pl.scan_parquet(label).select(KEY_COL + [label_col]).filter(
            pl.col(date_col).is_between(start_time, end_time))
        if drop_null_label:
            lf = lf.join(label_lf.filter(pl.col(label_col).is_not_null()).select(by),
                         on=by, how="semi", maintain_order="left")

    names = panel_columns(panel)
    extra_cols = ([] if extra_df is None else
                  [c for c in extra_df.columns if c not in by and c != "year"])
    feature_cols = [c for c in names + extra_cols
                    if c not in drop_columns(cfg, names + extra_cols)]

    rows = dict(lf.group_by("year").len().collect().iter_rows())
    years = sorted(rows)
    x = np.empty((sum(rows[year] for year in years), len(feature_cols)), dtype=np.float32)
    keys = []
    pos = 0
    for year in years:
        part = lf.filter(pl.col("year") == year).collect()
        if extra_df is not None:
            part = part.join(extra_df.filter(pl.col(date_col).dt.year() == year),
                             on=by, how="left", maintain_order="left")
        x[pos:pos + rows[year]] = part.select(feature_cols).to_numpy()
        keys.append(part.select(by))
        pos += rows[year]
        del part
    key = pl.concat(keys)
    logger.info("已物化因子 %.2f MB至内存", x.nbytes / 1e6)

    if not load_label:
        return Split(key=key, x=x, feature=feature_cols)

    y = key.join(label_lf.collect(), on=by, how="left", maintain_order="left")
    return Split(key=key, x=x, y=y[label_col].to_numpy(), feature=feature_cols)


def load_eval_slice(args: argparse.Namespace, window: tuple[dt.date, dt.date],
                    cfg: dict | None = None) -> Split:
    cfg = load_column_config(args.column_config) if cfg is None else cfg
    return load_slice(args.factor_panel, args.extra_panel, window[0], window[1],
                      by=KEY_COL, cfg=cfg, load_label=False)


def predict_split(model: Any,
                  split: Split,
                  predict_fn: Callable[[Any, np.ndarray], np.ndarray]) -> pl.DataFrame:
    return split.key.with_columns(pl.Series("score", predict_fn(model, split.x)))


def save_artifacts(out: Path,
                   pred_df: pl.DataFrame,
                   summary: dict,
                   model: Any = None,
                   model_file: str | None = None,
                   evals_result: dict | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pred_df.write_parquet(out / "predictions.parquet", compression="zstd", compression_level=9)
    if model is not None and model_file:
        model.save_model(str(out / model_file))
    if evals_result is not None:
        (out / "evals_result.json").write_text(json.dumps(evals_result, indent=2, default=str))
    (out / "results.json").write_text(json.dumps(summary, indent=2, default=str))


def run_experiment(args: argparse.Namespace,
                   params: dict,
                   train_fn: Callable[[Split, Split], TrainResult],
                   predict_fn: Callable[[Any, np.ndarray], np.ndarray],
                   model_file: str = DEFAULT_MODEL_FILE) -> dict:
    cfg = load_column_config(args.column_config)
    start_time, end_time = resolve_window(args.train_start, args.train_end, TRAIN_EFF)
    val_start, val_end = resolve_window(args.val_start, args.val_end, VAL_EFF)
    assert val_start > end_time, (
        f"val_start ({val_start}) 必须晚于 train_end ({end_time})")
    target_col = args.target_col or DEFAULT_TARGET_COL
    eval_col = getattr(args, "eval_target_col", None) or target_col
    logger.info("training: %s", params)

    train = load_slice(args.factor_panel, args.extra_panel, start_time, end_time,
                       label=args.target, label_col=target_col, cfg=cfg,
                       drop_null_label=True)
    valid = load_slice(args.factor_panel, args.extra_panel, val_start, val_end,
                       label=args.target, label_col=target_col, cfg=cfg)

    result = train_fn(train, valid)
    logger.info("trained in %.1fs (best_iter=%d)", result.train_time, result.best_iter)

    val_pred = predict_split(result.model, valid, predict_fn)

    summary = {
        "hold_days": args.hold_days,
        "target_col": target_col,
        "eval_target_col": eval_col,
        "train_interval": [start_time, end_time],
        "valid_interval": [val_start, val_end],
        "params": params,
        "best_iteration": result.best_iter,
        "train_time_s": result.train_time,
        "VAL_EFF": evaluate(val_pred, args.target, eval_col, args.hold_days),
    }

    save_artifacts(args.out, val_pred, summary,
                   model=result.model, model_file=model_file,
                   evals_result=result.evals_result)
    logger.info("done. results: %s", args.out / "results.json")
    return summary
