"""Path 2 — train ONE XGBoost regression config on proximity-weighted target.

Usage::

    python scripts/sl/xgboost_train.py \
        --factor-panel data/factors/cleanpanel_by_year \
        --target data/target_y_neutralized.parquet \
        --out runs/sl/xgb_run
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_common import (Split, TrainResult, add_common_args,
                          apply_runtime_params, run_experiment)

logger = logging.getLogger(__name__)


def build_params(args: argparse.Namespace) -> dict:
    return {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "n_estimators": args.num_iterations,
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "reg_lambda": args.reg_lambda,
        "subsample": args.subsample,
        "colsample_bytree": args.colsample_bytree,
        "random_state": args.seed,
        "n_jobs": args.n_jobs,
        "verbosity": 1,
        "tree_method": "hist",
    }


def load_params(args: argparse.Namespace) -> dict:
    """读取 JSON 模型参数；缺省用 CLI 构建，轮数缺省回落到 --num-iterations。"""
    if args.params_json is None:
        params = build_params(args)
    else:
        params = json.loads(args.params_json.read_text(encoding="utf-8"))
        params.setdefault("n_estimators", args.num_iterations)
    return apply_runtime_params(
        args, params, thread_key="n_jobs",
        cuda_params={"device": "cuda", "tree_method": "hist"})


def best_iteration(model: xgb.XGBRegressor) -> int:
    try:
        return int(model.best_iteration)
    except AttributeError:
        return 0


def train_xgboost(params: dict,
                  train: Split,
                  valid: Split,
                  early_stopping_rounds: int = 0,
                  verbose: bool = True) -> TrainResult:
    train = train.dropna_label()
    valid = valid.dropna_label()
    x_train = np.asarray(train.x, dtype=np.float32)
    y_train = np.asarray(train.y, dtype=np.float32)
    x_val = np.asarray(valid.x, dtype=np.float32)
    y_val = np.asarray(valid.y, dtype=np.float32)
    train.release()
    valid.release(keep_x=True)

    t0 = time.time()
    model = xgb.XGBRegressor(**params)
    fit_kwargs = {"eval_set": [(x_val, y_val)], "verbose": verbose}
    if early_stopping_rounds > 0:
        fit_kwargs["early_stopping_rounds"] = early_stopping_rounds
    model.fit(x_train, y_train, **fit_kwargs)
    if train.feature is not None:
        model.get_booster().feature_names = list(train.feature)
    train_time = time.time() - t0
    del x_train, y_train, x_val, y_val
    return TrainResult(model=model, train_time=train_time,
                       best_iter=best_iteration(model))


def predict_xgboost(model: xgb.XGBRegressor, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    best_iter = best_iteration(model)
    if not best_iter:
        return model.predict(x)
    return model.predict(x, iteration_range=(0, best_iter + 1))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--reg-lambda", type=float, default=1.0)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--colsample-bytree", type=float, default=0.8)
    ap.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--params-json", default=None, type=Path,
                    help="JSON 模型参数文件；缺省时使用 CLI 超参数")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        force=True)
    args = parse_args(argv)
    params = load_params(args)
    json_early = params.pop("early_stopping_rounds", 0) or 0
    early_stopping = args.early_stopping_rounds or int(json_early)
    run_experiment(args, params,
                   train_fn=lambda tr, va: train_xgboost(params, tr, va,
                                                         early_stopping,
                                                         args.verbose),
                   predict_fn=predict_xgboost,
                   model_file="xgb_model.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
