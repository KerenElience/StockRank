"""Path 2 — train ONE CatBoost regression config on proximity-weighted target.

Usage::

    python scripts/model/catboost_train.py \
        --factor-panel data/factors/cleanpanel_by_year \
        --target data/target_y_neutralized.parquet \
        --out runs/sl/catboost_run
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor, Pool

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.model.train_common import (Split, TrainResult,  # noqa: E402
                                           add_common_args,
                                           load_model_params,
                                           run_experiment)

logger = logging.getLogger(__name__)


def build_params(args: argparse.Namespace) -> dict:
    params = {
        "loss_function": "RMSE",
        "iterations": args.num_iterations,
        "depth": args.depth,
        "learning_rate": args.learning_rate,
        "l2_leaf_reg": args.l2_leaf_reg,
        "random_seed": args.seed,
        "thread_count": args.n_jobs,
        "verbose": args.verbose,
        "allow_writing_files": False,
    }
    if args.early_stopping_rounds > 0:
        params["early_stopping_rounds"] = args.early_stopping_rounds
    return params


def train_catboost(params: dict, train: Split, valid: Split) -> TrainResult:
    train = train.dropna_label()
    valid = valid.dropna_label()
    x_train = np.asarray(train.x, dtype=np.float32)
    y_train = np.asarray(train.y, dtype=np.float32)
    x_val = np.asarray(valid.x, dtype=np.float32)
    y_val = np.asarray(valid.y, dtype=np.float32)
    train.release()
    valid.release(keep_x=True)

    t0 = time.time()
    model = CatBoostRegressor(**params)
    if train.feature is not None:
        names = list(train.feature)
        train_pool = Pool(data=x_train, label=y_train, feature_names=names)
        valid_pool = Pool(data=x_val, label=y_val, feature_names=names)
        del x_train, y_train, x_val, y_val
        model.fit(train_pool, eval_set=valid_pool)
        del train_pool, valid_pool
    else:
        model.fit(x_train, y_train, eval_set=(x_val, y_val))
        del x_train, y_train, x_val, y_val
    train_time = time.time() - t0
    return TrainResult(model=model, train_time=train_time,
                       best_iter=int(model.best_iteration_))


def predict_catboost(model: CatBoostRegressor, x: np.ndarray) -> np.ndarray:
    return model.predict(np.asarray(x, dtype=np.float32))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--l2-leaf-reg", type=float, default=3.0)
    ap.add_argument("--verbose", type=int, default=200)
    ap.add_argument("--params-json", default=None, type=Path,
                    help="JSON 模型参数文件；缺省时使用 CLI 超参数")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        force=True)
    args = parse_args(argv)
    params = load_model_params(
        args, build_params(args), iterations_key="iterations",
        early_stopping_key="early_stopping_rounds",
        thread_key="thread_count",
        cuda_params={"task_type": "GPU", "devices": "0"},
        drop_on_cuda=("rsm",))
    run_experiment(args, params,
                   train_fn=lambda tr, va: train_catboost(params, tr, va),
                   predict_fn=predict_catboost,
                   model_file="catboost_model.cbm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
