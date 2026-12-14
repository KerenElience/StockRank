"""Path 1 — train ONE LightGBM regression config on proximity-weighted target.

Usage::

    python scripts/model/lgb_train.py \
        --factor-panel data/factors/cleanpanel_by_year \
        --target data/target_y_neutralized.parquet \
        --out runs/sl/some_run
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.model.train_common import (Split, TrainResult,  # noqa: E402
                                           add_common_args,
                                           load_model_params,
                                           run_experiment)

logger = logging.getLogger(__name__)

class ICEvaluator:
    def __init__(self, dates, ic_type="spearman", min_stocks=5, return_icir=False):
        self.dates = np.asarray(dates)
        self.ic_type = ic_type
        self.min_stocks = min_stocks
        self.return_icir = return_icir
        self.metric_name = "icir" if return_icir else (
            "ic" if ic_type == "pearson" else "rank_ic")

    def _ic_of_one_group(self, y_true, y_pred):
        if y_true.size < self.min_stocks:
            return np.nan
        if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
            return np.nan
        if self.ic_type == "pearson":
            return float(np.corrcoef(y_true, y_pred)[0, 1])
        return float(spearmanr(y_true, y_pred)[0])

    def _cross_section_ic(self, y_true, y_pred):
        ics = []
        for g in np.unique(self.dates):
            mask = self.dates == g
            ic = self._ic_of_one_group(y_true[mask], y_pred[mask])
            if not np.isnan(ic):
                ics.append(ic)
        if not ics:
            return 0.0, 0.0
        return float(np.mean(ics)), float(np.std(ics))

    def __call__(self, preds, eval_data):
        y_true = np.asarray(eval_data.get_label())
        y_pred = np.asarray(preds)
        mean_ic, std_ic = self._cross_section_ic(y_true, y_pred)
        value = mean_ic / (std_ic + 1e-8) if self.return_icir else mean_ic
        return self.metric_name, value, True


def build_params(args: argparse.Namespace) -> dict:
    return {
        "objective": args.objective,
        "metric": "None",
        "num_leaves": args.num_leaves,
        "learning_rate": args.learning_rate,
        "feature_fraction": args.feature_fraction,
        "bagging_fraction": args.bagging_fraction,
        "bagging_freq": 5,
        "min_data_in_leaf": args.min_data_in_leaf,
        "lambda_l1": args.lambda_l1,
        "lambda_l2": args.lambda_l2,
        "verbosity": -1,
        "seed": args.seed,
        "n_jobs": args.n_jobs,
    }


def train_lgb(params: dict,
              train: Split,
              valid: Split,
              num_iterations: int,
              early_stopping_rounds: int = 0) -> TrainResult:
    dtrain = lgb.Dataset(train.x, train.y, feature_name=train.feature,
                         free_raw_data=True)
    dval = lgb.Dataset(valid.x, valid.y, reference=dtrain, free_raw_data=True)
    train.release()
    valid.release(keep_x=True)

    evals_result: dict = {}
    callbacks = [lgb.log_evaluation(period=0), lgb.record_evaluation(evals_result)]
    if early_stopping_rounds > 0:
        callbacks.insert(0, lgb.early_stopping(early_stopping_rounds,
                                               first_metric_only=True,
                                               verbose=False))

    t0 = time.time()
    model = lgb.train(
        params=params,
        train_set=dtrain,
        valid_sets=[dval],
        num_boost_round=num_iterations,
        feval=ICEvaluator(valid.key["trade_date"].to_numpy()),
        callbacks=callbacks,
    )
    return TrainResult(model=model,
                       train_time=time.time() - t0,
                       best_iter=model.best_iteration,
                       evals_result=evals_result)


def predict_lgb(model: lgb.Booster, x: np.ndarray) -> np.ndarray:
    return model.predict(x, num_iteration=model.best_iteration)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--params-json", default=None, type=Path,
                    help="JSON 模型参数文件；缺省时使用 CLI 超参数")
    ap.add_argument("--objective", default="regression_l2", type=str)
    ap.add_argument("--num-leaves", type=int, default=63)
    ap.add_argument("--learning-rate", type=float, default=0.01)
    ap.add_argument("--min-data-in-leaf", type=int, default=300)
    ap.add_argument("--feature-fraction", type=float, default=0.8)
    ap.add_argument("--bagging-fraction", type=float, default=0.8)
    ap.add_argument("--lambda-l1", type=float, default=0.000)
    ap.add_argument("--lambda-l2", type=float, default=0.000)
    return ap.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        force=True)
    args = parse_args(argv)
    params = load_model_params(
        args, build_params(args), thread_key="n_jobs",
        cuda_params={"device": "cuda", "gpu_use_dp": args.gpu_use_dp})
    run_experiment(
        args, params,
        train_fn=lambda tr, va: train_lgb(params, tr, va,
                                          args.num_iterations,
                                          args.early_stopping_rounds),
        predict_fn=predict_lgb,
        model_file="lgb_model.pt",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
