"""LightGBM / CatBoost / XGBoost 的训练适配器。"""
from __future__ import annotations

import argparse
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from optuna.integration import (CatBoostPruningCallback, LightGBMPruningCallback,
                                XGBoostPruningCallback)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.model.train_common import Split, TrainResult  # noqa: E402

MODEL_CHOICES = ("lgb", "cat", "xgb")


class ModelAdapter(ABC):
    name: str
    model_file: str
    seed_key: str = "seed"
    thread_key: str = "n_jobs"
    cuda_drop: tuple[str, ...] = ()
    default_max_bin: int = 255

    def __init__(self, args: argparse.Namespace):
        self.max_bin = args.max_bin or self.default_max_bin
        self.n_jobs = args.n_jobs
        self.seed = args.seed
        self.prune_interval = args.pruning_interval
        self.cuda = getattr(args, "cuda", False)
        self.gpu_use_dp = getattr(args, "gpu_use_dp", False)

    def cuda_params(self) -> dict:
        return {}

    def apply_runtime(self, params: dict) -> dict:
        """用 CLI 的线程数与 CUDA 开关覆盖本次训练参数。"""
        merged = dict(params)
        merged[self.thread_key] = self.n_jobs
        if self.cuda:
            merged.update(self.cuda_params())
            for key in self.cuda_drop:
                merged.pop(key, None)
        return merged

    @abstractmethod
    def suggest_params(self, trial: optuna.Trial) -> dict:
        ...

    @abstractmethod
    def build_train_pool(self, x: np.ndarray, y: np.ndarray,
                         feature: list[str] | None = None) -> Any:
        ...

    @abstractmethod
    def build_valid_pool(self, x: np.ndarray, y: np.ndarray, train_pool: Any,
                         feature: list[str] | None = None) -> Any:
        ...

    @abstractmethod
    def fit(self, params: dict, train_pool: Any, valid_pool: Any,
            rounds: int, early_stopping: int,
            trial: optuna.Trial | None = None) -> TrainResult:
        ...

    @abstractmethod
    def predict(self, model: Any, x: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def best_iter(self, model: Any) -> int:
        ...

    @abstractmethod
    def load_model(self, path: Path) -> Any:
        ...

    def with_seed(self, params: dict, seed: int) -> dict:
        merged = dict(params)
        merged[self.seed_key] = seed
        return merged

    def fit_split(self, train: Split, valid: Split, params: dict,
                  rounds: int, early_stopping: int) -> TrainResult:
        train = train.dropna_label()
        valid = valid.dropna_label()
        train_pool = self.build_train_pool(train.x, train.y, train.feature)
        valid_pool = self.build_valid_pool(valid.x, valid.y, train_pool, valid.feature)
        train.release()
        valid.release(keep_x=True)
        return self.fit(params, train_pool, valid_pool, rounds, early_stopping)


class LGBAdapter(ModelAdapter):
    name = "lgb"
    model_file = "lgb_model.pt"
    thread_key = "n_jobs"
    default_max_bin = 255

    def cuda_params(self):
        return {"device": "cuda", "gpu_use_dp": self.gpu_use_dp}

    def suggest_params(self, trial):
        return {
            "objective": "regression_l2",
            "metric": "l2",
            "verbosity": -1,
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 200, 5000, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.3, 0.9),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 0.9),
            "bagging_freq": 5,
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-2, 100.0, log=True),
            "max_bin": self.max_bin,
            "feature_pre_filter": False,
            "seed": self.seed,
            "n_jobs": self.n_jobs,
        }

    def build_train_pool(self, x, y, feature=None):
        return lgb.Dataset(x, label=y, feature_name=feature, free_raw_data=True,
                           params={"max_bin": self.max_bin,
                                   "feature_pre_filter": False})

    def build_valid_pool(self, x, y, train_pool, feature=None):
        return lgb.Dataset(x, label=y, reference=train_pool, free_raw_data=True,
                           params={"max_bin": self.max_bin,
                                   "feature_pre_filter": False})

    def fit(self, params, train_pool, valid_pool, rounds, early_stopping, trial=None):
        params = self.apply_runtime(params)
        valid_sets = [valid_pool] if valid_pool is not None else []
        callbacks = []
        if early_stopping > 0 and valid_sets:
            callbacks.append(lgb.early_stopping(early_stopping, verbose=False))
        if trial is not None:
            callbacks.append(LightGBMPruningCallback(
                trial, "l2", valid_name="valid_0", report_interval=self.prune_interval))
        t0 = time.time()
        model = lgb.train(params=params, train_set=train_pool,
                          num_boost_round=rounds, valid_sets=valid_sets,
                          callbacks=callbacks)
        return TrainResult(model=model, train_time=time.time() - t0,
                           best_iter=self.best_iter(model))

    def predict(self, model, x):
        return model.predict(x, num_iteration=self.best_iter(model))

    def best_iter(self, model):
        return int(model.best_iteration)

    def load_model(self, path):
        return lgb.Booster(model_file=str(path))


class CatBoostAdapter(ModelAdapter):
    name = "cat"
    model_file = "catboost_model.cbm"
    seed_key = "random_seed"
    thread_key = "thread_count"
    cuda_drop = ("rsm",)
    default_max_bin = 254

    def cuda_params(self):
        return {"task_type": "GPU", "devices": "0"}

    def suggest_params(self, trial):
        return {
            "loss_function": "RMSE",
            "grow_policy": "Depthwise",
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 1e-3, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 5.0),
            "rsm": trial.suggest_float("rsm", 0.3, 1.0),
            "border_count": self.max_bin,
            "random_seed": self.seed,
            "thread_count": self.n_jobs,
            "allow_writing_files": False,
            "verbose": False,
        }

    def build_train_pool(self, x, y, feature=None):
        pool = Pool(x, label=y, feature_names=feature)
        pool.quantize(border_count=self.max_bin)
        return pool

    def build_valid_pool(self, x, y, train_pool, feature=None):
        pool = Pool(x, label=y, feature_names=feature)
        pool.quantize(border_count=self.max_bin)
        return pool

    def fit(self, params, train_pool, valid_pool, rounds, early_stopping, trial=None):
        params = dict(params)
        params["iterations"] = rounds
        params = self.apply_runtime(params)
        params.pop("early_stopping_rounds", None)
        pruning = None
        if trial is not None:
            pruning = CatBoostPruningCallback(trial, "RMSE")
        if early_stopping > 0 and valid_pool is not None:
            params["early_stopping_rounds"] = early_stopping
            params["od_type"] = "Iter"
        t0 = time.time()
        model = CatBoostRegressor(**params)
        model.fit(train_pool, eval_set=valid_pool,
                  callbacks=[pruning] if pruning is not None else None)
        if pruning is not None:
            pruning.check_pruned()
        return TrainResult(model=model, train_time=time.time() - t0,
                           best_iter=self.best_iter(model))

    def predict(self, model, x):
        return model.predict(np.asarray(x, dtype=np.float32))

    def best_iter(self, model):
        value = model.best_iteration_
        return int(value) if value is not None else 0

    def load_model(self, path):
        model = CatBoostRegressor()
        model.load_model(str(path))
        return model


class XGBAdapter(ModelAdapter):
    name = "xgb"
    model_file = "xgb_model.json"
    thread_key = "nthread"
    default_max_bin = 256

    def cuda_params(self):
        return {"device": "cuda", "tree_method": "hist"}

    def suggest_params(self, trial):
        return {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "max_depth": trial.suggest_int("max_depth", 4, 9),
            "min_child_weight": trial.suggest_float("min_child_weight", 50.0, 2000.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 0.9),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 100.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "max_bin": self.max_bin,
            "seed": self.seed,
            "nthread": self.n_jobs,
            "verbosity": 0,
        }

    def build_train_pool(self, x, y, feature=None):
        return xgb.QuantileDMatrix(x, label=y, max_bin=self.max_bin,
                                   nthread=self.n_jobs, feature_names=feature)

    def build_valid_pool(self, x, y, train_pool, feature=None):
        return xgb.QuantileDMatrix(x, label=y, max_bin=self.max_bin,
                                   ref=train_pool, nthread=self.n_jobs,
                                   feature_names=feature)

    def fit(self, params, train_pool, valid_pool, rounds, early_stopping, trial=None):
        params = self.apply_runtime(params)
        callbacks = []
        if trial is not None:
            callbacks.append(XGBoostPruningCallback(trial, "validation-rmse"))
        evals = [(valid_pool, "validation")] if valid_pool is not None else []
        t0 = time.time()
        model = xgb.train(params, train_pool, num_boost_round=rounds,
                          evals=evals,
                          early_stopping_rounds=early_stopping or None,
                          verbose_eval=False, callbacks=callbacks)
        return TrainResult(model=model, train_time=time.time() - t0,
                           best_iter=self.best_iter(model))

    def predict(self, model, x):
        matrix = xgb.DMatrix(np.asarray(x, dtype=np.float32), nthread=self.n_jobs,
                             feature_names=getattr(model, "feature_names", None))
        best = self.best_iter(model)
        if best:
            return model.predict(matrix, iteration_range=(0, best + 1))
        return model.predict(matrix)

    def best_iter(self, model):
        try:
            return int(model.best_iteration)
        except AttributeError:
            return 0

    def load_model(self, path):
        return xgb.Booster(model_file=str(path))


def build_adapter(name: str, args: argparse.Namespace) -> ModelAdapter:
    registry = {"lgb": LGBAdapter, "cat": CatBoostAdapter, "xgb": XGBAdapter}
    return registry[name](args)
