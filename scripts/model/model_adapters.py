"""LightGBM / CatBoost / XGBoost 的训练适配器。"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import xgboost as xgb
from catboost import CatBoost, CatBoostRegressor, Pool
from optuna.integration import (CatBoostPruningCallback,
                                XGBoostPruningCallback)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.model.train_common import (Split, TrainResult,  # noqa: E402
                                        ensure_integer_label, trade_date_groups)

logger = logging.getLogger(__name__)

MODEL_CHOICES = ("lgb", "cat", "xgb")


class SignAwareLightGBMPruningCallback:
    """按 study 方向统一符号的 LightGBM 剪枝回调。

    当 LightGBM 指标方向（is_higher_better）与 Optuna study 方向相反时，
    上报取负后的指标值，保证剪枝判断与最小化目标值和方向一致。
    """

    def __init__(self, trial, metric: str, valid_name: str = "valid_0",
                 report_interval: int = 1):
        self.trial = trial
        self.metric = metric
        self.valid_name = valid_name
        self.report_interval = report_interval

    def find_evaluation_result(self, env):
        """从 LightGBM 回调环境中查找目标数据集与指标的评估结果。"""
        results = env.evaluation_result_list
        if results is None:
            return None
        for item in results:
            valid_name, metric_name, score, is_higher_better = item[:4]
            if valid_name != self.valid_name:
                continue
            if metric_name not in (self.metric, f"valid {self.metric}"):
                continue
            return float(score), bool(is_higher_better)
        return None

    def __call__(self, env) -> None:
        if (env.iteration + 1) % self.report_interval != 0:
            return
        found = self.find_evaluation_result(env)
        if found is None:
            raise ValueError(
                f"LightGBM 评估结果中找不到 {self.valid_name}/{self.metric}: "
                f"{env.evaluation_result_list}")
        score, is_higher_better = found
        direction = self.trial.study.direction
        higher_better = (direction == optuna.study.StudyDirection.MAXIMIZE)
        report_value = score if is_higher_better == higher_better else -score
        self.trial.report(report_value, step=env.iteration)
        if self.trial.should_prune():
            raise optuna.TrialPruned(
                f"Trial was pruned at iteration {env.iteration}.")


@dataclass(frozen=True)
class ObjectiveSpec:
    """目标函数规格：任务族、分组需求与训练/评估标签列。"""
    name: str
    family: str
    need_group: bool
    label_prefix: str
    label_dtype: str

    def train_label_col(self, hold_days: int) -> str:
        """返回训练标签列名。"""
        return f"{self.label_prefix}{hold_days}"

    def eval_label_col(self, hold_days: int) -> str:
        """返回 IC 评估使用的连续标签列名。"""
        return f"gaussian_rank{hold_days}"


def regression_specs(names: tuple[str, ...]) -> dict[str, ObjectiveSpec]:
    """构造回归目标的 ObjectiveSpec 字典。"""
    return {name.lower(): ObjectiveSpec(name, "regression", False,
                                        "gaussian_rank", "float")
            for name in names}


OBJECTIVE_SPECS: dict[str, dict[str, ObjectiveSpec]] = {
    "lgb": {
        **regression_specs((
            "regression_l2", "regression", "regression_l1", "huber", "fair",
            "poisson", "quantile", "mape", "gamma", "tweedie")),
        "lambdarank": ObjectiveSpec("lambdarank", "rank_int", True,
                                    "relevance", "int"),
        "rank_xendcg": ObjectiveSpec("rank_xendcg", "rank_int", True,
                                     "relevance", "int"),
    },
    "xgb": {
        **regression_specs((
            "reg:squarederror", "reg:linear", "reg:absoluteerror",
            "reg:pseudohubererror", "reg:quantileerror")),
        "rank:ndcg": ObjectiveSpec("rank:ndcg", "rank_int", True,
                                   "relevance", "int"),
        "rank:map": ObjectiveSpec("rank:map", "rank_int", True,
                                  "relevance", "int"),
        "rank:pairwise": ObjectiveSpec("rank:pairwise", "rank_float", True,
                                       "gaussian_rank", "float"),
    },
    "cat": {
        **regression_specs((
            "RMSE", "MAE", "MAPE", "Quantile", "Poisson", "Tweedie")),
        "yetirank": ObjectiveSpec("YetiRank", "rank_float", True,
                                  "gaussian_rank", "float"),
        "yetirankpairwise": ObjectiveSpec("YetiRankPairwise", "rank_float", True,
                                          "gaussian_rank", "float"),
        "queryrmse": ObjectiveSpec("QueryRMSE", "rank_float", True,
                                   "gaussian_rank", "float"),
        "querysoftmax": ObjectiveSpec("QuerySoftMax", "listwise", True,
                                      "relevance", "int"),
    },
}
DEFAULT_OBJECTIVES = {"lgb": "regression_l2", "xgb": "reg:squarederror", "cat": "RMSE"}


def objective_key(model_name: str) -> str:
    """返回模型参数中的目标函数键名（CatBoost 使用 loss_function）。"""
    return "loss_function" if model_name == "cat" else "objective"


def resolve_objective(model_name: str, params: dict,
                      override: str | None = None) -> ObjectiveSpec:
    """解析并校验目标函数规格。

    Args:
        model_name: 模型名（lgb / xgb / cat）。
        params: 模型参数字典。
        override: CLI 显式覆盖的目标函数名；为空时使用 params 中的值。

    Returns:
        与目标函数对应的 ObjectiveSpec。

    Raises:
        ValueError: 模型名、目标函数名未知或类型非法时抛出。
    """
    if model_name not in OBJECTIVE_SPECS:
        raise ValueError(f"未知模型 {model_name}，可选 {MODEL_CHOICES}")
    key = objective_key(model_name)
    raw = params.get(key)
    name = override if override is not None else (
        raw if raw else DEFAULT_OBJECTIVES[model_name])
    if not isinstance(name, str):
        raise ValueError(f"参数 {key} 必须是字符串，当前 {name!r}")
    spec = OBJECTIVE_SPECS[model_name].get(name.lower())
    if spec is None:
        raise ValueError(
            f"{model_name} 不支持 objective={name!r}，可选："
            f"{sorted(OBJECTIVE_SPECS[model_name])}")
    return spec


def apply_objective_override(model_name: str, params: dict,
                             override: str | None) -> dict:
    """把 --objective 覆盖写回对应模型的 objective/loss_function 参数。"""
    updated = dict(params)
    if override is None:
        return updated
    key = objective_key(model_name)
    current = updated.get(key)
    if current is not None and str(current).lower() != override.lower():
        logger.warning("--objective 覆盖 params 中的 %s: %s -> %s",
                       key, current, override)
    updated[key] = override
    return updated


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
    def suggest_params(self, trial: optuna.Trial,
                       objective: ObjectiveSpec | None = None) -> dict:
        ...

    @abstractmethod
    def build_train_pool(self, x: np.ndarray, y: np.ndarray,
                         feature: list[str] | None = None,
                         group: np.ndarray | None = None) -> Any:
        ...

    @abstractmethod
    def build_valid_pool(self, x: np.ndarray, y: np.ndarray, train_pool: Any,
                         feature: list[str] | None = None,
                         group: np.ndarray | None = None) -> Any:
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
        objective = resolve_objective(self.name, params)
        train = train.dropna_label()
        valid = valid.dropna_label()
        if objective.label_dtype == "int":
            train = ensure_integer_label(train)
            valid = ensure_integer_label(valid)
        train_group = (trade_date_groups(train.key["trade_date"])
                       if objective.need_group else None)
        valid_group = (trade_date_groups(valid.key["trade_date"])
                       if objective.need_group else None)
        train_pool = self.build_train_pool(
            train.x, train.y, train.feature, group=train_group)
        valid_pool = self.build_valid_pool(
            valid.x, valid.y, train_pool, valid.feature, group=valid_group)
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

    def suggest_params(self, trial, objective=None):
        params = {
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
        if objective is not None and objective.family != "regression":
            params["objective"] = objective.name
            params["metric"] = "ndcg"
            params["ndcg_eval_at"] = [50]
            params["lambdarank_truncation_level"] = 50
        return params

    def build_train_pool(self, x, y, feature=None, group=None):
        return lgb.Dataset(x, label=y, group=group, feature_name=feature,
                           free_raw_data=True,
                           params={"max_bin": self.max_bin,
                                   "feature_pre_filter": False})

    def build_valid_pool(self, x, y, train_pool, feature=None, group=None):
        return lgb.Dataset(x, label=y, group=group, reference=train_pool,
                           free_raw_data=True,
                           params={"max_bin": self.max_bin,
                                   "feature_pre_filter": False})

    def fit(self, params, train_pool, valid_pool, rounds, early_stopping, trial=None):
        params = self.apply_runtime(params)
        objective = str(params.get("objective", "")).lower()
        if objective in ("lambdarank", "rank_xendcg") and "label_gain" not in params:
            labels = np.asarray(train_pool.get_label(), dtype=np.float64)
            finite = labels[np.isfinite(labels)]
            max_label = int(finite.max()) if finite.size else 0
            params["label_gain"] = [float(i) for i in range(max_label + 1)]
            logger.info("ranking 目标未指定 label_gain，使用线性增益 0..%d", max_label)
        valid_sets = [valid_pool] if valid_pool is not None else []
        callbacks = []
        if early_stopping > 0 and valid_sets:
            callbacks.append(lgb.early_stopping(early_stopping, verbose=False))
        if trial is not None:
            pruning_metric = "l2"
            if objective in ("lambdarank", "rank_xendcg"):
                metric = str(params.get("metric", "")).lower()
                if metric.startswith("ndcg"):
                    levels = params.get("ndcg_eval_at") or [1]
                    pruning_metric = f"ndcg@{int(levels[0])}"
                elif metric in ("", "none"):
                    pruning_metric = "ndcg"
                else:
                    pruning_metric = metric
            callbacks.append(SignAwareLightGBMPruningCallback(
                trial, pruning_metric, valid_name="valid_0",
                report_interval=self.prune_interval))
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

    def suggest_params(self, trial, objective=None):
        params = {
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
        if objective is not None and objective.family != "regression":
            params["loss_function"] = objective.name
        return params

    def build_train_pool(self, x, y, feature=None, group=None):
        group_id = self.group_ids(group, len(x)) if group is not None else None
        pool = Pool(x, label=y, group_id=group_id, feature_names=feature)
        pool.quantize(border_count=self.max_bin)
        return pool

    def build_valid_pool(self, x, y, train_pool, feature=None, group=None):
        group_id = self.group_ids(group, len(x)) if group is not None else None
        pool = Pool(x, label=y, group_id=group_id, feature_names=feature)
        pool.quantize(border_count=self.max_bin)
        return pool

    def group_ids(self, group: np.ndarray, n_rows: int) -> np.ndarray:
        """把每日样本数展开为 CatBoost 所需的逐样本 group_id。"""
        sizes = np.asarray(group, dtype=np.int64)
        if int(sizes.sum()) != n_rows:
            raise ValueError(
                f"group 长度之和 {int(sizes.sum())} != 样本数 {n_rows}")
        return np.repeat(np.arange(sizes.size, dtype=np.int32), sizes)

    def fit(self, params, train_pool, valid_pool, rounds, early_stopping, trial=None):
        params = dict(params)
        params["iterations"] = rounds
        params = self.apply_runtime(params)
        params.pop("early_stopping_rounds", None)
        ranking_losses = ("yetirank", "yetirankpairwise", "queryrmse", "querysoftmax")
        loss = str(params.get("loss_function", "")).lower()
        pruning = None
        if trial is not None and loss not in ranking_losses:
            pruning = CatBoostPruningCallback(trial, "RMSE")
        if early_stopping > 0 and valid_pool is not None:
            params["early_stopping_rounds"] = early_stopping
            params["od_type"] = "Iter"
        t0 = time.time()
        if loss in ranking_losses:
            model = CatBoost(params)
        else:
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

    def suggest_params(self, trial, objective=None):
        params = {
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
        if objective is not None and objective.family != "regression":
            params["objective"] = objective.name
            params["eval_metric"] = "rmse"
            params["lambdarank_num_pair_per_sample"] = 8
        return params

    def build_train_pool(self, x, y, feature=None, group=None):
        if group is None:
            return xgb.QuantileDMatrix(x, label=y, max_bin=self.max_bin,
                                       nthread=self.n_jobs, feature_names=feature)
        return xgb.QuantileDMatrix(x, label=y, group=group, max_bin=self.max_bin,
                                   nthread=self.n_jobs, feature_names=feature)

    def build_valid_pool(self, x, y, train_pool, feature=None, group=None):
        if group is None:
            return xgb.QuantileDMatrix(x, label=y, max_bin=self.max_bin,
                                       ref=train_pool, nthread=self.n_jobs,
                                       feature_names=feature)
        return xgb.QuantileDMatrix(x, label=y, group=group, max_bin=self.max_bin,
                                   ref=train_pool, nthread=self.n_jobs,
                                   feature_names=feature)

    def fit(self, params, train_pool, valid_pool, rounds, early_stopping, trial=None):
        params = self.apply_runtime(params)
        if (valid_pool is not None and "eval_metric" not in params
                and str(params.get("objective", "")).lower() == "rank:pairwise"):
            params["eval_metric"] = "rmse"
            logger.warning("rank:pairwise 验证缺少 eval_metric，使用 rmse 仅作验证监控")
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
