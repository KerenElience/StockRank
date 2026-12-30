"""Bayesian hyper-parameter search for lgb / cat / xgb with expanding purged folds."""
from __future__ import annotations

import argparse
import gc
import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.model.model_adapters import (MODEL_CHOICES, ModelAdapter,  # noqa: E402
                                             build_adapter, resolve_objective)
from scripts.common.metrics import daily_rank_ic, ic_summary  # noqa: E402
from scripts.common.schema import KEY_COL  # noqa: E402
from scripts.common.windows import HOLD_DAYS  # noqa: E402
from scripts.model.train_common import (TRAIN_EFF, Split,  # noqa: E402
                                           ensure_integer_label, label_horizon,
                                           load_column_config, load_slice,
                                           run_experiment, trade_date_groups)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Fold:
    year: int
    train: slice
    valid: slice

class ExpandingFolds:
    def __init__(self, dates: pl.Series, val_years: list[int], purge_days: int):
        if not dates.is_sorted():
            raise ValueError("面板必须按 trade_date 升序排列")
        self.n_rows = dates.len()
        self.day_starts = self._day_starts(dates)
        self.years = dates.gather(self.day_starts).dt.year().to_numpy()
        self.val_years = sorted(val_years)
        self.purge_days = purge_days

    @staticmethod
    def _day_starts(dates: pl.Series) -> np.ndarray:
        values = dates.to_numpy()
        changed = np.r_[True, values[1:] != values[:-1]]
        return np.flatnonzero(changed)

    def plan(self) -> list[Fold]:
        folds = []
        for year in self.val_years:
            hit = np.flatnonzero(self.years == year)
            if hit.size == 0:
                logger.warning("%d 年在训练窗口内没有数据，跳过", year)
                continue
            first, last = int(hit[0]), int(hit[-1]) + 1
            valid_start = int(self.day_starts[first])
            valid_end = int(self.day_starts[last]) if last < self.day_starts.size else self.n_rows
            train_end = int(self.day_starts[max(0, first - self.purge_days)])
            if train_end <= 0:
                raise ValueError(f"{year} 折在 purge 后没有训练数据，请缩短 purge 或前移 val 年份")
            folds.append(Fold(year=year,
                              train=slice(0, train_end),
                              valid=slice(valid_start, valid_end)))
        if not folds:
            raise ValueError("没有任何可用折")
        return folds


@dataclass
class CVDataset:
    split: Split
    folds: list[Fold]
    eval_y: np.ndarray | None = None
    train_pools: dict[int, Any] = field(default_factory=dict)
    valid_pools: dict[int, Any] = field(default_factory=dict)

    @property
    def x(self) -> np.ndarray | None:
        return self.split.x

    @property
    def y(self) -> np.ndarray | None:
        return self.split.y

    @property
    def dates(self) -> pl.Series:
        return self.split.key["trade_date"]

    def groups_of(self, rows: slice) -> np.ndarray:
        """返回指定行切片内按交易日连续分组的 group 长度。"""
        start = rows.start or 0
        stop = self.dates.len() if rows.stop is None else rows.stop
        return trade_date_groups(self.dates.slice(start, stop - start))

    def release(self) -> None:
        self.train_pools.clear()
        self.valid_pools.clear()
        self.split.release()
        gc.collect()


class FoldTrial:
    """把每折的训练步数映射到该 trial 的全局 step 轴。"""

    def __init__(self, trial: optuna.Trial, fold_index: int, rounds: int):
        self._trial = trial
        self._offset = fold_index * rounds

    def report(self, value: float, step: int) -> None:
        self._trial.report(value, step + self._offset)

    def should_prune(self) -> bool:
        return self._trial.should_prune()

    def __getattr__(self, name: str):
        return getattr(self._trial, name)


class FoldObjective:
    def __init__(self, adapter: ModelAdapter, dataset: CVDataset,
                 rounds: int, early_stopping: int, objective=None):
        self.adapter = adapter
        self.dataset = dataset
        self.rounds = rounds
        self.early_stopping = early_stopping
        self.objective = objective

    def __call__(self, trial: optuna.Trial) -> float:
        params = self.adapter.suggest_params(trial, self.objective)
        fold_ics: list[pl.Series] = []
        best_iters: list[int] = []
        eval_y = (self.dataset.eval_y if self.dataset.eval_y is not None
                  else self.dataset.y)

        for index, fold in enumerate(self.dataset.folds):
            result = self.adapter.fit(params,
                                      self.dataset.train_pools[fold.year],
                                      self.dataset.valid_pools[fold.year],
                                      self.rounds, self.early_stopping,
                                      FoldTrial(trial, index, self.rounds))
            pred = self.adapter.predict(result.model, self.dataset.x[fold.valid])
            frame = pl.DataFrame({
                "trade_date": self.dataset.dates.slice(fold.valid.start,
                                                       fold.valid.stop - fold.valid.start),
                "score": pred,
                "target": eval_y[fold.valid],
            })
            fold_ics.append(daily_rank_ic(frame, pred_col="score",
                                          target_col="target", date_col="trade_date"))
            best_iters.append(result.best_iter)

        summary = ic_summary(pl.concat(fold_ics))
        value = summary["ICIR"]
        if not np.isfinite(value):
            value = -1.0

        trial.set_user_attr("params", params)
        trial.set_user_attr("objective",
                            self.objective.name if self.objective else None)
        trial.set_user_attr("icir", float(value))
        trial.set_user_attr("fold_ic", [float(s.mean()) for s in fold_ics])
        trial.set_user_attr("best_iteration", int(np.median(best_iters)))
        logger.info("trial %d: ICIR=%.4f fold_IC=%s best_iter=%s",
                    trial.number, value,
                    [round(float(s.mean()), 4) for s in fold_ics], best_iters)
        return float(-value)


class TrialRecorder:
    def __init__(self, out_root: Path):
        self.out_root = Path(out_root)
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.out_root / "trials.jsonl"
        self.json_path = self.out_root / "trials.json"
        self.csv_path = self.out_root / "trials.csv"
        self.best_path = self.out_root / "best_params.json"

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        self.flush(study)

    @staticmethod
    def to_record(trial: optuna.trial.FrozenTrial) -> dict:
        return {
            "number": trial.number,
            "state": trial.state.name,
            "value": trial.value,
            "objective": trial.user_attrs.get("objective"),
            "icir": trial.user_attrs.get("icir"),
            "params": trial.user_attrs.get("params"),
            "fold_ic": trial.user_attrs.get("fold_ic"),
            "best_iteration": trial.user_attrs.get("best_iteration"),
            "complete_at": str(trial.datetime_complete) if trial.datetime_complete else None,
        }

    def write(self, path: Path, text: str) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)

    def flush(self, study: optuna.Study) -> None:
        records = [self.to_record(t) for t in study.trials]
        self.write(self.jsonl_path,
                   "".join(json.dumps(r, default=str) + "\n" for r in records))
        self.write(self.json_path, json.dumps(records, indent=2, default=str))

        tmp = self.csv_path.with_name(self.csv_path.name + ".tmp")
        study.trials_dataframe().to_csv(tmp, index=False)
        tmp.replace(self.csv_path)

        complete = [r for r in records
                    if r["state"] == "COMPLETE" and r["value"] is not None and r["params"]]
        if complete:
            best = min(complete, key=lambda r: r["value"])
            self.write(self.best_path, json.dumps(best["params"], indent=2, default=str))


class BayesianOptimizer:
    def __init__(self, args: argparse.Namespace, argv: list[str]):
        self.args = args
        self.argv = argv
        self.adapter = build_adapter(args.model, args)
        self.objective = resolve_objective(
            args.model, {}, override=getattr(args, "objective", None))
        self.train_label_col = args.target_col or self.objective.train_label_col(
            args.hold_days)
        self.eval_label_col = self.objective.eval_label_col(args.hold_days)
        for col in (self.train_label_col, self.eval_label_col):
            horizon = label_horizon(col)
            if horizon is not None and horizon != args.hold_days:
                raise ValueError(
                    f"标签列 {col} 的期限 {horizon} 与 --hold-days {args.hold_days} 不一致")
        self.dataset: CVDataset | None = None
        self.out_root = args.out_root / args.model
        self.recorder = TrialRecorder(self.out_root)

    @property
    def study_name(self) -> str:
        if self.args.study_name:
            return self.args.study_name
        base = f"bayes_{self.args.model}"
        if self.objective.family == "regression":
            return base
        return f"{base}_{self.objective.name}"

    def load_eval_label(self, split: Split, start_time, end_time) -> np.ndarray:
        """读取与 split.key 对齐的连续评估标签（gaussian_rank{hold_days}）。"""
        if self.eval_label_col == self.train_label_col:
            return split.y
        target = (pl.scan_parquet(self.args.target)
                  .filter(pl.col("trade_date").is_between(start_time, end_time))
                  .select(KEY_COL + [self.eval_label_col]).collect())
        joined = split.key.join(target, on=KEY_COL, how="left",
                                maintain_order="left")
        return joined[self.eval_label_col].to_numpy()

    def prepare(self) -> None:
        schema = set(pl.scan_parquet(self.args.target).collect_schema().names())
        missing = [col for col in (self.train_label_col, self.eval_label_col)
                   if col not in schema]
        if missing:
            raise ValueError(
                f"标签文件 {self.args.target} 缺少列 {missing}；"
                f"请先重建 target_y（含 relevance{self.args.hold_days}），"
                "或检查 --target-col / --objective")
        cfg = load_column_config(self.args.column_config)
        start_time, end_time = TRAIN_EFF
        split = load_slice(self.args.factor_panel, self.args.extra_panel,
                           start_time, end_time,
                           label=self.args.target, label_col=self.train_label_col,
                           cfg=cfg, drop_null_label=True)
        if self.objective.label_dtype == "int":
            split = ensure_integer_label(split)
        eval_y = self.load_eval_label(split, start_time, end_time)
        purge_days = self.args.purge_days or self.args.hold_days + 1
        folds = ExpandingFolds(split.key["trade_date"], self.args.val_years,
                               purge_days).plan()
        logger.info("expanding folds: %s (purge %d 交易日)",
                    [(f.year, f.train.stop, f.valid.stop - f.valid.start) for f in folds],
                    purge_days)

        dataset = CVDataset(split=split, folds=folds, eval_y=eval_y)
        self.feature = split.feature
        for fold in reversed(folds):
            train_group = (dataset.groups_of(fold.train)
                           if self.objective.need_group else None)
            valid_group = (dataset.groups_of(fold.valid)
                           if self.objective.need_group else None)
            train_pool = self.adapter.build_train_pool(
                dataset.x[fold.train], dataset.y[fold.train],
                self.feature, group=train_group)
            dataset.train_pools[fold.year] = train_pool
            dataset.valid_pools[fold.year] = self.adapter.build_valid_pool(
                dataset.x[fold.valid], dataset.y[fold.valid], train_pool,
                self.feature, group=valid_group)
        self.dataset = dataset

    def build_study(self) -> optuna.Study:
        return optuna.create_study(
            study_name=self.study_name,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=self.args.seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=10),
            storage=self.args.storage,
            load_if_exists=True,
        )

    def optimize(self) -> optuna.Study:
        study = self.build_study()
        self.recorder.flush(study)
        objective = FoldObjective(self.adapter, self.dataset,
                                  self.args.search_rounds,
                                  self.args.search_early_stopping,
                                  self.objective)
        logger.info("start %s search: %d trials, storage=%s",
                    self.adapter.name, self.args.n_trials, self.args.storage)
        t0 = time.time()
        study.optimize(objective, n_trials=self.args.n_trials,
                       callbacks=[self.recorder])
        logger.info("search done in %.1f min; best ICIR=%.4f",
                    (time.time() - t0) / 60, -study.best_value)
        return study

    def complete_trials(self, study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
        trials = [t for t in study.trials
                  if t.state == optuna.trial.TrialState.COMPLETE]
        trials.sort(key=lambda t: t.value)
        return trials

    def resolve_rounds(self, top: list[optuna.trial.FrozenTrial]) -> int:
        if self.args.final_rounds > 0:
            return self.args.final_rounds
        iters = [int(t.user_attrs.get("best_iteration", 0)) for t in top]
        iters = [value for value in iters if value > 0]
        if not iters:
            return self.args.search_rounds
        return int(np.clip(np.median(iters), 100, self.args.search_rounds))

    def final_args(self, out: Path) -> argparse.Namespace:
        return argparse.Namespace(
            factor_panel=self.args.factor_panel,
            extra_panel=self.args.extra_panel,
            target=self.args.target,
            target_col=self.train_label_col,
            eval_target_col=self.eval_label_col,
            column_config=self.args.column_config,
            hold_days=self.args.hold_days,
            out=out,
            train_start=None,
            train_end=None,
            val_start=None,
            val_end=None,
            num_iterations=self.args.final_rounds,
            early_stopping_rounds=self.args.final_early_stopping,
            n_jobs=self.args.n_jobs,
            seed=self.args.seed,
        )

    def train_final(self, study: optuna.Study) -> None:
        top = self.complete_trials(study)[: self.args.top_k]
        if not top:
            logger.warning("没有完成的 trial，跳过最终训练")
            return
        rounds = self.resolve_rounds(top)
        logger.info("final runs: %d configs x %d seeds, rounds=%d",
                    len(top), len(self.args.final_seeds), rounds)

        for rank, trial in enumerate(top, start=1):
            base = trial.user_attrs.get("params")
            if base is None:
                logger.warning("trial %d 缺少 params 记录，跳过", trial.number)
                continue
            for seed in self.args.final_seeds:
                out = self.out_root / f"opt{rank}_seed{seed}"
                if (out / "results.json").exists():
                    logger.info("[skip] %s", out.name)
                    continue
                params = self.adapter.apply_runtime(
                    self.adapter.with_seed(base, seed))
                train_fn = partial(self.adapter.fit_split, params=params,
                                   rounds=rounds,
                                   early_stopping=self.args.final_early_stopping)
                logger.info("[BEGIN] %s (CV ICIR=%.4f)", out.name,
                            trial.user_attrs.get("icir", -trial.value))
                run_experiment(self.final_args(out), params, train_fn,
                               self.adapter.predict, self.adapter.model_file)

    def search_only(self) -> None:
        self.prepare()
        study = self.optimize()
        self.recorder.flush(study)
        self.dataset.release()
        self.dataset = None
        logger.info("search artifacts -> %s", self.out_root)

    def load_study(self) -> optuna.Study:
        return optuna.load_study(study_name=self.study_name, storage=self.args.storage)

    def spawn_stage(self, stage: str) -> None:
        cmd = [sys.executable, str(Path(__file__).resolve())] + self.argv + ["--stage", stage]
        logger.info("launch %s stage in a fresh process", stage)
        rc = subprocess.run(cmd, cwd=Path.cwd()).returncode
        if rc != 0:
            raise SystemExit(rc)

    def run(self) -> None:
        if self.args.stage == "search":
            self.search_only()
            return
        if self.args.stage == "final":
            self.train_final(self.load_study())
            logger.info("all done -> %s", self.out_root)
            return
        self.spawn_stage("search")
        self.train_final(self.load_study())
        logger.info("all done -> %s", self.out_root)


def ensure_storage(path: str | None) -> None:
    if path and path.startswith("sqlite:///"):
        Path(path[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODEL_CHOICES)
    ap.add_argument("--stage", default="all", choices=("all", "search", "final"))
    ap.add_argument("--factor-panel", default="data/factors/cleanpanel_by_year", type=Path)
    ap.add_argument("--extra-panel", default=None, type=Path)
    ap.add_argument("--target", required=True, type=Path)
    ap.add_argument("--target-col", default=None, type=str)
    ap.add_argument("--objective", default=None, type=str,
                    help="训练目标（缺省回归；如 lambdarank / rank:ndcg / YetiRank）")
    ap.add_argument("--column-config", default=None, type=Path)
    ap.add_argument("--hold-days", default=10, type=int, choices=list(HOLD_DAYS))
    ap.add_argument("--val-years", nargs="+", type=int, default=[2019, 2020, 2021, 2022])
    ap.add_argument("--purge-days", default=None, type=int,
                    help="验证块之前剔除的交易日数，默认 hold_days + 1")
    ap.add_argument("--n-trials", default=60, type=int)
    ap.add_argument("--search-rounds", default=500, type=int)
    ap.add_argument("--search-early-stopping", default=30, type=int)
    ap.add_argument("--pruning-interval", default=10, type=int)
    ap.add_argument("--top-k", default=5, type=int)
    ap.add_argument("--final-seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--final-rounds", default=0, type=int,
                    help="0 表示取 top-k 的 best_iteration 中位数")
    ap.add_argument("--final-early-stopping", default=0, type=int)
    ap.add_argument("--out-root", default=Path("runs/opt"), type=Path)
    ap.add_argument("--storage", default="sqlite:///runs/opt/bayes.db")
    ap.add_argument("--study-name", default=None)
    ap.add_argument("--max-bin", default=None, type=int)
    ap.add_argument("--n-jobs", default=-1, type=int)
    ap.add_argument("--cuda", action="store_true",
                    help="使用 CUDA 训练（模型/环境需支持）")
    ap.add_argument("--gpu-use-dp", action="store_true",
                    help="LightGBM CUDA 双精度 (gpu_use_dp)")
    ap.add_argument("--seed", default=42, type=int)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        force=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    raw = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw)
    ensure_storage(args.storage)
    BayesianOptimizer(args, raw).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
