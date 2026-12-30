"""滚动重训：过去窗口训练、预测下一个 OOS 周期，拼接完整样本外曲线。"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.model.model_adapters import (MODEL_CHOICES,  # noqa: E402
                                          apply_objective_override,
                                          build_adapter, resolve_objective)
from scripts.common.metrics import daily_rank_ic, ic_summary  # noqa: E402
from scripts.common.panel import mean_rank_score  # noqa: E402
from scripts.common.schema import KEY_COL  # noqa: E402
from scripts.common.windows import HOLD_DAYS  # noqa: E402
from scripts.portfolio.eval import evaluate  # noqa: E402
from scripts.model.train_common import (Split, ensure_integer_label,  # noqa: E402
                                           label_horizon, load_column_config,
                                           load_slice, slice_split,
                                           trade_date_groups)

logger = logging.getLogger(__name__)

PERIOD_CHOICES = ("week", "month", "quarter", "half", "year")
MODE_CHOICES = ("expanding", "sliding")


@dataclass(frozen=True)
class Window:
    label: str
    train: slice
    valid: slice | None
    test: slice
    train_days: int


class PeriodPlan:
    def __init__(self, dates: pl.Series, oos_start: dt.date, oos_end: dt.date,
                 kind: str, purge_days: int, mode: str, train_start: dt.date,
                 train_years: int, valid_days: int, min_train_days: int):
        self.values = dates.to_numpy()
        self.n_rows = self.values.size
        changed = np.r_[True, self.values[1:] != self.values[:-1]]
        self.day_starts = np.flatnonzero(changed)
        self.day_dates = self.values[self.day_starts]
        self.oos_start = np.datetime64(oos_start)
        self.oos_end = np.datetime64(oos_end)
        self.kind = kind
        self.purge_days = purge_days
        self.mode = mode
        self.train_years = train_years
        self.valid_days = valid_days
        self.min_train_days = min_train_days
        self.origin_day = int(np.searchsorted(self.day_dates, np.datetime64(train_start)))

    def period_label(self, stamp: np.datetime64) -> str:
        year = int(stamp.astype('datetime64[Y]').astype(int)) + 1970
        month = int(stamp.astype('datetime64[M]').astype(int)) % 12 + 1
        if self.kind == "week":
            iso = stamp.astype('datetime64[D]').astype(dt.date).isocalendar()
            return f"{iso.year}W{iso.week:02d}"
        if self.kind == "month":
            return f"{year}M{month:02d}"
        if self.kind == "quarter":
            return f"{year}Q{(month - 1) // 3 + 1}"
        if self.kind == "half":
            return f"{year}H{1 if month <= 6 else 2}"
        return f"{year}"

    def groups(self) -> list[tuple[str, int, int]]:
        labels = [self.period_label(stamp) for stamp in self.day_dates]
        groups = []
        first = 0
        for index in range(1, len(labels) + 1):
            if index == len(labels) or labels[index] != labels[first]:
                groups.append((labels[first], first, index - 1))
                first = index
        return groups

    def train_start_day(self, first_day: int) -> int:
        if self.mode == "expanding":
            return self.origin_day
        floor = self.day_dates[first_day] - np.timedelta64(365 * self.train_years, 'D')
        return max(self.origin_day, int(np.searchsorted(self.day_dates, floor)))

    def plan(self) -> list[Window]:
        windows = []
        for label, first_day, last_day in self.groups():
            if (self.day_dates[last_day] < self.oos_start
                    or self.day_dates[first_day] > self.oos_end):
                continue
            first_day = max(first_day, int(np.searchsorted(self.day_dates, self.oos_start)))
            last_day = min(last_day, int(np.searchsorted(self.day_dates, self.oos_end,
                                                         side="right")) - 1)
            test_start = int(self.day_starts[first_day])
            test_end = (int(self.day_starts[last_day + 1])
                        if last_day + 1 < self.day_starts.size else self.n_rows)
            train_end_day = first_day - self.purge_days
            train_begin_day = self.train_start_day(first_day)
            if train_end_day - train_begin_day < self.min_train_days:
                logger.warning("%s 训练窗口不足 %d 个交易日，跳过",
                               label, self.min_train_days)
                continue

            valid = None
            if self.valid_days > 0:
                valid_begin_day = train_end_day - self.valid_days
                if valid_begin_day - train_begin_day < self.min_train_days:
                    logger.warning("%s 扣除验证段后训练窗口不足，改为不做验证", label)
                else:
                    valid = slice(int(self.day_starts[valid_begin_day]),
                                  int(self.day_starts[train_end_day]))
                    train_end_day = valid_begin_day

            windows.append(Window(
                label=label,
                train=slice(int(self.day_starts[train_begin_day]),
                            int(self.day_starts[train_end_day])),
                valid=valid,
                test=slice(test_start, test_end),
                train_days=train_end_day - train_begin_day,
            ))
        if not windows:
            raise ValueError("没有可用的滚动窗口")
        return windows


class RollingTrainer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.adapter = build_adapter(args.model, args)
        params = json.loads(args.params_json.read_text(encoding="utf-8"))
        self.params = apply_objective_override(
            args.model, params, getattr(args, "objective", None))
        self.objective = resolve_objective(args.model, self.params)
        self.train_label_col = args.target_col or self.objective.train_label_col(
            args.hold_days)
        self.eval_label_col = self.objective.eval_label_col(args.hold_days)
        for col in (self.train_label_col, self.eval_label_col):
            horizon = label_horizon(col)
            if horizon is not None and horizon != args.hold_days:
                raise ValueError(
                    f"标签列 {col} 的期限 {horizon} 与 --hold-days {args.hold_days} 不一致")
        self.split: Split | None = None
        self.models_dir = args.out / "models"

    def load(self) -> None:
        schema = set(pl.scan_parquet(self.args.target).collect_schema().names())
        missing = [col for col in (self.train_label_col, self.eval_label_col)
                   if col not in schema]
        if missing:
            raise ValueError(
                f"标签文件 {self.args.target} 缺少列 {missing}；"
                f"请先重建 target_y（含 relevance{self.args.hold_days}），"
                "或检查 --target-col / --objective")
        cfg = load_column_config(self.args.column_config)
        self.split = load_slice(self.args.factor_panel, self.args.extra_panel,
                                self.args.train_start, self.args.oos_end,
                                label=self.args.target, label_col=self.train_label_col,
                                cfg=cfg, drop_null_label=False)
        if not self.split.key["trade_date"].is_sorted():
            raise ValueError("面板必须按 trade_date 升序排列")

    def build_plan(self) -> list[Window]:
        purge_days = self.args.purge_days or self.args.hold_days + 1
        plan = PeriodPlan(self.split.key["trade_date"], self.args.oos_start,
                          self.args.oos_end, self.args.period, purge_days,
                          self.args.mode, self.args.train_start,
                          self.args.train_years, self.args.valid_days,
                          self.args.min_train_days)
        return plan.plan()

    def score_window(self, window: Window, resume: bool = False) -> tuple[pl.DataFrame, dict]:
        test = slice_split(self.split, window.test)
        saved = self.saved_models(window) if resume else None
        if saved is not None:
            try:
                return self.replay_window(window, test, saved)
            except Exception as exc:
                logger.warning("[%s] 复用已保存模型失败，改为重新训练：%s", window.label, exc)

        train = slice_split(self.split, window.train).dropna_label()
        valid = slice_split(self.split, window.valid) if window.valid else None
        if valid is not None:
            valid = valid.dropna_label()
        if self.objective.label_dtype == "int":
            train = ensure_integer_label(train)
            if valid is not None:
                valid = ensure_integer_label(valid)
        train_group = (trade_date_groups(train.key["trade_date"])
                       if self.objective.need_group else None)
        valid_group = (trade_date_groups(valid.key["trade_date"])
                       if valid is not None and self.objective.need_group else None)

        train_pool = self.adapter.build_train_pool(
            train.x, train.y, train.feature, group=train_group)
        valid_pool = (self.adapter.build_valid_pool(
            valid.x, valid.y, train_pool, valid.feature, group=valid_group)
            if valid is not None else None)
        train_rows, valid_rows = train.x.shape[0], 0 if valid is None else valid.x.shape[0]
        train.release()
        if valid is not None:
            valid.release()

        ranks, best_iters, elapsed = [], [], 0.0
        for seed in self.args.seeds:
            params = self.adapter.with_seed(self.params, seed)
            result = self.adapter.fit(params, train_pool, valid_pool,
                                      self.args.rounds, self.args.early_stopping)
            score = self.adapter.predict(result.model, test.x)
            frame = test.key.with_columns(pl.Series("score", score))
            ranks.append(frame)
            best_iters.append(result.best_iter)
            elapsed += result.train_time
            self.save_model(result.model, window.label, seed)

        blended = mean_rank_score(ranks)
        record = {
            "label": window.label,
            "train_days": window.train_days,
            "train_rows": train_rows,
            "valid_rows": valid_rows,
            "test_rows": test.x.shape[0],
            "best_iter": best_iters,
            "train_seconds": round(elapsed, 1),
            "train_start": str(self.split.key["trade_date"][window.train.start]),
            "train_end": str(self.split.key["trade_date"][window.train.stop - 1]),
            "test_start": str(self.split.key["trade_date"][window.test.start]),
            "test_end": str(self.split.key["trade_date"][window.test.stop - 1]),
        }
        return blended, record

    def model_path(self, label: str, seed: int) -> Path:
        suffix = Path(self.adapter.model_file).suffix
        return self.models_dir / f"{label}_seed{seed}{suffix}"

    def saved_models(self, window: Window) -> list[Path] | None:
        paths = [self.model_path(window.label, seed) for seed in self.args.seeds]
        return paths if all(path.exists() for path in paths) else None

    def save_model(self, model, label: str, seed: int) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        model.save_model(str(self.model_path(label, seed)))

    def label_rows(self, rows: slice) -> int:
        y = self.split.y[rows.start:rows.stop]
        return int(np.count_nonzero(np.isfinite(y)))

    def replay_window(self, window: Window, test: Split,
                      paths: list[Path]) -> tuple[pl.DataFrame, dict]:
        """用已保存的模型复放该窗口的预测，不重新训练。"""
        ranks, best_iters = [], []
        for path in paths:
            model = self.adapter.load_model(path)
            score = self.adapter.predict(model, test.x)
            frame = test.key.with_columns(pl.Series("score", score))
            ranks.append(frame)
            best_iters.append(max(self.adapter.best_iter(model), 0))
        blended = mean_rank_score(ranks)
        record = {
            "label": window.label,
            "train_days": window.train_days,
            "train_rows": self.label_rows(window.train),
            "valid_rows": self.label_rows(window.valid) if window.valid else 0,
            "test_rows": test.x.shape[0],
            "best_iter": best_iters,
            "train_seconds": 0.0,
            "train_start": str(self.split.key["trade_date"][window.train.start]),
            "train_end": str(self.split.key["trade_date"][window.train.stop - 1]),
            "test_start": str(self.split.key["trade_date"][window.test.start]),
            "test_end": str(self.split.key["trade_date"][window.test.stop - 1]),
        }
        return blended, record

    def run(self) -> int:
        self.load()
        windows = self.build_plan()
        logger.info("滚动窗口 %d 个: %s", len(windows), [w.label for w in windows])

        frames, records = [], []
        for window in windows:
            t0 = time.time()
            frame, record = self.score_window(window, self.args.resume)
            frames.append(frame.with_columns(pl.lit(window.label).alias("period")))
            records.append(record)
            logger.info("[%s] train %d 天 / %d 行, test %d 行, best_iter=%s, %.1fs",
                        window.label, record["train_days"], record["train_rows"],
                        record["test_rows"], record["best_iter"], time.time() - t0)

        pred = pl.concat(frames)
        self.args.out.mkdir(parents=True, exist_ok=True)
        pred.write_parquet(self.args.out / "predictions.parquet",
                           compression="zstd", compression_level=5)

        target = pl.scan_parquet(self.args.target).select(
            KEY_COL + [self.eval_label_col]).collect()
        joined = pred.join(target, on=KEY_COL, how="left")

        by_period = []
        for record in records:
            subset = joined.filter(pl.col("period") == record["label"])
            summary = ic_summary(daily_rank_ic(subset, pred_col="score",
                                               target_col=self.eval_label_col,
                                               date_col="trade_date"))
            by_period.append({**record,
                              "IC mean": summary["IC mean"],
                              "ICIR": summary["ICIR"],
                              "days": summary["window days"]})

        results = {
            "model": self.args.model,
            "objective": self.objective.name,
            "objective_family": self.objective.family,
            "train_label_col": self.train_label_col,
            "eval_label_col": self.eval_label_col,
            "params": self.adapter.apply_runtime(self.params),
            "rounds": self.args.rounds,
            "early_stopping": self.args.early_stopping,
            "valid_days": self.args.valid_days,
            "seeds": self.args.seeds,
            "mode": self.args.mode,
            "train_years": self.args.train_years,
            "period": self.args.period,
            "purge_days": self.args.purge_days or self.args.hold_days + 1,
            "overall": evaluate(pred, self.args.target, self.eval_label_col,
                                self.args.hold_days),
            "by_period": by_period,
        }
        (self.args.out / "results.json").write_text(
            json.dumps(results, indent=2, default=str), encoding="utf-8")
        logger.info("OOS 汇总 IC=%.4f | 明细 %s",
                    results["overall"]["summary"]["IC mean"],
                    self.args.out / "results.json")
        return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODEL_CHOICES)
    ap.add_argument("--factor-panel", default="data/factors/cleanpanel_by_year", type=Path)
    ap.add_argument("--extra-panel", default=None, type=Path)
    ap.add_argument("--target", required=True, type=Path)
    ap.add_argument("--target-col", default=None, type=str)
    ap.add_argument("--column-config", default=None, type=Path, help="need to drop the panel columns, drop_prefix: [...], drop: [...]")
    ap.add_argument("--params-json", required=True, type=Path, help = "model params")
    ap.add_argument("--objective", default=None, type=str,
                    help="覆盖 params-json 中的 objective/loss_function")
    ap.add_argument("--hold-days", default=5, type=int, choices=list(HOLD_DAYS))
    ap.add_argument("--period", default="quarter", choices=PERIOD_CHOICES)
    ap.add_argument("--mode", default="expanding", choices=MODE_CHOICES)
    ap.add_argument("--resume", action="store_true",
                    help="模型文件已齐全的窗口直接复放预测，不重新训练")
    ap.add_argument("--oos-start", required=True, type=dt.date.fromisoformat)
    ap.add_argument("--oos-end", required=True, type=dt.date.fromisoformat)
    ap.add_argument("--train-start", default=dt.date(2016, 1, 1), type=dt.date.fromisoformat)
    ap.add_argument("--train-years", default=5, type=int,
                    help="sliding 模式下训练窗口长度")
    ap.add_argument("--min-train-days", default=500, type=int)
    ap.add_argument("--purge-days", default=None, type=int,
                    help="验证块之前剔除的交易日数，默认hold_days+1")
    ap.add_argument("--valid-days", default=0, type=int,
                    help="从训练窗口尾部切出的验证段长度（早停用），0 表示不做验证")
    ap.add_argument("--rounds", default=500, type=int)
    ap.add_argument("--early-stopping", default=0, type=int)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-bin", default=None, type=int)
    ap.add_argument("--pruning-interval", default=10, type=int)
    ap.add_argument("--n-jobs", default=12, type=int)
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
    return RollingTrainer(parse_args(argv)).run()

if __name__ == "__main__":
    sys.exit(main())
