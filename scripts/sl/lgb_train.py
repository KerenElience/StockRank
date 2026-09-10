"""Path 1 — train ONE LightGBM regression config on proximity-weighted target.

Usage::

    python scripts/p3/path1_train.py \
        --bundle data/p3_4070 \
        --out runs/sl_path1/numleaves63_lr05_minleaf100_seed42 \
        --num-leaves 63 --learning-rate 0.05 --min-data-in-leaf 100 --seed 42
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import time
import gc
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

# Ensure scripts/ is on sys.path so `from p3.<module>` resolves when invoked
# as `python scripts/p3/path1_train.py` (without PYTHONPATH set).
sys.path.insert(0, str(Path(__file__).parent.parent))

from eval import H1, H2, evaluate


logger = logging.getLogger(__name__)


TRAIN_EFF = (dt.date(2016, 1, 1),  dt.date(2022, 12, 31))
VAL_EFF   = (dt.date(2023, 1, 1),  dt.date(2024, 12, 31))


FEATURE_PANEL_FNAME = "feature_panel_raw.parquet"

def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="data/factors", type=Path)
    ap.add_argument("--feature-panel", default=FEATURE_PANEL_FNAME,
                    help="Filename within --bundle for the feature parquet")
    ap.add_argument("--drop-candidates", default=None,
                    type=Path, help="use like runs/sl/feature_audit_drop_candidates.json")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-leaves", type=int, default=63)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--min-data-in-leaf", type=int, default=100)
    ap.add_argument("--num-iterations", type=int, default=2000)
    ap.add_argument("--early-stopping-rounds", type=int, default=50)
    # Optional regularization (used by path6 Bayesian opt)
    ap.add_argument("--feature-fraction", type=float, default=0.8)
    ap.add_argument("--bagging-fraction", type=float, default=0.8)
    ap.add_argument("--lambda-l1", type=float, default=0.0)
    ap.add_argument("--lambda-l2", type=float, default=0.0)
    ap.add_argument("--limit-weight", type = float, default=None, help="limit up sampel weight, suggest 0.5~0.8")
    ap.add_argument("--n-jobs", type=int, default=-1,
                    help="LightGBM thread count. -1 = all cores. Use 8 for long panel "
                         "to avoid Windows access violation from 36-thread allocation.")
    # Optional train-window override (used by Path D long-panel retrain).
    # Defaults preserve original 2023-2024 short-panel TRAIN_EFF.
    ap.add_argument("--train-start", default=None, help="ISO date; overrides TRAIN_EFF[0]")
    ap.add_argument("--train-end", default=None, help="ISO date; overrides TRAIN_EFF[1]")
    args = ap.parse_args(argv)

    # Apply window overrides
    train_eff_lo, train_eff_hi = TRAIN_EFF
    if args.train_start:
        train_eff_lo = dt.date.fromisoformat(args.train_start)
    if args.train_end:
        train_eff_hi = dt.date.fromisoformat(args.train_end)

    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Load features. If panel already has "y" column (pre-joined via DuckDB
    # for the long-panel pipeline — saves polars OOM on Windows), skip both
    # universe filter and target_y join.

    panel_path = args.bundle / args.feature_panel
    target_path = args.bundle / "target_y.parquet"
    df = pl.scan_parquet(panel_path)
    panel_schema = df.collect_schema()
    feature_cols = [c for c in panel_schema.names()
                    if c not in ("ts_code", "trade_date", "y", "__kdays_listed")]
    target_y = pl.read_parquet(target_path)

    # 新股 60 交易日保护（上市未满 60 个交易日不参与训练/评估）：
    # 仅在面板自带 y（rank-z 面板 feature_panel_clean.parquet）时生效——
    # X 与 y 同文件同步过滤，保持行序对齐契约；
    # raw 面板（y 从 target_y.parquet 按行序隐式对齐）无法对 y 侧同步过滤，
    # 强制过滤会破坏 X-y 对齐（历史教训），保持原行为并告警。
    has_kdays = "__kdays_listed" in panel_schema
    panel_has_y = "y" in panel_schema
    protect_new = has_kdays and panel_has_y
    if has_kdays and not panel_has_y:
        logger.warning("面板含 __kdays_listed 但不含 y：60 日新股保护要求带 y 的 "
                       "rank-z 面板（--feature-panel feature_panel_clean.parquet），"
                       "本次训练不应用该过滤")

    def _train_slice(lo: dt.date, hi: dt.date) -> tuple[pl.DataFrame, pl.DataFrame]:
        """取 [lo, hi] 训练切片，返回 (X 特征, y)。

        clean 面板（面板含 y）：X-y 同文件同条件过滤，天然对齐；
        raw 面板：y 从 target_y.parquet **显式 join**（DataFrame 左序 join 保持
        面板行序），不再依赖"两侧行集/行序恰好一致"的隐式契约——该契约在
        面板做 ST 过滤（load_panel anti-join）后已失效：实测 train X=418.9 万行
        vs y=440.5 万行、val 143.2 万 vs 150.2 万（target_y 含 ST 股行）。
        新股 60 日保护仅在 clean 面板生效（raw 模式无同步过滤手段）。
        """
        cond = pl.col("trade_date").is_between(lo, hi)
        if protect_new:
            # clean 面板：kdays + null y（最近 3 日标签未形成）同步过滤
            cond = cond & (pl.col("__kdays_listed") >= 60) & pl.col("y").is_not_null()
            d = df.filter(cond).select(feature_cols + ["y"]).collect()
            return d.select(feature_cols), d.select("y")
        d = df.filter(cond).select(feature_cols + ["ts_code", "trade_date"]).collect()
        d = d.join(
            target_y.select(["ts_code", "trade_date", "y"]),
            on=["ts_code", "trade_date"], how="left",
        ).filter(pl.col("y").is_not_null())
        return d.select(feature_cols), d.select("y")

    if args.drop_candidates is not None:
        drop_list = [d["feature"] for d in json.loads(args.drop_candidates.read_text())]
        feature_cols = [c for c in feature_cols if c not in drop_list]

    # 2. Split by trade_date (using overridable window for Path D long panel)
    logger.info("TRAIN window: [%s, %s]", train_eff_lo, train_eff_hi)
    logger.info("VALID window: [%s, %s]", VAL_EFF[0], VAL_EFF[1])

    # 2.5 流式分块构造训练/验证矩阵（控制内存峰值）
    train_lf, train_y = _train_slice(train_eff_lo, train_eff_hi)
    train_lf = train_lf.cast(pl.Float32)
    if (args.limit_weight is not None or args.limit_weight != 1.0) and "BINARY_limit_up" in feature_cols:
        train_w = train_lf.with_columns(
            pl.when(pl.col("BINARY_limit_up") == 1.0)
            .then(args.limit_weight)
            .otherwise(1.0)
            .alias("w")
        ).select("w").to_series()
    else:
        train_w = None
    # label 必须传 polars Series / numpy 1D:lightgbm 4.7 对单列 DataFrame 的 label
    # 走 Arrow C Stream 通道时被 C++ 侧当 struct 拒绝(Unsupported Arrow type: struct)
    train_ds = lgb.Dataset(train_lf, label=train_y.to_series(), weight=train_w)
    del train_lf, train_y

    val_lf, val_y = _train_slice(VAL_EFF[0], VAL_EFF[1])
    val_lf = val_lf.cast(pl.Float32)
    if (args.limit_weight is not None or args.limit_weight != 1.0) and "BINARY_limit_up" in feature_cols:
        val_w = val_lf.with_columns(
            pl.when(pl.col("BINARY_limit_up") == 1.0)
            .then(args.limit_weight)
            .otherwise(1.0)
            .alias("w")
        ).select("w").to_series()
    else:
        val_w = None
    val_ds = lgb.Dataset(val_lf, label=val_y.to_series(), weight=val_w)
    del val_lf, val_y

    n_train_rows = train_ds.data.shape[0]
    n_val_rows = val_ds.data.shape[0]
    logger.info("splits: train=%d val=%d", n_train_rows, n_val_rows)

    params = {
        "objective": "regression_l2",
        "metric": ["l2", "l1"],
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
    logger.info("training: %s", {k: v for k, v in params.items() if k != "metric"})
    t1 = time.time()
    model = lgb.train(
        params, train_ds,
        num_boost_round=args.num_iterations,
        valid_sets=[val_ds],
        valid_names=["val"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=args.early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=100),
        ],
    )
    train_time = time.time() - t1
    logger.info("trained in %.1fs (best_iter=%d)", train_time, model.best_iteration)

    # Free training-only frames before allocating the prediction-time numpy.
    # On 5M-row × 345-col panels each (X_train, X_val, train_df, val_df, train_ds, val_ds)
    # is 1-7 GB; releasing them lets workers=3 fit comfortably in 64 GB.
    del train_ds, val_ds
    gc.collect()

    # 4. Build prediction-time slice. Persist the (trade_date, ts_code) columns
    # AS NUMPY first so we can drop the polars frame before allocating X_all.

    pred_cond = pl.col("trade_date").is_between(TRAIN_EFF[0], H2[1])
    if protect_new:
        pred_cond = pred_cond & (pl.col("__kdays_listed") >= 60)
    pred_meta = df.filter(pred_cond).select(["trade_date", "ts_code"]).collect()
    score_parts = []
    for chunk in df.filter(pred_cond).select(feature_cols).cast(pl.Float32).collect_batches(
            engine="streaming", chunk_size=200_000):
        score_parts.append(
            model.predict(chunk.to_numpy(),
                          num_iteration=model.best_iteration)
        )
    score_all = np.concatenate(score_parts)

    pred_df = pred_meta.with_columns(pl.Series("score", score_all))

    # 5. Save artifacts
    pred_df.write_parquet(args.out / "predictions.parquet", compression="zstd", compression_level=9)
    model.save_model(str(args.out / "lgb_model.txt"))
    np.savez(args.out / "predictions.npz", score=score_all)

    # 6. Eval on VAL_EFF, H1, H2
    realized = pl.read_parquet(args.bundle / "realized_returns.parquet").select(
        ["trade_date", "ts_code", "pct_chg_t_plus_1"]
    )
    market = pl.read_parquet(args.bundle / "market_returns.parquet").select(
        ["trade_date", "eq_weight_pct_chg_t_plus_1"]
    )
    val_eval = evaluate(pred_df, target_y, realized, market, VAL_EFF)
    h1_eval = evaluate(pred_df, target_y, realized, market, H1)
    h2_eval = evaluate(pred_df, target_y, realized, market, H2)

    summary = {
        "params": params,
        "best_iteration": model.best_iteration,
        "train_time_s": train_time,
        "n_train_rows": n_train_rows,
        "n_val_rows": n_val_rows,
        "VAL_EFF": val_eval,
        "H1": h1_eval,
        "H2": h2_eval,
    }
    (args.out / "results.json").write_text(json.dumps(summary, indent=2, default=str))
    logger.info("VAL primary=%.6f  H1 primary=%.6f  H2 primary=%.6f",
                val_eval["primary_mean_top50_proximity_excess"],
                h1_eval["primary_mean_top50_proximity_excess"],
                h2_eval["primary_mean_top50_proximity_excess"])
    logger.info("done. results: %s", args.out / "results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
