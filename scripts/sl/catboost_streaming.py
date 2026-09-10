"""Path 2 — train ONE CatBoost regression config on proximity-weighted target.

Mirrors path1_train.py's interface so path1_grid.py-style orchestration
works trivially. Key differences:
  - CatBoost native API (CatBoostRegressor)
  - Saves model.cbm instead of lgb_model.txt
  - Same target_y, same train/val splits, same eval pipeline (path1_eval)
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

import numpy as np
import polars as pl
from catboost import CatBoostRegressor

# Self-contained import path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval import H1, H2, evaluate
from lgb_train import FEATURE_PANEL_FNAME, TRAIN_EFF, VAL_EFF


logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="data/p3_4070", type=Path)
    ap.add_argument("--feature-panel", default=FEATURE_PANEL_FNAME)
    ap.add_argument("--drop-candidates", default=None,
                    type=Path, help="use like runs/sl_path4/feature_audit_drop_candidates.json")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--num-iterations", type=int, default=2000)
    ap.add_argument("--early-stopping-rounds", type=int, default=50)
    ap.add_argument("--l2-leaf-reg", type=float, default=3.0)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--train-start", default=None, help="ISO date; overrides TRAIN_EFF[0]")
    ap.add_argument("--train-end", default=None, help="ISO date; overrides TRAIN_EFF[1]")
    ap.add_argument("--limit-weight", type=float, default=0.2,
                    help="涨停样本的 sample_weight（默认 0.2；1.0=不降权，0=等效剔除）")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)

    # Apply optional train-window overrides for long-panel runs.
    import datetime as _dt
    train_lo, train_hi = TRAIN_EFF
    if args.train_start: train_lo = _dt.date.fromisoformat(args.train_start)
    if args.train_end:   train_hi = _dt.date.fromisoformat(args.train_end)

    # 1. Load features + target. Auto-detect pre-joined (`y` column) panel.
    t0 = time.time()
    panel_path = args.bundle / args.feature_panel
    schema = pl.read_parquet_schema(panel_path)

    df = pl.scan_parquet(panel_path)
    feature_cols = [c for c in df.collect_schema().names() if c not in ("ts_code", "trade_date", "y")]
    target_y = df.select(["trade_date", "ts_code", "y"]).collect()
    logger.info("features (pre-joined): %d rows × %d cols (%.1fs)",
                df.select(pl.len()).collect().item(), len(feature_cols), time.time() - t0)

    if args.drop_candidates is not None:
        drop_list = [d["feature"] for d in json.loads(args.drop_candidates.read_text())]
        feature_cols = [c for c in feature_cols if c not in drop_list]


    train_df = df.filter((pl.col("trade_date") >= train_lo) & (pl.col("trade_date") <= train_hi))
    val_df = df.filter((pl.col("trade_date") >= VAL_EFF[0]) & (pl.col("trade_date") <= VAL_EFF[1]))
    n_train = train_df.select(pl.len()).collect().item() if isinstance(df, pl.LazyFrame) else len(train_df)
    n_val = val_df.select(pl.len()).collect().item() if isinstance(df, pl.LazyFrame) else len(val_df)
    logger.info("TRAIN window: [%s, %s]", train_lo, train_hi)
    logger.info("splits: train=%d val=%d", n_train, n_val)

    CHUNK = 200_000
    def _build_dataset(lf, feature_cols):
        """流式分块读取 lazy frame → lgb.Dataset（内存峰值 = 单块 + bin）。"""
        X_parts, y_parts = [], []
        for chunk in lf.collect_batches(engine="streaming", chunk_size=CHUNK):
            X_parts.append(chunk.select(feature_cols).to_numpy())
            y_parts.append(chunk["y"].to_numpy())
            del chunk
        x = np.concatenate(X_parts).astype(np.float32, copy= False)
        y = np.concatenate(y_parts).astype(np.float32, copy= False)
        del X_parts, y_parts
        return x, y

    X_train, y_train = _build_dataset(train_df, feature_cols)
    X_val, y_val = _build_dataset(val_df, feature_cols)

    # 2. Train CatBoost
    params = {
        "loss_function": "RMSE",
        "iterations": args.num_iterations,
        "depth": args.depth,
        "learning_rate": args.learning_rate,
        "l2_leaf_reg": args.l2_leaf_reg,
        "random_seed": args.seed,
        "early_stopping_rounds": args.early_stopping_rounds,
        "verbose": 200,
        "thread_count": getattr(args, "n_jobs", -1),
        "allow_writing_files": False,  # don't pollute cwd with catboost_info/
    }
    logger.info("training catboost: depth=%d lr=%.3f iters=%d",
                args.depth, args.learning_rate, args.num_iterations)
    t1 = time.time()
    model = CatBoostRegressor(**params)
    model.fit(X_train, y_train, eval_set=(X_val, y_val))
    train_time = time.time() - t1
    best_iter = model.best_iteration_
    logger.info("trained in %.1fs (best_iter=%d)", train_time, best_iter)
    del X_train, y_train, X_val, y_val
    gc.collect()

    # 3. Predict on full eval frame
    score_parts = []
    for chunk in df.select(feature_cols).collect_batches(engine="streaming", chunk_size=CHUNK):
        score_parts.append(
            model.predict(chunk.to_numpy().astype(np.float32, copy=False))
        )
    score_all = np.concatenate(score_parts)
    pred_df = df.select(["trade_date", "ts_code"]).collect().with_columns(pl.Series("score", score_all))

    # 4. Save artifacts
    pred_df.write_parquet(args.out / "predictions.parquet", compression="zstd", compression_level=9)
    model.save_model(str(args.out / "catboost_model.cbm"))
    np.savez(args.out / "predictions.npz", score=score_all)

    # 5. Eval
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
        "model_class": "catboost",
        "params": params,
        "best_iteration": best_iter,
        "train_time_s": train_time,
        "n_train_rows": n_train,
        "n_val_rows": n_val,
        "VAL_EFF": val_eval,
        "H1": h1_eval,
        "H2": h2_eval,
    }
    (args.out / "results.json").write_text(json.dumps(summary, indent=2, default=str))
    logger.info("VAL primary=%.6f  H1 primary=%.6f  H2 primary=%.6f",
                val_eval["primary_mean_top50_proximity_excess"],
                h1_eval["primary_mean_top50_proximity_excess"],
                h2_eval["primary_mean_top50_proximity_excess"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
