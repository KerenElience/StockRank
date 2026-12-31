"""用滚动训练保存的最新窗口模型，对因子面板最后交易日做横截面打分。

模型按 ``<label>_seed<seed>`` 命名，默认取 models/ 下字典序最大的窗口；
每个 seed 先做当日 rank 分位，再等权平均，与 rolling_train 的融合口径一致。
输出 CSV 按分数降序，附带当日行情（收盘价、昨收、涨跌幅）与策略过滤所需字段：
``free_float_mv``（``stock_daily`` 的 ``close×free_float_share``，与回测
市值分位/绝对市值过滤同口径）、``amihud_log``、``turnover_free_ma20``、
``suspend``/``isST``/``isDelisting``/``is_risk`` 以及 ``delist``/``suggest stock``
（状态口径同 backtest.Market.frame）。``name`` 仅作展示，不参与风险判定。

示例::

    e:/code/venv/Scripts/python.exe scripts/model/predict_latest.py \
        --run runs/lgb_20261127_sliding_month_10_cuda_multiseed
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.model.model_adapters import MODEL_CHOICES, build_adapter  # noqa: E402
from scripts.common.panel import panel_columns, rank_pct, scan_panel  # noqa: E402
from scripts.common.paths import CLEAN_PANEL, ORIGIN_DB, STATUS_DB  # noqa: E402
from scripts.common.schema import KEY_COL  # noqa: E402
from scripts.model.train_common import (drop_columns,  # noqa: E402
                                           load_column_config)

logger = logging.getLogger(__name__)

PRICE_LIMIT = ORIGIN_DB.parent / "price_limit.parquet"
INFO_COLS = ["amihud_log", "turnover_free_ma20"]


def latest_label(models_dir: Path, suffix: str) -> str:
    """models/ 下字典序最大的窗口标签（月/季/周标签均可按字典序排序）。"""
    labels = set()
    for path in models_dir.glob(f"*_seed*{suffix}"):
        labels.add(path.name[: -len(suffix)].rsplit("_seed", 1)[0])
    if not labels:
        raise FileNotFoundError(f"{models_dir} 下没有 *{suffix} 模型")
    return sorted(labels)[-1]


def seeds_of(models_dir: Path, label: str, suffix: str) -> list[int]:
    seeds = []
    for path in models_dir.glob(f"{label}_seed*{suffix}"):
        seeds.append(int(path.name[: -len(suffix)].rsplit("_seed", 1)[1]))
    if not seeds:
        raise FileNotFoundError(f"{models_dir} 下没有 {label} 的模型")
    return sorted(seeds)


def load_date(panel: Path, date: dt.date, features: list[str],
              extra: list[str] | None = None
              ) -> tuple[pl.DataFrame, np.ndarray]:
    """取预测日横截面，返回 (键+附加列, 模型特征矩阵)。"""
    extra = [c for c in (extra or []) if c in features]
    part = panel / f"year={date.year}" / f"{date.year}.parquet"
    source = part if part.exists() else panel / "*" / "*.parquet"
    frame = (pl.scan_parquet(source, hive_partitioning=True, low_memory=True)
             .filter(pl.col("trade_date") == date)
             .select(list(dict.fromkeys(KEY_COL + extra + features)))
             .collect())
    if frame.is_empty():
        raise ValueError(f"因子面板没有 {date} 的行")
    x = frame.select(features).to_numpy().astype(np.float32)
    return frame.select(KEY_COL + extra), x


def load_prices(date: dt.date, db: Path = ORIGIN_DB) -> pl.DataFrame:
    con = duckdb.connect(str(db), read_only=True)
    try:
        frame = con.execute(
            "SELECT stock_code, name, close, prev_close, pct_chg,"
            " close * NULLIF(free_float_share, 0) AS free_float_mv "
            "FROM stock_daily WHERE date = ?", [date]).pl()
    finally:
        con.close()
    return frame


def load_status(date: dt.date, status_db: Path = STATUS_DB,
                price_limit: Path = PRICE_LIMIT) -> pl.DataFrame:
    """取当日停牌、ST、退市整理和开盘涨停状态；与回测字段口径一致。"""
    con = duckdb.connect(str(status_db), read_only=True)
    try:
        columns = {
            row[0] for row in con.execute("DESCRIBE st_daily").fetchall()
        }
        delisting_expr = (
            "isDelisting" if "isDelisting" in columns
            else "CAST(NULL AS TINYINT) AS isDelisting"
        )
        frame = con.execute(
            f"""
            SELECT stock_code, isST, {delisting_expr}, suspend
            FROM st_daily
            WHERE date = ?
            """,
            [date],
        ).pl()
    finally:
        con.close()
    con = duckdb.connect()
    try:
        limit = con.execute(
            "SELECT stock_code, open_limit_up FROM read_parquet(?) "
            "WHERE trade_date = ?", [str(price_limit), date]).pl()
    finally:
        con.close()
    return frame.join(limit, on="stock_code", how="left")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path,
                    help="滚动训练 run 目录（含 models/ 与 results.json）")
    ap.add_argument("--factor-panel", default=CLEAN_PANEL, type=Path)
    ap.add_argument("--column-config", default=Path("train_columns.json"), type=Path)
    ap.add_argument("--label", default=None,
                    help="窗口标签，默认取 models/ 下最新一个")
    ap.add_argument("--date", default=None, type=dt.date.fromisoformat,
                    help="预测日，默认因子面板最后交易日")
    ap.add_argument("--out", default=None, type=Path,
                    help="输出 CSV，默认 <run>/predictions_<date>.csv")
    args = ap.parse_args(argv)

    run = args.run
    results = json.loads((run / "results.json").read_text(encoding="utf-8"))
    model_name = results["model"]
    adapter = build_adapter(model_name, SimpleNamespace(
        max_bin=None, n_jobs=-1, seed=42, pruning_interval=10,
        cuda=False, gpu_use_dp=False))
    models_dir = run / "models"

    label = args.label or latest_label(models_dir, Path(adapter.model_file).suffix)
    seeds = seeds_of(models_dir, label, Path(adapter.model_file).suffix)
    logger.info("使用模型 %s: %d 个 seed %s", label, len(seeds), seeds)

    cfg = load_column_config(args.column_config)
    names = panel_columns(args.factor_panel)
    features = [c for c in names if c not in drop_columns(cfg, names)]

    if args.date is None:
        date = (scan_panel(args.factor_panel)
                .select(pl.max("trade_date")).collect().item())
    else:
        date = args.date

    key, x = load_date(args.factor_panel, date, features, INFO_COLS)
    logger.info("%s 横截面 %d 只股票、%d 个特征", date, key.height, x.shape[1])

    suffix = Path(adapter.model_file).suffix
    rank_cols = []
    for seed in seeds:
        model = adapter.load_model(models_dir / f"{label}_seed{seed}{suffix}")
        expected = model.feature_name() if hasattr(model, "feature_name") else None
        if expected is not None and list(expected) != features:
            raise ValueError(f"模型特征列与面板不一致（seed {seed}）")
        score = adapter.predict(model, x)
        rank_cols.append(
            rank_pct(key.select("stock_code")
                     .with_columns(pl.Series("score", score)),
                     out_col=f"rp_seed{seed}", date_col=None)
            .select("stock_code", f"rp_seed{seed}"))

    frame = rank_cols[0]
    for col in rank_cols[1:]:
        frame = frame.join(col, on="stock_code", how="left")
    frame = frame.with_columns(
        pl.mean_horizontal([c for c in frame.columns if c.startswith("rp_seed")])
          .alias("score"))

    prices = load_prices(date)
    status = load_status(date)
    out = (frame.select("stock_code", "score")
                .join(key, on="stock_code", how="left")
                .join(prices, on="stock_code", how="left")
                .join(status, on="stock_code", how="left")
                .with_columns(
                    pl.lit(label).alias("period"),
                    pl.col("isDelisting").fill_null(0)
                      .cast(pl.Int8).alias("delist"),
                    pl.col("stock_code").str.extract(r"[0-9]+", 0)
                      .alias("stock_code"),
                    (
                        (pl.col("free_float_mv").log()
                         - pl.col("free_float_mv").log().mean())
                        / pl.col("free_float_mv").log().std()
                    ).alias("free_float_mv"),
                )
                .with_columns(
                    (
                        (pl.col("isST").fill_null(0) == 1)
                        | (pl.col("delist") == 1)
                    ).cast(pl.Int8).alias("is_risk")
                )
                .with_columns(
                    (
                        pl.col("close").is_not_null()
                        & (pl.col("suspend").fill_null(0) != 1)
                        & (pl.col("is_risk").eq(0))
                        & (pl.col("close").gt(10))
                        & (pl.col("free_float_mv").gt(-0.03))
                    ).cast(pl.Int8).alias("suggest stock"),
                    pl.col("score").rank(descending=True).cast(pl.Int32).alias("rank"))
                .select("rank", "trade_date", "stock_code", "name", "close",
                        "prev_close", "pct_chg", "score", "free_float_mv",
                        "suggest stock")
                .sort("score", descending=True))

    dst = args.out or run / f"predictions_{date:%Y%m%d}.csv"
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Excel 需要 BOM 才能正确识别中文；polars 只接受 UTF-8 句柄，故手动加 BOM
    dst.write_bytes(b"\xef\xbb\xbf" + out.write_csv().encode("utf-8"))
    logger.info("已写出 %s（%d 行），缺失收盘价 %d 行", dst, out.height,
                out["close"].null_count())
    return 0


if __name__ == "__main__":
    sys.exit(main())
