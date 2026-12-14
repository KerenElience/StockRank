"""多模型预测融合：按日 rank 归一化后等权平均。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common.panel import rank_pct  # noqa: E402
from scripts.common.schema import KEY_COL  # noqa: E402

KEY = KEY_COL


def load_rank(path: Path) -> pl.DataFrame:
    """读取单个 run 的预测并转成当日 rank 分位。"""
    frame = pl.read_parquet(path / "predictions.parquet").select(KEY + ["score"])
    return rank_pct(frame, out_col="rp").select(KEY + ["rp"])


def blend(runs: list[Path]) -> pl.DataFrame:
    """按 (trade_date, stock_code) 内连接后对 rank 分位取等权均值。"""
    frame = load_rank(runs[0]).rename({"rp": "score"})
    for index, run in enumerate(runs[1:], start=1):
        frame = frame.join(load_rank(run).rename({"rp": f"s{index}"}),
                           on=KEY, how="inner")
        frame = frame.with_columns(
            (pl.col("score") + pl.col(f"s{index}")).alias("score")).drop(f"s{index}")
    return frame.with_columns((pl.col("score") / len(runs)).alias("score"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, type=Path,
                    help="包含 predictions.parquet 的 run 目录")
    ap.add_argument("--out", required=True, type=Path, help="输出 run 目录")
    args = ap.parse_args(argv)

    frame = blend(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(args.out / "predictions.parquet",
                        compression="zstd", compression_level=5)
    print(f"wrote {args.out / 'predictions.parquet'} ({frame.height} rows, "
          f"{len(args.runs)} models)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
