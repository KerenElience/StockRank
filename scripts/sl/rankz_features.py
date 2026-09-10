"""Path 4 — feature engineering: cross-sectional rank-z + outlier clip.

Per spec §4.2:
  1. For each (trade_date, feature column), replace raw value with
     (rank_within_in_universe / N - 0.5) * 2 ∈ [-1, +1].
     Eliminates per-day distribution shift and outlier dominance.
     The single highest-value feature engineering on Chinese alpha factors.
  2. Outlier audit + clip — built-in: rank transform IS the clip
     (any extreme value just becomes the highest rank).

Out-of-universe stocks are EXCLUDED from the rank computation but kept in
the panel with NaN feature values. The downstream training script's
universe filter drops them anyway.

NaN raw values get rank = 0.5 (median-equivalent) so downstream LightGBM's
NaN-handling treats them consistently.

内存策略（2026-08 流式化）：
  rank-z 是「每日截面内、单因子独立」的变换——每个因子列只依赖
  (trade_date, ts_code, 该列, in_universe)，无需其他因子列。
  因此改为按因子列批流式处理：
    1. 惰性 scan，每批只读「键列 + 本批因子列」（parquet 列式 IO，跳过其余列）
    2. 单批内完成 rank-z
    3. 写入 DuckDB 中转表（列 schema 固定，缺省列 NULL）
    4. 全部批完成后 COPY 导出 parquet
  峰值内存 = 单批列数 × 行数（20 列 ≈ 1 GB），远低于全量 344 列常驻。
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import logging
import sys
import time
from pathlib import Path

import polars as pl


logger = logging.getLogger(__name__)


def cross_sectional_rank_z(
    panel: pl.DataFrame,
    universe: pl.DataFrame,
    feature_cols: list[str],
    chunk_size: int = 30,
) -> pl.DataFrame:
    """Per-day rank-z transform on each feature column over in-universe stocks.

    Processes ``feature_cols`` in chunks (default 30 columns per pass) so peak
    memory stays bounded for large panels (8M+ rows × 345 features OOMs polars
    if all .with_columns() exprs evaluate at once). Output is identical
    regardless of chunk_size.

    Args
    ----
    panel : pl.DataFrame
        (trade_date, ts_code, *features). May include out-of-universe rows.
    universe : pl.DataFrame
        (trade_date, ts_code, in_universe).
    feature_cols : list[str]
        Columns to transform.
    chunk_size : int
        Number of feature columns to rank per polars pass. Smaller = less peak
        memory, slightly more wall time. 30 fits 8M rows in <8 GB.

    Returns
    -------
    pl.DataFrame
        Same schema as ``panel``, but each ``feature_cols`` column replaced
        with (rank_within_day_in_universe / N_in_universe - 0.5) * 2 ∈ [-1, 1].
        Out-of-universe rows have feature value 0.0 (neutral). NaN raw values
        also get 0.0.
    """
    df = panel.join(universe, on=["trade_date", "ts_code"], how="left")

    n_in_uni = (pl.col("in_universe") == True).cast(pl.Int64).sum().over("trade_date")  # noqa: E712
    denom = pl.when(n_in_uni > 1).then(n_in_uni - 1).otherwise(1)

    # Process in chunks to bound peak memory
    n = len(feature_cols)
    for i in range(0, n, chunk_size):
        batch = feature_cols[i : i + chunk_size]
        rank_exprs = []
        for col in batch:
            masked = pl.when(pl.col("in_universe") == True).then(pl.col(col)).otherwise(None)  # noqa: E712
            rank = masked.rank(method="ordinal").over("trade_date")
            rank_z = (rank.cast(pl.Float32) - 1.0) / denom.cast(pl.Float32) * 2.0 - 1.0
            rank_z = rank_z.fill_null(0.0).cast(pl.Float32)
            rank_exprs.append(rank_z.alias(col))
        df = df.with_columns(rank_exprs)
        logger.info("  rank-z chunk %d/%d: cols [%s..%s]", i // chunk_size + 1,
                    (n + chunk_size - 1) // chunk_size, batch[0], batch[-1])

    return df.drop("in_universe")


def cross_sectional_rank_z_streaming(
    in_path: Path,
    universe: pl.DataFrame,
    feature_cols: list[str],
    out_path: Path,
    has_y: bool = False,
    batch_cols: int = 20,
    date_from: dt.date | None = None,
) -> int:
    """流式 rank-z：逐列批 select → rank-z → 批文件 → 流式 join 合并。

    rank-z 是单因子独立的截面变换：每批只 select「键列 + 本批因子列」
    （parquet 列式 IO，跳过其余列），批内 rank-z 后写独立批文件；
    全部批完成后 polars 惰性 join（streaming）合并为最终 parquet。

    峰值内存 = 单批列数 × 行数（batch_cols=20 时 ≈ 1 GB）+ 合并期
    streaming join 的 build 侧（键列，~0.3 GB），远低于全量常驻。
    不用 DuckDB 内存中转表——内存库会把全部批次数据堆在内存（≈16 GB）。

    Args:
        in_path: 输入 parquet（惰性 scan）
        universe: (trade_date, ts_code, in_universe)
        feature_cols: 需变换的因子列（不含键列/y）
        out_path: 输出 parquet
        has_y: 输入是否含 y 列（保留原值到输出，不做 rank-z）
        batch_cols: 每批处理的因子列数
        date_from: 增量模式——只对指定日期(含)之后的行做 rank-z。
            rank-z 是每日截面独立变换，历史日期值不受影响；
            新日期行的截面排名只需"当日全市场"行参与，无需历史日期重算。
            输出只含新日期行，由调用方合并回已有面板。

    Returns:
        批次数
    """
    import shutil

    # 二值化因子跳过 rank-z（0/1 被扭成截面排名会破坏语义），保留原值
    BINARY_FACTORS = ["holiday_before", "holiday_after"]

    scan = pl.scan_parquet(in_path)
    if date_from is not None:
        scan = scan.filter(pl.col("trade_date") >= date_from)
        logger.info("增量模式: 仅处理 %s 之后的行（新日期截面）", date_from)
    key_cols = ["ts_code", "trade_date"]
    if "__kdays_listed" in scan.collect_schema():
        # 新股保护列（上市后交易日序号）随键列透传，不做 rank-z，供训练侧过滤
        key_cols.append("__kdays_listed")

    # 键列（+y）常驻内存（小：~0.3 GB），join universe 用于 rank 计算
    keys = scan.select(key_cols + (["y"] if has_y else [])).collect()
    keys_with_uni = keys.join(universe, on=["trade_date", "ts_code"], how="left")
    logger.info("键列常驻: %d 行", len(keys))

    # 临时批文件目录（合并后清理）
    tmp_dir = out_path.parent / f"_rankz_tmp_{out_path.stem}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    n = len(feature_cols)
    n_batches = (n + batch_cols - 1) // batch_cols
    batch_files = []
    t0 = time.time()
    for i in range(0, n, batch_cols):
        batch = feature_cols[i : i + batch_cols]
        # 逐列批 select（列式 IO，只读本批列）
        df = scan.select(key_cols + batch).collect()
        df = df.join(keys_with_uni.select(["trade_date", "ts_code", "in_universe"]),
                     on=["trade_date", "ts_code"], how="left")

        # rank-z（单批列，只依赖本列 + 当日截面）
        n_in_uni = (pl.col("in_universe") == True).cast(pl.Int64).sum().over("trade_date")  # noqa: E712
        denom = pl.when(n_in_uni > 1).then(n_in_uni - 1).otherwise(1)
        exprs = []
        for col in batch:
            if col in BINARY_FACTORS or col.startswith("BINARY_"):
                continue  # 二值列跳过 rank-z，保留原值
            masked = pl.when(pl.col("in_universe") == True).then(pl.col(col)).otherwise(None)  # noqa: E712
            rank = masked.rank(method="ordinal").over("trade_date")
            rank_z = (rank.cast(pl.Float32) - 1.0) / denom.cast(pl.Float32) * 2.0 - 1.0
            exprs.append(rank_z.fill_null(0.0).cast(pl.Float32).alias(col))
        df = df.with_columns(exprs).drop("in_universe")

        f = tmp_dir / f"batch_{i // batch_cols:03d}.parquet"
        df.select(key_cols + batch).write_parquet(f, compression="zstd")
        batch_files.append(f)
        del df
        gc.collect()
        logger.info("  rank-z 流式批 %d/%d: cols [%s..%s] (%.1fs)",
                    i // batch_cols + 1, n_batches, batch[0], batch[-1],
                    time.time() - t0)

    # 流式合并：以第一批为 base，链式 left join 其余批（streaming，内存可控）
    lf = pl.scan_parquet(batch_files[0])
    for f in batch_files[1:]:
        lf = lf.join(pl.scan_parquet(f), on=key_cols, how="left")
    # 补 y（保留原值，不做 rank-z）
    if has_y:
        (keys.select(key_cols + ["y"])
             .write_parquet(tmp_dir / "keys.parquet", compression="zstd"))
        lf = lf.join(pl.scan_parquet(tmp_dir / "keys.parquet"), on=key_cols, how="left")
    if out_path.exists():
        out_path.unlink()
    lf.sink_parquet(out_path, compression="zstd", compression_level=9)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    logger.info("流式 rank-z 完成: %d 批, 用时 %.1f 分钟", n_batches, (time.time() - t0) / 60)
    return n_batches


def merge_incremental(out_path: Path, new_df: pl.DataFrame, out_cols: list[str]) -> None:
    """增量写回：新行合并到已有面板（幂等，旧面板已覆盖的日期自动跳过）。

    与 data/build_feature_panel.merge_incremental 同逻辑（独立实现避免跨包依赖）：
    新行先落盘 → polars 惰性 concat + sink 全程 streaming，
    旧面板列集为准（新行缺列补 null、多余列丢弃）。
    """
    if new_df.is_empty():
        logger.info("无新日期行，面板未变更")
        return
    if not out_path.exists():
        new_df.select(out_cols).write_parquet(out_path, compression="zstd", compression_level=9)
        logger.info("旧面板不存在，直接写入 %d 行", len(new_df))
        return

    old = pl.scan_parquet(out_path)
    old_schema = old.collect_schema()
    old_cols = list(old_schema.names())
    old_max = old.select(pl.max("trade_date")).collect().item()
    new_df = new_df.filter(pl.col("trade_date") > old_max)  # 幂等：跳过已覆盖日期
    if new_df.is_empty():
        logger.info("无新日期行（旧面板已覆盖到 %s）", old_max)
        return

    # 新行按旧面板 schema 对齐（列集 + dtype 都必须一致，否则 concat 报 schema 不匹配）
    if new_df.columns != old_cols:
        missing = [c for c in old_cols if c not in new_df.columns]
        extra = [c for c in new_df.columns if c not in old_cols]
        if missing:
            # 用旧面板实际 dtype 补 null（硬编码 Float32 会与旧列 dtype 冲突，如 y=Float64）
            logger.warning("新行缺 %d 列（补 null）: %s", len(missing), missing[:5])
            new_df = new_df.with_columns(
                [pl.lit(None).cast(old_schema[c]).alias(c) for c in missing]
            )
        if extra:
            logger.warning("新行多出 %d 列（已丢弃）: %s", len(extra), extra[:5])
        new_df = new_df.select(old_cols)
    # 统一 cast 到旧面板 dtype（免疫上游 dtype 漂移，如私有因子 Float64 → Float32）
    casts = {c: t for c, t in old_schema.items()
             if c in new_df.columns and new_df[c].dtype != t}
    if casts:
        new_df = new_df.with_columns([pl.col(c).cast(t) for c, t in casts.items()])

    tmp_new = out_path.with_name(out_path.stem + "_inc.parquet")
    tmp_out = out_path.with_name(out_path.stem + "_merge_tmp.parquet")
    new_df.write_parquet(tmp_new, compression="zstd")
    try:
        merged = pl.concat([old.select(old_cols), pl.scan_parquet(tmp_new)])
        merged.sink_parquet(tmp_out, compression="zstd", compression_level=9)
        tmp_out.replace(out_path)
    finally:
        for _p in (tmp_new, tmp_out):
            try:
                _p.unlink(missing_ok=True)
            except PermissionError:
                logger.warning("临时文件 %s 删除失败（被占用），残留无害：下次运行会覆盖", _p)
    logger.info("增量合并完成: 新增 %d 行，面板更新到 %s", len(new_df), old_max)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="data/p3_4070_long", type=Path)
    ap.add_argument("--feature-panel-in", default="feature_panel_raw.parquet")
    ap.add_argument("--feature-panel-out", default="feature_panel_clean.parquet")
    ap.add_argument("--batch-cols", type=int, default=20,
                    help="每批处理的因子列数（内存控制，默认 20）")
    ap.add_argument("--date-from", default=None,
                    help="增量模式：只对指定日期(含)之后的行做 rank-z（新日期截面），"
                         "并合并写回已有面板（幂等，旧面板已覆盖日期跳过）")
    ap.add_argument("--incremental", action="store_true",
                    help="增量模式（自动探测起点=旧面板最后日期）")
    args = ap.parse_args(argv)

    in_path = args.bundle / args.feature_panel_in
    out_path = args.bundle / args.feature_panel_out

    # 增量判定 + 自动起点 = 旧面板最后日期（旧面板不存在 → 回退全量）
    incremental = args.incremental or args.date_from is not None
    if incremental and args.date_from is None:
        if out_path.exists():
            old_max = pl.scan_parquet(out_path).select(pl.max("trade_date")).collect().item()
            args.date_from = old_max.isoformat()
            logger.info("--date-from 未指定，自动取旧面板最后日期 %s", args.date_from)
        else:
            logger.warning("旧面板不存在，无法增量，按全量执行")
            incremental = False
    date_from = dt.date.fromisoformat(args.date_from) if incremental else None

    t0 = time.time()
    schema = pl.scan_parquet(in_path).collect_schema()
    has_y = "y" in schema
    # __kdays_listed（新股保护列）不是因子，不做 rank-z（由 key_cols 透传）
    feature_cols = [c for c in schema.names()
                    if c not in ("ts_code", "trade_date", "y", "__kdays_listed")]
    logger.info("panel schema: %d 个因子列 (%.1fs)", len(feature_cols), time.time() - t0)

    uni_parts = []
    # Glob all year shards — supports both short (2023-2026) and long (2018+) bundles.
    for p in sorted((args.bundle / "universe_mask").glob("year=*.parquet")):
        uni_parts.append(pl.read_parquet(p).select(["trade_date", "ts_code", "in_universe"]))
    if not uni_parts:
        raise SystemExit(f"no universe_mask shards in {args.bundle}/universe_mask/")
    universe = pl.concat(uni_parts)
    logger.info("universe: %d 行", len(universe))

    # 流式 rank-z（不再全量载入面板）
    if date_from is not None:
        # 增量：输出新日期行到临时文件 → 合并写回已有面板
        inc_out = out_path.with_name(out_path.stem + "_inc.parquet")
        cross_sectional_rank_z_streaming(
            in_path, universe, feature_cols, inc_out,
            has_y=has_y, batch_cols=args.batch_cols, date_from=date_from,
        )
        if not inc_out.exists():
            # 输入面板无 date_from 之后的行（增量库尚未更新）→ 无新行，面板未变更
            logger.info("无新日期行（输入面板已覆盖到 date_from=%s 之后无数据），面板未变更",
                        args.date_from)
            return 0
        new_rows = pl.read_parquet(inc_out)
        # y 用实际值填充（target_y.parquet），不补 null：
        # 增量行也参与后续模型迭代训练，缺 y 的新行对训练无意义。
        # 最近 3 个交易日（T+3 标签未形成）自然缺失为 null，模型可自行处理。
        if "y" in new_rows.columns:
            new_rows = new_rows.drop("y")  # 以 target_y 为准，避免 join 列名冲突
        target_path = args.bundle / "target_y.parquet"
        if target_path.exists():
            tgt = pl.read_parquet(target_path).select(["trade_date", "ts_code", "y"])
            n_before = len(new_rows)
            new_rows = new_rows.join(tgt, on=["trade_date", "ts_code"], how="left")
            n_with_y = int(new_rows["y"].is_not_null().sum())
            logger.info("y 实际填充: %d/%d 行（target_y.parquet；最近 3 日标签未形成自动缺失）",
                        n_with_y, n_before)
        else:
            logger.warning("target_y.parquet 不存在，y 缺失（迭代训练请先运行 _build_bundle_basics.py）")
        logger.info("增量 rank-z 完成: %d 个新日期行（%s ~ %s）",
                    len(new_rows), new_rows["trade_date"].min(), new_rows["trade_date"].max())
        merge_incremental(out_path, new_rows, new_rows.columns)
        # 先释放 read_parquet 的内存映射句柄再删临时文件：
        # Windows 下 DataFrame 存活期间文件被 mmap 锁定，unlink 报 WinError 5
        del new_rows
        gc.collect()
        try:
            inc_out.unlink(missing_ok=True)
        except PermissionError:
            logger.warning("临时文件 %s 删除失败（被占用），残留无害：下次运行会覆盖", inc_out)
    else:
        cross_sectional_rank_z_streaming(
            in_path, universe, feature_cols, out_path,
            has_y=has_y, batch_cols=args.batch_cols,
        )

    # Sanity stats（惰性抽查 3 列，不整表读回）
    out_scan = pl.scan_parquet(out_path)
    for c in feature_cols[:3]:
        s = out_scan.select(pl.col(c)).collect()[c]
        logger.info("  %s: min=%.4f mean=%.4f max=%.4f", c, s.min(), s.mean(), s.max())

    logger.info("wrote %s (%.1f MB, 用时 %.1f 分钟)",
                out_path, out_path.stat().st_size / 1e6, (time.time() - t0) / 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
