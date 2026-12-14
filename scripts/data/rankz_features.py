"""因子面板的截面 rank-z 变换：按交易日剥离行业与自由流通市值暴露后转为分位。

输出默认按年分区写成 ``out_dir/year=YYYY/YYYY.parquet``；``--single-file`` 时
合并为单个 parquet。列筛选由 ``--column-config`` 指定的 JSON 控制。
上市不足 ``--min-listed-days`` 的次新股整行剔除，不进入回归与输出面板。

用法：
  e:/code/venv/Scripts/python.exe scripts/data/rankz_features.py
  e:/code/venv/Scripts/python.exe scripts/data/rankz_features.py --incremental
  e:/code/venv/Scripts/python.exe scripts/data/rankz_features.py \
      --column-config rankz_columns.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from scipy.linalg import qr as sp_qr
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.common.panel import panel_glob
from scripts.common.paths import CLEAN_PANEL, ORIGIN_DB, RAW_PAENL, SW_INDUSTRY
from scripts.common.universe import MIN_LISTED_DAYS, first_seen_join, listed_days_expr
from src.factors.registry import sanitize_factor_series

logger = logging.getLogger(__name__)

KEY_COL = ["stock_code", "trade_date"]


def load_column_config(config_path: Path | None, schema: list[str]) -> list[str]:
    """读取列配置，返回按面板实际列名过滤后的原样透传列。"""
    if config_path is None:
        return [], []
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    known = set(schema)
    pass_cols = [c for c in cfg.get("pass_cols", []) if c in known]
    for prefix in cfg.get("pass_prefix", []):
        pass_cols += [c for c in schema
                      if c.startswith(prefix) and c not in KEY_COL and c not in pass_cols]
    return pass_cols

def filter_feature(panel_path: Path, threshold: float = 0.5,
                   exclude=()) -> list[str]:
    """按全样列空值占比筛选因子：保留空值占比低于 threshold 的列。"""
    panel = pl.scan_parquet(panel_glob(panel_path), hive_partitioning=False)
    excluded = set(exclude)
    feature_cols = [c for c in panel.collect_schema().names()
                    if c not in KEY_COL and c not in excluded]
    if not feature_cols:
        return []
    # 宽表逐列聚合交给 DuckDB 流式执行；Polars 会把整张宽表读入内存。
    select = ", ".join(
        f'avg(CAST("{c}" IS NULL AS DOUBLE)) AS "{c}"' for c in feature_cols)
    con = duckdb.connect()
    try:
        values = con.execute(
            f"SELECT {select} FROM read_parquet(?)",
            [str(panel_glob(panel_path))],
        ).fetchone()
    finally:
        con.close()
    ratio = dict(zip(feature_cols, values))
    kept = [f for f in feature_cols if ratio[f] < threshold]
    dropped = [f for f in feature_cols if ratio[f] >= threshold]
    logger.info("空值占比低于 %.2f 的因子 %d/%d；剔除: %s",
                threshold, len(kept), len(feature_cols), dropped)
    return kept

def load_cap_industry(db_path: Path = ORIGIN_DB) -> pl.DataFrame:
    """读取每日自由流通市值、申万一级行业与上市天数，供截面回归剥离风格暴露。

    市值取 ``close × free_float_share``：定价由可交易筹码驱动，总市值含大量
    锁仓股本，会低估央企/银行的实际自由流通规模。
    """
    sw_path = SW_INDUSTRY.as_posix().replace("'", "''")
    con = duckdb.connect(db_path, read_only=True)
    try:
        frame = con.execute(
            "SELECT s.stock_code, s.date AS trade_date,"
            " s.close * s.free_float_share AS cap,"
            " sw.sw_lvl1_code AS industry,"
            f" {listed_days_expr('s.date')} AS listed_days"
            " FROM stock_daily s"
            f" LEFT JOIN read_parquet('{sw_path}') sw"
            " ON sw.stock_code = s.stock_code AND sw.date = s.date"
            f" {first_seen_join('fs', 's.stock_code')}"
            " ORDER BY s.stock_code, s.date").pl()
    finally:
        con.close()
    return frame


def design_q(ind_codes: np.ndarray, lc: np.ndarray) -> np.ndarray:
    """构造 [行业哑变量 | 标准化 log 自由流通市值] 的 QR 正交基。"""
    present, codes = np.unique(ind_codes, return_inverse=True)
    design = np.zeros((len(codes), present.size), dtype=np.float32)
    design[np.arange(len(codes)), codes] = 1.0
    design /= np.sqrt(design.sum(axis=0, keepdims=True))
    lc = (lc - lc.mean()) / (lc.std() + 1e-9)
    basis, _ = sp_qr(np.column_stack([design, lc]), mode="economic", check_finite=False)
    return basis


def daily_rankz(df: pl.DataFrame, feature_cols: list[str],
                min_stocks: int = 300,
                min_listed_days: int = MIN_LISTED_DAYS) -> pl.DataFrame | None:
    """单日截面 rank-z：返回键列 + 变换后因子列；有效股票不足时返回 None。

    ``df`` 必须包含 cap、industry 与 listed_days 列。空值不参与排序；上市不足
    ``min_listed_days`` 自然日的次新股整行剔除，不进入回归估计与输出面板。
    """
    cap = df["cap"].to_numpy()
    ind = np.array([i if i is not None else "" for i in df["industry"].to_list()])
    listed = df["listed_days"].fill_null(0).to_numpy()

    base = (np.isfinite(cap) & (cap > 0) & (ind != "")
            & (listed >= min_listed_days))
    if int(base.sum()) < min_stocks:
        return None
    df = df.filter(pl.Series("_keep", base))
    x = df.select(feature_cols).to_numpy()
    cap = df["cap"].to_numpy()
    ind = np.array([i if i is not None else "" for i in df["industry"].to_list()])
    lc = np.log(cap)

    out = np.full(x.shape, np.nan)
    qcache: dict[bytes, np.ndarray] = {}
    for j in range(x.shape[1]):
        mask = np.isfinite(x[:, j])
        n = int(mask.sum())
        if n < min_stocks:
            continue
        key = mask.tobytes()
        basis = qcache.get(key)
        if basis is None:
            basis = qcache[key] = design_q(ind[mask], lc[mask])
        values = x[mask, j]
        out[mask, j] = (rankdata(values - basis @ (basis.T @ values)) / n - 0.5) * 2

    return df.select(KEY_COL).with_columns(
        [sanitize_factor_series(pl.Series(name, out[:, j]))
         for j, name in enumerate(feature_cols)])


def rankz_chunk(scan: pl.LazyFrame, dates: list[dt.date], select_cols: list[str],
                feature_cols: list[str], val: pl.DataFrame, pass_cols: list[str],
                min_stocks: int,
                min_listed_days: int = MIN_LISTED_DAYS) -> pl.DataFrame | None:
    """对一批交易日逐日做 rank-z；整批无有效截面时返回 None。

    透传的浮点列同样经 ``sanitize_factor_series`` 转成 Float32，避免输出面板
    内因子列与透传列精度不一致。
    """
    df = (scan.filter(pl.col("trade_date").is_in(dates))
          .select(select_cols).collect()
          .join(val, on=["trade_date", "stock_code"])
          .sort(["trade_date", "stock_code"]))
    parts = []
    for day in df.partition_by("trade_date", maintain_order=True):
        ranked = daily_rankz(day, feature_cols, min_stocks, min_listed_days)
        if ranked is not None:
            parts.append(ranked)
    if not parts:
        return None
    result = pl.concat(parts)
    if pass_cols:
        passthrough = df.select(KEY_COL + pass_cols)
        float_pass = [c for c in pass_cols if passthrough.schema[c].is_float()]
        if float_pass:
            passthrough = passthrough.with_columns(
                [sanitize_factor_series(passthrough[c]) for c in float_pass])
        result = passthrough.join(result, on=KEY_COL, how="inner")
    return result


def merge_into(dst: Path, parts: Path, append: bool) -> None:
    """把分片写成 dst；append 为真且 dst 已存在时与存量按行拼接。

    新增日期均晚于存量最后日期，两侧各自有序，直接纵向拼接即可保持有序。
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    fresh = pl.scan_parquet(parts)
    frame = (pl.concat([pl.scan_parquet(dst), fresh], how="vertical")
             if append and dst.exists() else fresh)
    frame.sink_parquet(tmp, compression="zstd", compression_level=5)
    tmp.replace(dst)


def cross_sectional_rank_z_streaming(
    in_path: Path,
    feature_cols: list[str],
    out_dir: Path,
    batch: int = 20,
    pass_cols: list[str] | None = None,
    single_file: Path | None = None,
    min_stocks: int = 300,
    min_listed_days: int = MIN_LISTED_DAYS,
    since: dt.date | None = None,
) -> int:
    """流式 rank-z：按年分批计算，返回写出的年数。

    Args:
        in_path: 原始面板（parquet 文件或按年分片的目录）
        feature_cols: 参与变换的因子列
        out_dir: 分片与年文件的输出目录
        batch: 每批处理的交易日数
        pass_cols: 原样透传、不参与变换的列
        single_file: 给定后合并输出为该单文件
        min_stocks: 单日最少有效股票数
        min_listed_days: 最小上市自然日数，次新股整行剔除
        since: 只处理该日期之后的交易日；给定后与存量面板拼接
    """
    pass_cols = list(pass_cols or [])
    select_cols = KEY_COL + feature_cols + pass_cols
    scan = pl.scan_parquet(panel_glob(in_path), hive_partitioning=False)
    if since is not None:
        scan = scan.filter(pl.col("trade_date") > since)
    dates = scan.select(pl.col("trade_date").unique()).collect()["trade_date"] \
        .sort().to_list()
    if not dates:
        logger.info("无待处理交易日（起始 %s）", since)
        return 0

    t0 = time.time()
    val = load_cap_industry()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("_parts_*"):
        shutil.rmtree(stale, ignore_errors=True)
    years = sorted({d.year for d in dates})
    n_batch = sum(
        (len([d for d in dates if d.year == y]) + batch - 1) // batch for y in years)
    logger.info("交易日 %d 个 / %d 批 | 因子 %d 列 | 透传 %d 列",
                len(dates), n_batch, len(feature_cols), len(pass_cols))

    done = 0
    for year in years:
        year_dates = [d for d in dates if d.year == year]
        tmp_dir = out_dir / f"_parts_{year}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        n_part = 0
        for i in range(0, len(year_dates), batch):
            result = rankz_chunk(scan, year_dates[i: i + batch], select_cols,
                                 feature_cols, val, pass_cols, min_stocks,
                                 min_listed_days)
            done += 1
            if result is not None:
                result.write_parquet(tmp_dir / f"{i:05d}_panel.parquet",
                                     compression="zstd", compression_level=3)
                n_part += 1
            logger.info("批量计算[%d/%d] %d batch %d~%d | 用时 %.1f 分钟",
                        done, n_batch, year, i, i + batch - 1, (time.time() - t0) / 60)
        if n_part == 0:
            logger.warning("%d 年无有效截面，跳过", year)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            continue
        if single_file is None:
            dst = out_dir / f"year={year}" / f"{year}.parquet"
            merge_into(dst, tmp_dir / "*.parquet", append=since is not None)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            logger.info("已写出 %s", dst)

    if single_file is not None:
        if not any(out_dir.glob("_parts_*/*.parquet")):
            logger.error("无有效截面，未生成 %s", single_file)
            return 0
        merge_into(Path(single_file), out_dir / "_parts_*" / "*.parquet",
                   append=since is not None)
        for year in years:
            shutil.rmtree(out_dir / f"_parts_{year}", ignore_errors=True)
        logger.info("已写出 %s", single_file)

    logger.info("流式 rank-z 完成: %d 年 / %d 批，用时 %.1f 分钟",
                len(years), n_batch, (time.time() - t0) / 60)
    return len(years)


def plan_incremental(raw_schema: list[str], clean_path: Path,
                     configured_pass: list[str]) -> tuple[list[str], list[str], dt.date] | None:
    """
    以存量清洗面板为准确定增量列集与起始日期；存量为空时返回 None。
    
    Args:
        raw_schema: 原面板因子列名
        clean_path: rankz后的面板存放路径
        configured_pass: 需要跳过rankz的列的配置文件中pass列表
    """
    if not Path(clean_path).exists():
        return None
    scan = pl.scan_parquet(panel_glob(clean_path), hive_partitioning=False)
    stored = scan.collect_schema().names()
    since = scan.select(pl.max("trade_date")).collect().item()
    if not stored or since is None:
        return None
    absent = [c for c in stored if c not in set(raw_schema)]
    if absent:
        raise ValueError(
            f"存量面板有 {len(absent)} 列不在原始面板中（如 {absent[:3]}），请全量重建")
    pass_cols = [c for c in stored if c in set(configured_pass)]
    pass_set = set(pass_cols)
    feature_cols = [c for c in stored if c not in KEY_COL and c not in pass_set]
    return feature_cols, pass_cols, since


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="因子面板截面 rank-z 变换")
    ap.add_argument("--feature-panel-in", default=RAW_PAENL, type=Path,
                    help="原始因子面板：parquet 文件或按年分片的目录")
    ap.add_argument("--feature-panel-out", default=CLEAN_PANEL, type=Path,
                    help="输出目录，按年写成 year=YYYY/YYYY.parquet")
    ap.add_argument("--batch", type=int, default=6000,
                    help="每批处理的交易日数（内存控制）")
    ap.add_argument("--column-config", default=None, type=Path,
                    help='JSON 配置：{"pass_cols": [...], "pass_prefix": [...], "exclude": [...]}')
    ap.add_argument("--single-file", action="store_true",
                    help="合并输出为单个 parquet（--feature-panel-out 视为文件路径）")
    ap.add_argument("--incremental", action="store_true",
                    help="只处理存量面板最后日期之后的交易日")
    ap.add_argument("--min-stocks", type=int, default=300,
                    help="单日最少有效股票数")
    ap.add_argument("--min-listed-days", type=int, default=MIN_LISTED_DAYS,
                    help="最小上市自然日数，次新股整行剔除")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        force=True)
    args = parse_args(argv)
    raw_schema = pl.scan_parquet(panel_glob(args.feature_panel_in),
                                 hive_partitioning=False).collect_schema().names()
    pass_cols = load_column_config(args.column_config, raw_schema)

    if args.single_file:
        single_file, out_dir = Path(args.feature_panel_out), Path(args.feature_panel_out).parent
    else:
        single_file, out_dir = None, Path(args.feature_panel_out)

    since = None
    feature_cols = None
    if args.incremental:
        plan = plan_incremental(raw_schema, single_file or out_dir, pass_cols)
        if plan is not None:
            feature_cols, pass_cols, since = plan
            logger.info("增量模式: 从 %s 之后开始，因子 %d 列", since, len(feature_cols))
        else:
            logger.info("存量面板为空，转为全量构建")
    if feature_cols is None:
        feature_cols = filter_feature(args.feature_panel_in,
                                      exclude=set(pass_cols))

    cross_sectional_rank_z_streaming(
        args.feature_panel_in, feature_cols, out_dir, batch=args.batch,
        pass_cols=pass_cols, single_file=single_file, min_stocks=args.min_stocks,
        min_listed_days=args.min_listed_days, since=since)
    return 0


if __name__ == "__main__":
    sys.exit(main())
