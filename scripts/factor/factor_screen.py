"""因子筛选与冗余剔除 pipeline（评估 → 逻辑/预测粗滤 → 相关性去重 → Löwdin 正交化 → RFE）。

子命令（通用参数可放在子命令前或后）：
  evaluate       全因子日度 IC 与单因子多头组合指标（start_year~end_year）
  summarize      由 daily_eval.parquet 重建因子指标表
  select         逻辑剔除 + 预测能力粗滤 + 相关性去重
  market         mkt_* 时序评估与相关去重
  orthogonalize  对保留因子做每日截面 Löwdin 对称正交化并写正交面板
  rfe            LightGBM 递归特征消除（缺省最近 5 年训练、end_year 验证）
  export         最终清单之外的因子写成训练用 drop JSON（同 s1.json）
  all            按上述顺序串行执行完整 pipeline

约定：
  * 单因子多头组合：方向 = sign(全样本 IC)；每日取方向调整后因子值
    前 10% 的股票等权，收益为 t+1 日的开盘至开盘超额（相对当日等权基准），
    过滤 t+1 不可买（停牌/ST/涨跌停）与缺失。不计交易成本、不做缓冲。
  * 逻辑剔除：registry category 属于纯相关/技术/基准代理/复杂条件公式的因子。
  * 时间截断：`--end-year` 默认 2024（2025 起留作样本外），逐日评测剔除末
    max(10, hold_days) 个交易日以避免标签前瞻；年度方向门取 (end_year-1, end_year)。
    输出列名沿用历史 `ic10__`/`icy__` 前缀，与 `--hold-days` 无关。
  * 粗滤：|IC| > 0.02、最近两个完整年度与近 9/12 月超额为正、多头夏普
    > 0.3、Calmar > 0.1、日超额 HAC t（lag=10）> 1.28（单侧 10% 临界）。
  * 相关性去重：截面相关 |r| >= 0.70 时保留 |IC| 更高者（贪心）。
  * mkt_*：状态分层 Welch |t| > 1.28 且时序相关 |r| < 0.70，再并入 RFE 特征池。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common.metrics import daily_rank_ic, hac_t  # noqa: E402
from scripts.common.panel import panel_columns, year_files  # noqa: E402
from scripts.common.paths import CLEAN_PANEL, ORTH_PANEL  # noqa: E402
from scripts.common.schema import KEY_COL  # noqa: E402
from scripts.common.windows import HOLD_DAYS  # noqa: E402
from scripts.portfolio.backtest import ReturnLoader  # noqa: E402

logger = logging.getLogger("factor_screen")

AUX_PREFIX = "mkt_"
AUX_COLS = {"dv_missing", "dv_paying", "adj_event"}
LOGIC_DROP_CATEGORIES = {
    "correlation", "cap_weighted", "technical", "price", "adv_extended", "benchmark",
}
MIN_ABS_IC = 0.02
MIN_SHARPE = 0.3
MIN_CALMAR = 0.1
MIN_EXCESS_T = 1.28
EXCESS_T_LAGS = 10
CORR_THRESHOLD = 0.70
MKT_CORR_THRESHOLD = 0.70
MIN_STATE_T = 1.28
REBALANCE_DAYS = 252
RECENT_DAYS = {9: 21 * 9, 12: 252}
DEFAULT_TARGET = ROOT / "data/target_y_neutralized.parquet"
DEFAULT_OUT = ROOT / "runs/factor_screen"
DEFAULT_DROP_JSON = ROOT / "base.json"


@dataclass(frozen=True)
class ScreenConfig:
    """一次因子筛选的完整配置：路径、时间范围、阈值与 RFE 窗口。"""
    panel: Path = CLEAN_PANEL
    target: Path = DEFAULT_TARGET
    out: Path = DEFAULT_OUT
    orth_panel: Path = ORTH_PANEL
    drop_json: Path = DEFAULT_DROP_JSON
    start_year: int = 2014
    end_year: int = 2024
    batch_cols: int = 20
    min_stocks: int = 300
    factor_limit: int = 0
    hold_days: int = 10
    min_abs_ic: float = MIN_ABS_IC
    min_sharpe: float = MIN_SHARPE
    min_calmar: float = MIN_CALMAR
    min_excess_t: float = MIN_EXCESS_T
    corr_threshold: float = CORR_THRESHOLD
    mkt_corr_threshold: float = MKT_CORR_THRESHOLD
    min_state_t: float = MIN_STATE_T
    orth_start_year: int | None = None
    orth_end_year: int | None = None
    rfe_train_start_year: int | None = None
    rfe_train_end_year: int | None = None
    rfe_valid_year: int | None = None
    rfe_target_col: str | None = None
    rfe_rounds: int = 200
    rfe_min_features: int = 10
    rfe_step_frac: float = 0.10

    def require_years(self) -> tuple[int, int]:
        """粗滤年度方向门所需的最近两个完整年度。"""
        return (self.end_year - 1, self.end_year)

    def orth_range(self) -> tuple[int, int]:
        """正交面板起止年份，缺省跟随评估起止年。"""
        start = self.orth_start_year if self.orth_start_year is not None else self.start_year
        end = self.orth_end_year if self.orth_end_year is not None else self.end_year
        return start, end

    def rfe_window(self) -> tuple[tuple[int, int], int]:
        """RFE 训练区间与验证年份；缺省最近 5 年训练、end_year 验证。"""
        train_end = (self.rfe_train_end_year if self.rfe_train_end_year is not None
                     else self.end_year - 1)
        train_start = (self.rfe_train_start_year
                       if self.rfe_train_start_year is not None
                       else max(self.start_year, train_end - 4))
        valid = self.rfe_valid_year if self.rfe_valid_year is not None else self.end_year
        return (train_start, train_end), valid

    def rfe_target(self) -> str:
        """RFE 目标列名；缺省为对应 hold_days 的 gaussian_rank 标签。"""
        return self.rfe_target_col or f"gaussian_rank{self.hold_days}"

    def validate(self) -> None:
        """检查年份窗口与关键参数合法性。"""
        if self.end_year - 1 < self.start_year:
            raise ValueError(
                f"需要至少两个完整年度用于粗滤：start_year={self.start_year}, "
                f"end_year={self.end_year}")
        if self.hold_days not in HOLD_DAYS:
            raise ValueError(f"hold_days 必须是 {HOLD_DAYS} 之一")
        if self.batch_cols <= 0 or self.min_stocks <= 0:
            raise ValueError("batch_cols 与 min_stocks 必须为正")
        if not 0 < self.rfe_step_frac < 1:
            raise ValueError("rfe_step_frac 必须在 (0,1) 内")
        if self.rfe_rounds <= 0 or self.rfe_min_features <= 0:
            raise ValueError("rfe_rounds 与 rfe_min_features 必须为正")
        orth_start, orth_end = self.orth_range()
        if orth_start > orth_end:
            raise ValueError(f"正交化年份窗口非法: {orth_start}~{orth_end}")
        (train_start, train_end), valid = self.rfe_window()
        if train_start > train_end:
            raise ValueError(f"RFE 训练年份窗口非法: {train_start}~{train_end}")
        if valid <= train_end:
            raise ValueError(f"RFE 验证年 {valid} 必须晚于训练结束年 {train_end}")


def panel_years(panel: Path, start_year: int, end_year: int) -> list[int]:
    """返回区间内存在分区文件的年份。"""
    return [year for year in range(start_year, end_year + 1)
            if year_files(panel, year)]


def panel_factor_columns(panel: Path, year: int) -> list[str]:
    """面板中的连续横截面因子（排除键列、市场状态与 0/1 标记列）。"""
    files = year_files(panel, year)
    if not files:
        raise FileNotFoundError(f"面板缺少 year={year} 分区: {panel}")
    names = pl.scan_parquet(files).collect_schema().names()
    return [c for c in names
            if c not in KEY_COL and not c.startswith(AUX_PREFIX)
            and c not in AUX_COLS]


def factor_categories() -> dict[str, str]:
    """factor id → registry 类别。"""
    from scripts.data.build_feature_panel import registered_factor_ids
    _, factors = registered_factor_ids()
    return {fid: entry.category for fid, entry in factors.items()}


def forward_returns(start: dt.date, end: dt.date) -> pl.DataFrame:
    """t 日因子对应的 t+1 日多头超额与可买标记（open-to-open，相对等权基准）。"""
    frame = ReturnLoader(start, end).frame()
    out = (frame.select(KEY_COL + ["excess", "buyable"])
           .sort(["stock_code", "trade_date"])
           .with_columns(
               pl.col("excess").shift(-1).over("stock_code").alias("fwd_excess"),
               pl.col("buyable").shift(-1).over("stock_code").alias("fwd_buyable"))
           .select(KEY_COL + ["fwd_excess", "fwd_buyable"]))
    return out


def load_target(path: Path, start_year: int, end_year: int,
                hold_days: int = 10) -> pl.DataFrame:
    """读取目标面板并把 ret_{D}/y_excess_{D} 统一列名为 ret/y_excess。"""
    ret_col = f"ret_{hold_days}"
    excess_col = f"y_excess_{hold_days}"
    schema = pl.scan_parquet(path).collect_schema().names()
    missing = [c for c in (ret_col, excess_col) if c not in schema]
    if missing:
        raise ValueError(f"目标面板 {path} 缺少列 {missing}")
    frame = (pl.scan_parquet(path)
             .select(KEY_COL + [pl.col(ret_col).alias("ret"),
                                pl.col(excess_col).alias("y_excess")])
             .filter(pl.col("trade_date").dt.year().is_between(start_year, end_year))
             .collect())
    return frame


def evaluate(cfg: ScreenConfig) -> None:
    """逐因子计算日度 IC 与多头组合超额，写出日度宽表与因子指标表。"""
    out_dir = cfg.out
    out_dir.mkdir(parents=True, exist_ok=True)
    years = panel_years(cfg.panel, cfg.start_year, cfg.end_year)
    if not years:
        raise FileNotFoundError(
            f"面板 {cfg.panel} 在 {cfg.start_year}~{cfg.end_year} 无年份文件")
    factors = panel_factor_columns(cfg.panel, years[0])
    if cfg.factor_limit > 0:
        factors = factors[:cfg.factor_limit]
    logger.info("连续横截面因子 %d 个 | %d~%d | hold_days=%d",
                len(factors), cfg.start_year, cfg.end_year, cfg.hold_days)
    tgt = load_target(cfg.target, cfg.start_year, cfg.end_year, cfg.hold_days)
    if tgt.is_empty():
        raise ValueError(
            f"目标面板 {cfg.target} 在 {cfg.start_year}~{cfg.end_year} 无数据")
    end_date = tgt["trade_date"].max()
    dates = tgt["trade_date"].unique().sort()
    drop_days = max(10, cfg.hold_days)
    safe_end = dates[-(drop_days + 1)] if len(dates) > drop_days else end_date
    tgt = tgt.filter(pl.col("trade_date") <= safe_end)
    start_date = dt.date(cfg.start_year, 1, 1)
    fwd = forward_returns(start_date, end_date)
    logger.info("前瞻超额 %d 行 | 标签 %d 行 | 评测截止 %s",
                fwd.height, tgt.height, safe_end)

    batches = [factors[i:i + cfg.batch_cols]
               for i in range(0, len(factors), cfg.batch_cols)]
    parts: dict[int, list[pl.DataFrame]] = defaultdict(list)
    for year in years:
        files = year_files(cfg.panel, year)
        ty = tgt.filter(pl.col("trade_date").dt.year() == year)
        fy = fwd.filter(pl.col("trade_date").dt.year() == year)
        schema = set(pl.scan_parquet(files).collect_schema().names())
        present = [f for f in factors if f in schema]
        if len(present) != len(factors):
            logger.warning("year=%d 缺少因子 %s", year,
                           sorted(set(factors) - set(present)))
        if not present:
            continue
        df = (pl.scan_parquet(files).select(KEY_COL + present).collect()
              .join(ty, on=KEY_COL, how="inner")
              .join(fy, on=KEY_COL, how="left")
              .with_columns([
                  pl.col("ret").rank(method="average").over("trade_date").alias("__rt"),
                  pl.col("y_excess").rank(method="average").over("trade_date").alias("__rty"),
                  pl.col("fwd_excess").alias("__fx"),
                  pl.col("fwd_buyable").fill_null(False).alias("__buy"),
              ]))
        for bi, batch in enumerate(batches):
            cols = [f for f in batch if f in present]
            if not cols:
                continue
            sub = df.select(["trade_date", "__rt", "__rty", "__fx", "__buy"] + cols)
            sub = sub.with_columns([
                pl.col(f).rank(method="average").over("trade_date").alias(f"__r_{f}")
                for f in cols
            ]).with_columns([
                pl.col(f).count().over("trade_date").cast(pl.Float64).alias(f"__c_{f}")
                for f in cols
            ]).with_columns([
                (pl.col(f"__r_{f}") / pl.col(f"__c_{f}")).alias(f"__p_{f}")
                for f in cols
            ])
            aggs = []
            for f in cols:
                pct = pl.col(f"__p_{f}")
                buy = pl.col("__buy") & pl.col("__fx").is_not_null()
                top = (pct >= 0.9) & buy
                bot = (pct <= 0.1) & buy
                aggs += [
                    pl.corr(pl.col(f"__r_{f}"), pl.col("__rt")).alias(f"ic10__{f}"),
                    pl.corr(pl.col(f"__r_{f}"), pl.col("__rty")).alias(f"icy__{f}"),
                    pl.col("__fx").filter(top).mean().alias(f"top__{f}"),
                    pl.col("__fx").filter(bot).mean().alias(f"bot__{f}"),
                ]
            daily = (sub.group_by("trade_date")
                     .agg([pl.len().alias("__n")] + aggs)
                     .filter(pl.col("__n") >= cfg.min_stocks)
                     .drop("__n"))
            parts[bi].append(daily)
        del df
        logger.info("year=%d 完成", year)

    wide = None
    for bi, chunk in parts.items():
        merged = pl.concat(chunk).sort("trade_date")
        wide = merged if wide is None else wide.join(
            merged, on="trade_date", how="full", coalesce=True)
    if wide is None:
        raise ValueError("没有可用的因子评估结果")
    wide = wide.sort("trade_date")
    wide.write_parquet(out_dir / "daily_eval.parquet", compression="zstd")
    logger.info("日度评估写出 %s | %d 日 × %d 列",
                out_dir / "daily_eval.parquet", wide.height, wide.width)
    summarize(cfg, wide, factors)


def combine_long(daily: pl.DataFrame, factor: str, ic_mean: float) -> np.ndarray:
    """按 IC 符号取纯多头组（top 或 bottom 10%）的日度超额。"""
    top = daily[f"top__{factor}"].to_numpy().astype(np.float64)
    bot = daily[f"bot__{factor}"].to_numpy().astype(np.float64)
    series = top if ic_mean >= 0 else bot
    return np.nan_to_num(series, nan=0.0)


def combine_long_short(daily: pl.DataFrame, factor: str, ic_mean: float) -> np.ndarray:
    """按 IC 符号取多空组合日度超额：sign(IC) × (top 10% - bottom 10%)。"""
    top = daily[f"top__{factor}"].to_numpy().astype(np.float64)
    bot = daily[f"bot__{factor}"].to_numpy().astype(np.float64)
    raw = top - bot
    series = raw if ic_mean >= 0 else -raw
    return np.nan_to_num(series, nan=0.0)


def summarize_only(out_dir: Path, cfg: ScreenConfig | None = None) -> None:
    """从已有 daily_eval.parquet 重建因子指标表（年度门按数据最大年份推导）。"""
    daily = pl.read_parquet(out_dir / "daily_eval.parquet")
    if daily.is_empty():
        raise ValueError(f"{out_dir / 'daily_eval.parquet'} 为空")
    last_year = int(daily["trade_date"].max().year)
    base = cfg if cfg is not None else ScreenConfig(out=out_dir)
    effective = replace(base, out=out_dir, end_year=last_year)
    factors = [c[len("ic10__"):] for c in daily.columns if c.startswith("ic10__")]
    summarize(effective, daily, factors)


def coarse_pass(cfg: ScreenConfig, metrics: pl.DataFrame) -> pl.Series:
    """预测能力粗滤布尔条件：IC、近期方向、多头风险调整与显著性。"""
    require_years = cfg.require_years()
    missing = [f"excess_{year}" for year in require_years
               if f"excess_{year}" not in metrics.columns]
    if missing:
        raise ValueError(
            f"factor_metrics 缺少年度列 {missing}，请确认 --end-year 与 evaluate 一致")
    passed = (
        (metrics["ic_mean"].abs() > cfg.min_abs_ic)
        & (metrics["sharpe"] > cfg.min_sharpe)
        & (metrics["calmar"] > cfg.min_calmar)
        & (metrics["excess_t"] > cfg.min_excess_t)
        & (metrics["recent_9m"] > 0) & (metrics["recent_12m"] > 0))
    for year in require_years:
        passed = passed & (metrics[f"excess_{year}"] > 0)
    return passed


def portfolio_stats(dates: pl.Series, series: np.ndarray,
                    require_years: tuple[int, int]) -> dict:
    """夏普、Calmar、最大回撤、超额 HAC t、分年与近 9/12 月超额。"""
    n = len(series)
    if n < 30:
        out = {"sharpe": np.nan, "calmar": np.nan, "maxdd": np.nan,
               "ann_return": np.nan, "excess_t": np.nan,
               "recent_9m": np.nan, "recent_12m": np.nan}
        for year in require_years:
            out[f"excess_{year}"] = np.nan
        return out
    mean, std = float(series.mean()), float(series.std(ddof=1))
    sharpe = mean / std * np.sqrt(REBALANCE_DAYS) if std > 0 else np.nan
    nav = np.cumprod(1.0 + series)
    peak = np.maximum.accumulate(nav)
    mdd = float(np.min(nav / peak - 1.0))
    ann = float(nav[-1] ** (REBALANCE_DAYS / n) - 1.0) if nav[-1] > 0 else np.nan
    calmar = ann / abs(mdd) if mdd < 0 else np.nan
    years = dates.dt.year().to_numpy()
    out = {"sharpe": sharpe, "calmar": calmar, "maxdd": mdd, "ann_return": ann,
           "excess_t": hac_t(series, EXCESS_T_LAGS)}
    for year in require_years:
        mask = years == year
        out[f"excess_{year}"] = (float(np.prod(1.0 + series[mask]) - 1.0)
                                 if mask.any() else np.nan)
    for months, days in RECENT_DAYS.items():
        seg = series[-days:]
        out[f"recent_{months}m"] = (float(np.prod(1.0 + seg) - 1.0)
                                    if len(seg) == days else np.nan)
    return out


def summarize(cfg: ScreenConfig, daily: pl.DataFrame, factors: list[str]) -> None:
    """把日度宽表汇总成因子指标表。"""
    out_dir = cfg.out
    out_dir.mkdir(parents=True, exist_ok=True)
    daily = daily.sort("trade_date")
    dates = daily["trade_date"]
    require_years = cfg.require_years()
    rows = []
    for f in factors:
        if f"ic10__{f}" not in daily.columns:
            continue
        ic10 = daily[f"ic10__{f}"].to_numpy().astype(np.float64)
        ic10 = ic10[np.isfinite(ic10)]
        if ic10.size == 0:
            continue
        icy = daily[f"icy__{f}"].to_numpy().astype(np.float64)
        icy = icy[np.isfinite(icy)]
        mean, std = float(ic10.mean()), float(ic10.std(ddof=1))
        icir = mean / std if std > 0 else np.nan
        t = icir * np.sqrt(len(ic10)) if np.isfinite(icir) else np.nan
        excess = combine_long(daily, f, mean)
        stats = portfolio_stats(dates, excess, require_years)
        ls_stats = portfolio_stats(dates, combine_long_short(daily, f, mean),
                                   require_years)
        ls_cols = {f"ls_{key}": value for key, value in ls_stats.items()}
        rows.append({
            "factor": f, "n_days": len(ic10),
            "ic_mean": mean, "ic_std": std, "icir": icir, "ic_t": t,
            "ic_win": float((ic10 > 0).mean()),
            "ic_yex_mean": float(icy.mean()) if icy.size else np.nan,
            **stats, **ls_cols,
        })
    if not rows:
        raise ValueError("没有可汇总的因子指标")
    frame = pl.DataFrame(rows).sort(pl.col("ic_mean").abs(), descending=True)
    frame.write_csv(out_dir / "factor_metrics.csv")
    passed = frame.filter(coarse_pass(cfg, frame))
    logger.info("因子指标 %d 个 | 预测能力粗滤后 %d 个", frame.height, passed.height)
    passed.write_csv(out_dir / "factor_metrics_passed.csv")


def load_metrics(out_dir: Path) -> pl.DataFrame:
    return pl.read_csv(out_dir / "factor_metrics.csv")


def select(cfg: ScreenConfig) -> None:
    """逻辑剔除 + 粗滤 + 相关性去重，输出各阶段保留清单。"""
    out_dir = cfg.out
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics(out_dir)
    cats = factor_categories()
    metrics = metrics.with_columns(
        pl.col("factor").replace_strict(cats, default="unknown", return_dtype=pl.String)
        .alias("category"))
    logic_drop = metrics.filter(pl.col("category").is_in(list(LOGIC_DROP_CATEGORIES)))
    after_logic = metrics.filter(~pl.col("category").is_in(list(LOGIC_DROP_CATEGORIES)))
    passed = after_logic.filter(coarse_pass(cfg, after_logic))
    logger.info("逻辑剔除 %d | 粗滤保留 %d", logic_drop.height, passed.height)
    logic_cols = (["factor", "category", "ic_mean", "sharpe", "calmar"]
                  + [f"excess_{year}" for year in cfg.require_years()])
    logic_drop.select(logic_cols).write_csv(out_dir / "stage1_logic_drop.csv")
    passed.write_csv(out_dir / "stage2_passed.csv")

    candidates = passed["factor"].to_list()
    if candidates:
        corr = cross_section_correlation(cfg.panel, candidates,
                                         cfg.start_year, cfg.end_year)
        pl.DataFrame(corr, schema=candidates, orient="row").write_csv(
            out_dir / "corr_exposure.csv")
    else:
        corr = np.zeros((0, 0))
    order = passed.with_columns(pl.col("ic_mean").abs().alias("abs_ic")).sort(
        ["abs_ic", "icir"], descending=[True, True])["factor"].to_list()
    kept, dropped = [], []
    for f in order:
        if f not in candidates:
            continue
        conflicts = [g for g in kept
                     if abs(corr[candidates.index(f), candidates.index(g)]) >=
                     cfg.corr_threshold]
        if conflicts:
            dropped.append((f, ";".join(conflicts)))
        else:
            kept.append(f)
    log = pl.DataFrame({
        "factor": [x[0] for x in dropped],
        "conflict": [x[1] for x in dropped],
    }) if dropped else pl.DataFrame({"factor": [], "conflict": []})
    log.write_csv(out_dir / "stage3_corr_drop.csv")
    (out_dir / "stage3_selected.json").write_text(
        json.dumps({"threshold": cfg.corr_threshold, "selected": kept,
                    "dropped": [x[0] for x in dropped]}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    logger.info("相关性去重后保留 %d 个（剔除 %d）", len(kept), len(dropped))


def cross_section_correlation(panel: Path, factors: list[str],
                              start_year: int, end_year: int) -> np.ndarray:
    """日度截面标准化后拼接的池化相关矩阵（缺失填 0 中性值）。"""
    if not factors:
        return np.zeros((0, 0))
    k = len(factors)
    acc = np.zeros((k, k), dtype=np.float64)
    count = 0
    for year in range(start_year, end_year + 1):
        files = year_files(panel, year)
        if not files:
            continue
        cols = set(pl.scan_parquet(files).collect_schema().names())
        present = [f for f in factors if f in cols]
        if len(present) != k:
            logger.warning("year=%d 缺少因子 %s", year,
                           sorted(set(factors) - set(present)))
        if not present:
            continue
        df = pl.scan_parquet(files).select(KEY_COL + present).collect()
        if len(present) != k:
            df = df.with_columns([pl.lit(0.0).alias(f)
                                  for f in factors if f not in cols])
        std = df.with_columns([
            ((pl.col(f) - pl.col(f).mean().over("trade_date"))
             / pl.col(f).std().over("trade_date")).fill_null(0.0).fill_nan(0.0).alias(f)
            for f in factors
        ]).select(factors).to_numpy().astype(np.float64)
        acc += std.T @ std
        count += std.shape[0]
        del df, std
    corr = acc / max(count, 1)
    diag = np.sqrt(np.clip(np.diag(corr), 1e-12, None))
    corr = corr / np.outer(diag, diag)
    return np.clip(corr, -1.0, 1.0)


def evaluate_market(cfg: ScreenConfig) -> None:
    """评估 mkt_* 市场状态因子的时序信息并做时序相关去重。

    时序指标：mkt_* 与未来 10 日等权市场收益的 Pearson/Spearman 相关；
    状态分层：252 日滚动分位 >=0.8 / <=0.2 状态下未来 10 日市场收益均值差
    与 Welch t。先剔除 |t| < 1.28，再按 |corr| >= 0.70 保留 |t| 更高者。
    """
    from scipy.stats import spearmanr
    out_dir = cfg.out
    out_dir.mkdir(parents=True, exist_ok=True)
    years = panel_years(cfg.panel, cfg.start_year, cfg.end_year)
    if not years:
        raise FileNotFoundError(
            f"面板 {cfg.panel} 在 {cfg.start_year}~{cfg.end_year} 无年份文件")
    files = year_files(cfg.panel, years[0])
    mkt_cols = [c for c in pl.scan_parquet(files).collect_schema().names()
                if c.startswith(AUX_PREFIX)]
    if not mkt_cols:
        raise ValueError(f"面板 {cfg.panel} 缺少 {AUX_PREFIX}* 列")
    frames = []
    for year in years:
        yfiles = year_files(cfg.panel, year)
        frames.append(
            pl.scan_parquet(yfiles).select(["trade_date"] + mkt_cols)
            .group_by("trade_date")
            .agg([pl.col(c).first() for c in mkt_cols])
            .sort("trade_date"))
    mkt = (pl.concat(frames).sort("trade_date")
           .unique(subset=["trade_date"], keep="last").collect())
    rets = ReturnLoader(dt.date(cfg.start_year, 1, 1),
                        dt.date(cfg.end_year, 12, 31)).frame()
    bench = (rets.filter(pl.col("ret").is_not_null())
             .group_by("trade_date").agg(pl.col("ret").mean().alias("bench"))
             .sort("trade_date"))
    df = mkt.join(bench, on="trade_date", how="inner").sort("trade_date")
    b = df["bench"].to_numpy()
    n = len(b)
    fwd = np.full(n, np.nan)
    for i in range(n - 10):
        fwd[i] = np.prod(1.0 + b[i + 1: i + 11]) - 1.0
    rows = []
    for c in mkt_cols:
        pct = (df.select((pl.col(c).rolling_rank(window_size=252, min_samples=120)
                          / pl.col(c).is_not_null()
                          .rolling_sum(window_size=252, min_samples=1).cast(pl.Float64))
                         .alias("pct"))["pct"].to_numpy())
        vals = df[c].to_numpy().astype(np.float64)
        ok = np.isfinite(vals) & np.isfinite(fwd)
        if ok.sum() < 30:
            rows.append({"factor": c, "ts_pearson": np.nan, "ts_spearman": np.nan,
                         "high_mean": np.nan, "low_mean": np.nan,
                         "state_diff": np.nan, "state_t": np.nan, "n": int(ok.sum())})
            continue
        pear = float(np.corrcoef(vals[ok], fwd[ok])[0, 1])
        spear = float(spearmanr(vals[ok], fwd[ok]).statistic)
        high = ok & (pct >= 0.8)
        low = ok & (pct <= 0.2)
        if high.sum() >= 10 and low.sum() >= 10:
            hm, lm = float(fwd[high].mean()), float(fwd[low].mean())
            hv, lv = float(fwd[high].var(ddof=1)), float(fwd[low].var(ddof=1))
            se = np.sqrt(hv / high.sum() + lv / low.sum())
            tval = (hm - lm) / se if se > 0 else np.nan
        else:
            hm = lm = tval = np.nan
        rows.append({"factor": c, "ts_pearson": pear, "ts_spearman": spear,
                     "high_mean": hm, "low_mean": lm,
                     "state_diff": (hm - lm) if np.isfinite(hm) else np.nan,
                     "state_t": tval, "n": int(ok.sum())})
    metrics = pl.DataFrame(rows).with_columns(
        pl.col("state_t").abs().alias("abs_t")).sort("abs_t", descending=True)
    metrics.write_csv(out_dir / "mkt_metrics.csv")
    corr = df.select(mkt_cols).to_pandas().corr().fillna(0.0).to_numpy()
    kept, dropped = [], []
    for f, abs_t in metrics.select(["factor", "abs_t"]).iter_rows():
        if not np.isfinite(abs_t) or abs_t < cfg.min_state_t:
            dropped.append({"factor": f, "conflict": f"|state_t|<{cfg.min_state_t}"})
            continue
        i = mkt_cols.index(f)
        conflict = [g for g in kept
                    if abs(corr[i, mkt_cols.index(g)]) >= cfg.mkt_corr_threshold]
        if conflict:
            dropped.append({"factor": f, "conflict": ";".join(conflict)})
        else:
            kept.append(f)
    (out_dir / "stage_mkt_selected.json").write_text(
        json.dumps({"threshold": cfg.mkt_corr_threshold,
                    "min_abs_t": cfg.min_state_t, "selected": kept,
                    "dropped": [d["factor"] for d in dropped]},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    drop_frame = (pl.DataFrame(dropped) if dropped
                  else pl.DataFrame({"factor": [], "conflict": []}))
    drop_frame.write_csv(out_dir / "stage_mkt_drop.csv")
    logger.info("mkt_* %d 个 | 显著且去重后保留 %d 个: %s",
                len(mkt_cols), len(kept), kept)


def orthogonalize(cfg: ScreenConfig) -> None:
    """每日截面 Löwdin 对称正交化：X_orth = Z (Z'Z / N)^(-1/2)。

    Z 为当日截面标准化后的因子矩阵（缺失填 0；零方差列置 0）。输出正交
    面板到 ``cfg.orth_panel``，变换矩阵保存到 ``cfg.out/lowdin_mats.npz``。
    """
    out_dir = cfg.out
    out_dir.mkdir(parents=True, exist_ok=True)
    start_year, end_year = cfg.orth_range()
    stage = json.loads((out_dir / "stage3_selected.json").read_text(encoding="utf-8"))
    selected = stage["selected"]
    if not selected:
        raise ValueError("stage3_selected.json 没有保留因子")
    logger.info("正交化因子 %d 个 | 年份 %d~%d → %s", len(selected),
                start_year, end_year, cfg.orth_panel)
    dates: list = []
    mats: list[np.ndarray] = []
    for year in range(start_year, end_year + 1):
        files = year_files(cfg.panel, year)
        if not files:
            logger.warning("面板缺少 year=%d，跳过正交化", year)
            continue
        columns = pl.scan_parquet(files).collect_schema().names()
        missing = [c for c in selected if c not in columns]
        if missing:
            raise ValueError(f"面板 {year} 缺少选中因子 {missing}")
        df = pl.scan_parquet(files).select(KEY_COL + selected).collect()
        parts = []
        for day in df.partition_by("trade_date", maintain_order=True):
            values = day.select(selected).to_numpy().astype(np.float64)
            mean = np.nanmean(values, axis=0)
            std = np.nanstd(values, axis=0)
            active = np.isfinite(std) & (std > 1e-12)
            z = np.zeros_like(values)
            z[:, active] = (values[:, active] - mean[active]) / std[active]
            z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
            cov = (z.T @ z) / max(z.shape[0], 1)
            cov = (cov + cov.T) / 2.0
            evals, evecs = np.linalg.eigh(cov)
            evals = np.maximum(evals, 1e-8)
            mat = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
            orth = z @ mat
            frame = day.select(KEY_COL).with_columns([
                pl.Series(name, orth[:, i].astype(np.float32))
                for i, name in enumerate(selected)])
            parts.append(frame)
            dates.append(day["trade_date"][0])
            mats.append(mat.astype(np.float32))
        if not parts:
            continue
        out = pl.concat(parts).sort(["trade_date", "stock_code"])
        dst = cfg.orth_panel / f"year={year}" / f"{year}.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".parquet.tmp")
        out.write_parquet(tmp, compression="zstd", compression_level=5)
        tmp.replace(dst)
        logger.info("year=%d 正交化完成 %d 日", year, len(parts))
        del df, parts
    if not mats:
        raise ValueError("没有可正交化的数据")
    np.savez_compressed(out_dir / "lowdin_mats.npz",
                        dates=np.array(dates), mats=np.stack(mats))
    logger.info("写出变换矩阵 %s | %d 日 × %d×%d", out_dir / "lowdin_mats.npz",
                len(dates), len(selected), len(selected))


def load_year_split(orth_panel: Path, clean_panel: Path, tgt: pl.DataFrame,
                    selected: list[str], mkt_cols: list[str], year: int) -> pl.DataFrame:
    """读取某年正交化因子（拼接 mkt_* 状态列）并与目标列内连接。"""
    files = year_files(orth_panel, year)
    if not files:
        raise FileNotFoundError(f"正交面板缺少 year={year}: {orth_panel}")
    columns = set(pl.scan_parquet(files).collect_schema().names())
    missing = [c for c in selected if c not in columns]
    if missing:
        raise ValueError(f"正交面板 {year} 缺少因子列 {missing}")
    part = pl.scan_parquet(files).select(KEY_COL + selected).collect()
    if mkt_cols:
        clean_files = year_files(clean_panel, year)
        if not clean_files:
            raise FileNotFoundError(f"clean panel 缺少 year={year}: {clean_panel}")
        mkt = (pl.scan_parquet(clean_files).select(KEY_COL + mkt_cols).collect())
        part = part.join(mkt, on=KEY_COL, how="left")
    return part.join(tgt.filter(pl.col("trade_date").dt.year() == year),
                     on=KEY_COL, how="inner")


def rfe(cfg: ScreenConfig) -> None:
    """LightGBM 递归特征消除（正交化横截面因子 + 筛选后的 mkt_* 状态列）。"""
    import lightgbm as lgb
    out_dir = cfg.out
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = json.loads(
        (out_dir / "stage3_selected.json").read_text(encoding="utf-8"))["selected"]
    if not selected:
        raise ValueError("stage3_selected.json 没有保留因子")
    mkt_path = out_dir / "stage_mkt_selected.json"
    mkt_selected = (json.loads(mkt_path.read_text(encoding="utf-8"))["selected"]
                    if mkt_path.exists() else [])
    features_all = selected + mkt_selected
    train_years, valid_year = cfg.rfe_window()
    target_col = cfg.rfe_target()
    logger.info("RFE 初始特征 %d（横截面 %d + mkt %d）| 训练 %d~%d | 验证 %d",
                len(features_all), len(selected), len(mkt_selected),
                train_years[0], train_years[1], valid_year)
    schema = pl.scan_parquet(cfg.target).collect_schema().names()
    if target_col not in schema:
        raise ValueError(f"目标面板 {cfg.target} 缺少目标列 {target_col}")
    tgt = (pl.scan_parquet(cfg.target)
           .select(KEY_COL + [pl.col(target_col).alias("__y")])
           .filter(pl.col("trade_date").dt.year().is_between(train_years[0], valid_year))
           .collect().filter(pl.col("__y").is_not_null()))
    train = pl.concat([load_year_split(cfg.orth_panel, cfg.panel, tgt, selected,
                                       mkt_selected, y)
                       for y in range(train_years[0], train_years[1] + 1)])
    valid = load_year_split(cfg.orth_panel, cfg.panel, tgt, selected,
                            mkt_selected, valid_year)
    if train.is_empty() or valid.is_empty():
        raise ValueError("RFE 训练或验证样本为空")
    logger.info("训练 %d 行 | 验证 %d 行", train.height, valid.height)
    x_train = train.select(features_all).to_numpy().astype(np.float32)
    y_train = train["__y"].to_numpy().astype(np.float32)
    x_valid = valid.select(features_all).to_numpy().astype(np.float32)
    y_valid = valid["__y"].to_numpy().astype(np.float32)
    valid_dates = valid["trade_date"]

    params = {
        "objective": "regression", "metric": "l2", "learning_rate": 0.05,
        "num_leaves": 31, "min_data_in_leaf": 500, "feature_fraction": 0.8,
        "bagging_fraction": 0.8, "bagging_freq": 1, "verbosity": -1,
        "num_threads": 8, "seed": 42,
    }
    features = list(features_all)
    history = []
    best = {"val_ic": -np.inf, "features": list(features), "step": 0}
    step = 0
    while True:
        idx = [features_all.index(f) for f in features]
        dtrain = lgb.Dataset(x_train[:, idx], label=y_train)
        booster = lgb.train(params, dtrain, num_boost_round=cfg.rfe_rounds)
        pred = booster.predict(x_valid[:, idx])
        frame = pl.DataFrame({"trade_date": valid_dates, "score": pred,
                              "__y": y_valid})
        ic = float(daily_rank_ic(frame, pred_col="score",
                                 target_col="__y",
                                 date_col="trade_date").mean())
        gains = np.asarray(booster.feature_importance("gain"), dtype=np.float64)
        history.append({"step": step, "n_features": len(features), "val_ic": ic})
        logger.info("step=%d n=%d val_ic=%.4f", step, len(features), ic)
        if ic > best["val_ic"]:
            best = {"val_ic": ic, "features": list(features), "step": step}
        if len(features) <= cfg.rfe_min_features:
            break
        n_remove = max(1, int(round(len(features) * cfg.rfe_step_frac)))
        order = np.argsort(gains)
        weak = {features[i] for i in order[:n_remove]}
        features = [f for f in features if f not in weak]
        step += 1
        del booster, dtrain
    pl.DataFrame(history).write_csv(out_dir / "rfe_curve.csv")
    best_features = best["features"]
    final = {"selected": best_features, "val_ic": best["val_ic"],
             "n_features": len(best_features), "step": best["step"],
             "cross_section": [f for f in best_features
                               if not f.startswith(AUX_PREFIX)],
             "market_state": [f for f in best_features
                              if f.startswith(AUX_PREFIX)],
             "train_years": list(train_years), "valid_year": valid_year}
    (out_dir / "final_factors.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info("RFE 最优 step=%d n=%d val_ic=%.4f -> %s", best["step"],
                len(best_features), best["val_ic"], out_dir / "final_factors.json")


def export_drop(cfg: ScreenConfig) -> None:
    """把最终特征清单之外的因子写成训练用 drop JSON（同 s1.json 格式）。"""
    final = json.loads(
        (cfg.out / "final_factors.json").read_text(encoding="utf-8"))
    selected = set(final["selected"])
    names = panel_columns(cfg.panel)
    drop = sorted(c for c in names if c not in selected and c not in AUX_COLS)
    cfg.drop_json.parent.mkdir(parents=True, exist_ok=True)
    cfg.drop_json.write_text(json.dumps({"drop": drop}, ensure_ascii=False, indent=4),
                             encoding="utf-8")
    logger.info("drop JSON %d 个因子 | 保留 %d 列 → %s", len(drop),
                len(names) - len(drop), cfg.drop_json)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """注册所有子命令共享的参数；缺省值由 ScreenConfig 提供。"""
    parser.add_argument("--panel", type=Path, default=argparse.SUPPRESS,
                        help=f"因子面板目录（默认 {CLEAN_PANEL}）")
    parser.add_argument("--target", type=Path, default=argparse.SUPPRESS,
                        help=f"标签 parquet（默认 {DEFAULT_TARGET}）")
    parser.add_argument("--out", type=Path, default=argparse.SUPPRESS,
                        help=f"输出目录（默认 {DEFAULT_OUT}）")
    parser.add_argument("--orth-panel", type=Path, default=argparse.SUPPRESS,
                        help=f"正交面板读写目录（默认 {ORTH_PANEL}）")
    parser.add_argument("--drop-json", type=Path, default=argparse.SUPPRESS,
                        help=f"drop JSON 输出路径（默认 {DEFAULT_DROP_JSON}）")
    parser.add_argument("--start-year", type=int, default=argparse.SUPPRESS,
                        help="评估起始年（默认 2014）")
    parser.add_argument("--end-year", type=int, default=argparse.SUPPRESS,
                        help="筛选截止年（默认 2024，2025 起留作样本外）")
    parser.add_argument("--batch-cols", type=int, default=argparse.SUPPRESS,
                        help="evaluate 每批因子列数（默认 20）")
    parser.add_argument("--min-stocks", type=int, default=argparse.SUPPRESS,
                        help="单日截面最少股票数（默认 300）")
    parser.add_argument("--factor-limit", type=int, default=argparse.SUPPRESS,
                        help="只评估前 N 个因子（试算；0=全部）")
    parser.add_argument("--hold-days", type=int, choices=list(HOLD_DAYS),
                        default=argparse.SUPPRESS,
                        help="标签期限（默认 10）")
    parser.add_argument("--min-abs-ic", type=float, default=argparse.SUPPRESS,
                        help=f"粗滤 |IC| 下限（默认 {MIN_ABS_IC}）")
    parser.add_argument("--min-sharpe", type=float, default=argparse.SUPPRESS,
                        help=f"粗滤多头夏普下限（默认 {MIN_SHARPE}）")
    parser.add_argument("--min-calmar", type=float, default=argparse.SUPPRESS,
                        help=f"粗滤多头 Calmar 下限（默认 {MIN_CALMAR}）")
    parser.add_argument("--min-excess-t", type=float, default=argparse.SUPPRESS,
                        help=f"粗滤 HAC t 下限（默认 {MIN_EXCESS_T}）")
    parser.add_argument("--corr-threshold", type=float, default=argparse.SUPPRESS,
                        help=f"截面相关去重阈值（默认 {CORR_THRESHOLD}）")
    parser.add_argument("--mkt-corr-threshold", type=float, default=argparse.SUPPRESS,
                        help=f"mkt 时序相关去重阈值（默认 {MKT_CORR_THRESHOLD}）")
    parser.add_argument("--min-state-t", type=float, default=argparse.SUPPRESS,
                        help=f"mkt 状态分层 |t| 下限（默认 {MIN_STATE_T}）")
    parser.add_argument("--orth-start-year", type=int, default=argparse.SUPPRESS,
                        help="正交化起始年（默认跟随 --start-year）")
    parser.add_argument("--orth-end-year", type=int, default=argparse.SUPPRESS,
                        help="正交化截止年（默认跟随 --end-year）")
    parser.add_argument("--rfe-train-start-year", type=int, default=argparse.SUPPRESS,
                        help="RFE 训练起始年（默认最近 5 年训练窗口起始）")
    parser.add_argument("--rfe-train-end-year", type=int, default=argparse.SUPPRESS,
                        help="RFE 训练结束年（默认 end_year-1）")
    parser.add_argument("--rfe-valid-year", type=int, default=argparse.SUPPRESS,
                        help="RFE 验证年（默认 end_year）")
    parser.add_argument("--rfe-target-col", type=str, default=argparse.SUPPRESS,
                        help="RFE 目标列（默认 gaussian_rank{hold_days}）")
    parser.add_argument("--rfe-rounds", type=int, default=argparse.SUPPRESS,
                        help="RFE 每步 LightGBM 轮数（默认 200）")
    parser.add_argument("--rfe-min-features", type=int, default=argparse.SUPPRESS,
                        help="RFE 最少保留特征数（默认 10）")
    parser.add_argument("--rfe-step-frac", type=float, default=argparse.SUPPRESS,
                        help="RFE 每步剔除比例（默认 0.10）")


def build_parser() -> argparse.ArgumentParser:
    """构造支持子命令且通用参数前后皆可的 CLI 解析器。"""
    common = argparse.ArgumentParser(add_help=False)
    add_arguments(common)
    parser = argparse.ArgumentParser(description="因子筛选与冗余剔除 pipeline",
                                     parents=[common])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("evaluate", parents=[common], help="全因子日度评估")
    sub.add_parser("summarize", parents=[common], help="重建因子指标表")
    sub.add_parser("select", parents=[common], help="逻辑/粗滤/相关去重")
    sub.add_parser("market", parents=[common], help="mkt_* 时序评估与去重")
    sub.add_parser("orthogonalize", parents=[common], help="Lowdin 对称正交化")
    sub.add_parser("rfe", parents=[common], help="LightGBM 递归特征消除")
    sub.add_parser("export", parents=[common], help="导出 drop JSON")
    sub.add_parser("all", parents=[common], help="顺序执行完整 pipeline")
    return parser


def build_config(args: argparse.Namespace) -> ScreenConfig:
    """从 CLI 参数构造并校验 ScreenConfig；未提供项使用默认值。"""
    defaults = ScreenConfig()
    values = {}
    for field in fields(defaults):
        values[field.name] = (getattr(args, field.name)
                              if hasattr(args, field.name)
                              else getattr(defaults, field.name))
    cfg = ScreenConfig(**values)
    cfg.validate()
    return cfg


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        force=True)
    args = build_parser().parse_args(argv)
    cfg = build_config(args)
    if args.command == "evaluate":
        evaluate(cfg)
    elif args.command == "summarize":
        summarize_only(cfg.out, cfg)
    elif args.command == "select":
        select(cfg)
    elif args.command == "market":
        evaluate_market(cfg)
    elif args.command == "orthogonalize":
        orthogonalize(cfg)
    elif args.command == "rfe":
        rfe(cfg)
    elif args.command == "export":
        export_drop(cfg)
    else:
        evaluate(cfg)
        select(cfg)
        evaluate_market(cfg)
        orthogonalize(cfg)
        rfe(cfg)
        export_drop(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
