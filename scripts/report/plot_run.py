"""
按 run 目录生成回测与训练的全部图示。

输出：净值与回撤、行业构成、IC/ICIR/IR、因子漂移、仓位与市场状态、IC 期限结构、
十分组收益与分组热力图、score 分布与自相关、市场状态切片、Barra 暴露与归因、
滚动夏普与月度收益、换手与成本、流动性分位、各期 IC 与 gain，以及清仓轮换。

用法：
  e:/code/venv/Scripts/python.exe scripts/report/plot_run.py --run runs/lgb_20261103
  e:/code/venv/Scripts/python.exe scripts/report/plot_run.py --run runs/lgb_20261103 \
      --start 2020-01-01 --end 2026-11-02 --target-col ret_10 --rot-days 10
  e:/code/venv/Scripts/python.exe scripts/report/plot_run.py --run runs/lgb_20261103 \
      --skip industry,drift,rotation
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import polars as pl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common.paths import ORIGIN_DB, STATUS_DB, SW_INDUSTRY  # noqa: E402
from scripts.common.universe import mainboard_sql  # noqa: E402
from scripts.common.windows import HOLD_DAYS  # noqa: E402
from scripts.portfolio.backtest import (COST_RATE, Backtester,  # noqa: E402
                                        BufferScheme, ReturnLoader,
                                        build_market)
from utils import metric, plots  # noqa: E402

FIGURES = ("returns", "industry", "ic", "drift", "position", "decay", "rotation",
           "decile", "decile_heat", "decile_spread", "ic_regime", "autocorr",
           "exposure", "attribution", "rolling", "monthly", "turnover",
           "cost", "liquidity", "period_ic", "gain")
HORIZONS = HOLD_DAYS
BARRA_LOOKBACK = 900

logger = logging.getLogger("plot_run")


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------


def load_predictions(path: Path, start: dt.date, end: dt.date) -> pl.DataFrame:
    """读取 run 的样本外预测，裁剪到 [start, end]。"""
    preds = pl.read_parquet(path).select(["trade_date", "stock_code", "score"])
    return preds.filter(pl.col("trade_date").is_between(start, end))


def load_market(preds: pl.DataFrame, start: dt.date, end: dt.date):
    """构建回测用的 Market 与行情表。"""
    rets = ReturnLoader(start, end, status_db=STATUS_DB).frame()
    return build_market(preds, rets), rets


def load_target(path: Path, start: dt.date, end: dt.date,
                horizons=HORIZONS, target_col: str | None = None) -> pl.DataFrame:
    """读取标签面板，只保留回测区间与所需收益列。"""
    cols = ["trade_date", "stock_code"] + [f"ret_{h}" for h in horizons]
    if target_col and target_col not in cols:
        cols.append(target_col)
    schema = pl.scan_parquet(path).collect_schema().names()
    keep = [c for c in cols if c in schema]
    return (pl.scan_parquet(path).select(keep)
            .filter(pl.col("trade_date").is_between(start, end)).collect())

def load_industry_changes(db: Path) -> pl.DataFrame:
    """个股申万行业变更时点，用于把持仓映射到行业代码。"""
    sw_path = SW_INDUSTRY.as_posix().replace("'", "''")
    con = duckdb.connect(str(db), read_only=True)
    try:
        return con.execute(f"""
            WITH t AS (
                SELECT stock_code, CAST(date AS DATE) AS trade_date, sw_lvl1_code,
                       lag(sw_lvl1_code) OVER (PARTITION BY stock_code ORDER BY date) AS prev
                FROM read_parquet('{sw_path}') WHERE sw_lvl1_code IS NOT NULL)
            SELECT stock_code, trade_date, sw_lvl1_code AS industry_code FROM t
            WHERE prev IS NULL OR prev <> sw_lvl1_code
            ORDER BY stock_code, trade_date
        """).pl()
    finally:
        con.close()


def load_amount(start: dt.date, end: dt.date, db: Path = ORIGIN_DB) -> pl.DataFrame:
    """读取成交额，用于计算持仓的流动性分位。"""
    con = duckdb.connect(str(db), read_only=True)
    try:
        return con.execute(
            "SELECT stock_code, CAST(date AS DATE) AS trade_date, amount"
            " FROM stock_daily WHERE date BETWEEN ? AND ? AND " + mainboard_sql(),
            [start, end]).pl()
    finally:
        con.close()


def load_barra_model(start: dt.date, end: dt.date,
                     lookback_days: int = BARRA_LOOKBACK):
    """构建回测区间的 Barra 风险模型。"""
    from scripts.portfolio.barra_model import BarraRiskModel, MarketPanel, load_panel

    frame = load_panel(start - dt.timedelta(days=lookback_days), end)
    panel = MarketPanel(frame, start)
    model = BarraRiskModel(panel)
    model.load()
    model.build()
    logger.info("Barra 面板 %d 只 × %d 日", len(panel.codes), len(model.rows))
    return model


def target_horizon(column: str) -> int:
    """``ret_10`` → 10。"""
    digits = "".join(ch for ch in column if ch.isdigit())
    return int(digits) if digits else 10


def target_label(column: str) -> str:
    """``ret_10`` → ``10 日``。"""
    return f"{target_horizon(column)} 日"


# ---------------------------------------------------------------------------
# 策略
# ---------------------------------------------------------------------------


def backtest(market, scheme, *, trend_window: int, trend_low: float,
             trend_exit: float | None, start: dt.date, end: dt.date,
             risk_model=None, alpha_score: np.ndarray | None = None) -> pl.DataFrame:
    """按给定调仓规则和趋势叠加回测组合日收益。"""
    return Backtester(market, scheme, trend_window=trend_window, trend_low=trend_low,
                      trend_exit=trend_exit, risk_model=risk_model,
                      alpha_score=alpha_score).run(start, end)


def collect_holdings(market, scheme, risk_model=None,
                     alpha_score: np.ndarray | None = None) -> pl.DataFrame:
    """逐日执行调仓规则，返回 (trade_date, stock_code, weight)。"""
    history = getattr(scheme, "history", None)
    if history:
        rows = [(date, market.codes[i], float(weights[i]))
                for date, weights in history
                for i in np.flatnonzero(weights > 0)]
        return pl.DataFrame(rows, schema=["trade_date", "stock_code", "weight"],
                            orient="row")
    scheme.reset()
    rows = []
    for k in range(len(market.dates)):
        scheme.step(k)
        weights = scheme.weights
        if risk_model is not None and weights.any():
            alpha = alpha_score[k] if alpha_score is not None else None
            weights = risk_model.reweight(k, weights, alpha)
        for i in np.flatnonzero(weights > 0):
            rows.append((market.dates[k], market.codes[i], float(weights[i])))
    return pl.DataFrame(rows, schema=["trade_date", "stock_code", "weight"],
                        orient="row")


def rotation(market, top_k: int, days: int, cost_rate: float = COST_RATE,
             start: dt.date | None = None) -> pd.DataFrame:
    """固定持有期清仓轮换：每 days 个交易日全部卖出并按当日评分重建组合。

    Args:
        market: ``build_market`` 的输出
        top_k: 每期持仓数
        days: 持有交易日数
        cost_rate: 单边费率，换手按 ``turnover * cost_rate * 2`` 计成本
        start: 起始日（含），为空则从第一个交易日开始

    Returns:
        含 ``date`` / ``gross`` / ``net`` / ``turnover`` / ``bench`` 的每期收益表
    """
    scheme = BufferScheme(market, top_k)
    dates = market.dates
    begin = dates.index(start) if start in dates else 0
    rows, k, prev = [], begin, None
    while k + days < len(dates):
        held = scheme.pick(k, top_k)
        if held:
            daily, bench = [], []
            for j in range(k + 1, k + 1 + days):
                r = market.ret[j][held]
                ok = np.isfinite(r)
                daily.append(float(np.nanmean(r)) if ok.mean() >= 0.9 else np.nan)
                bench.append(float(market.bench[j]) if market.bench is not None
                             else float(np.nanmean(market.ret[j])))
            if np.isfinite(daily).all():
                gross = float(np.prod(1.0 + np.asarray(daily)) - 1.0)
                turn = 1.0 if prev is None else 0.5 * len(set(held) ^ set(prev)) / top_k
                rows.append({"date": dates[k], "gross": gross, "turnover": turn,
                             "net": gross - turn * cost_rate * 2,
                             "bench": float(np.prod(1.0 + np.asarray(bench)) - 1.0),
                             "n": len(held)})
                prev = held
        k += days
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 各图
# ---------------------------------------------------------------------------

def draw_returns(frame: pl.DataFrame, out: Path, **kw) -> Path:
    fig = plots.plot_returns(frame, title=kw.get("title", "回测净值"))
    return _save(fig, out / "01_returns.png")


def draw_position(frame: pl.DataFrame, out: Path, **kw) -> Path:
    fig = plots.plot_position(frame, window=kw.get("window", 20),
                              trend_exit=kw.get("trend_exit", -0.02))
    return _save(fig, out / "05_position.png")


def draw_industry(holdings: pl.DataFrame, db: Path, out: Path) -> Path:
    hold = holdings.with_columns(
        pl.col("trade_date").cast(pl.Date)).sort("trade_date")
    changes = load_industry_changes(db)
    ind = hold.join_asof(changes, on="trade_date", by=["stock_code"],
                         strategy="backward").to_pandas()
    ind["industry"] = ind["industry_code"].fillna("未知")
    weights = metric.industry_weights(ind, freq="Q", weight_col="weight")
    fig = plots.plot_industry_bars(weights, names=metric.load_industry_names())
    return _save(fig, out / "02_industry.png")


def draw_ic(ic: pd.Series, frame: pl.DataFrame, out: Path) -> Path:
    excess = pd.Series(frame["net_excess"].to_numpy(),
                       index=pd.to_datetime(frame["trade_date"].to_list()))
    return _save(plots.plot_ic(ic, excess), out / "03_ic.png")


def draw_decay(preds: pl.DataFrame, target: pl.DataFrame, out: Path,
               fmt: str = "ret_{}") -> Path:
    decay = metric.ic_decay_ci(preds.to_pandas(), target.to_pandas(),
                               list(HORIZONS), target_fmt=fmt)
    return _save(plots.plot_ic_decay(decay), out / "06_ic_decay.png")


def draw_drift(importance: pd.DataFrame, out: Path) -> Path:
    return _save(plots.plot_factor_drift(metric.factor_ranks(importance, top=20)),
                 out / "04_factor_drift.png")


def draw_decile(deciles: pd.DataFrame, out: Path, label: str) -> Path:
    fig = plots.plot_decile_returns(deciles, target_label=label)
    return _save(fig, out / "08_decile_returns.png")


def draw_decile_heatmap(deciles: pd.DataFrame, out: Path) -> Path:
    return _save(plots.plot_decile_heatmap(deciles), out / "09_decile_heatmap.png")


def draw_decile_spread(deciles: pd.DataFrame, out: Path, label: str) -> Path:
    return _save(plots.plot_decile_spread(deciles, target_label=label),
                 out / "10_decile_spread.png")


def draw_ic_regime(summary: pd.DataFrame, out: Path) -> Path:
    return _save(plots.plot_ic_regime(summary), out / "11_ic_regime.png")


def draw_score_autocorr(autocorr: pd.DataFrame, out: Path) -> Path:
    return _save(plots.plot_score_autocorr(autocorr), out / "12_score_autocorr.png")


def draw_style_exposure(exposure: pd.DataFrame, out: Path) -> Path:
    return _save(plots.plot_style_exposure(exposure), out / "13_style_exposure.png")


def draw_attribution(attribution: pd.DataFrame, out: Path) -> Path:
    return _save(plots.plot_attribution(attribution), out / "14_attribution.png")


def draw_rolling(frame: pl.DataFrame, out: Path) -> Path:
    return _save(plots.plot_rolling(frame), out / "15_rolling.png")


def draw_monthly(frame: pl.DataFrame, out: Path) -> Path:
    return _save(plots.plot_monthly_heatmap(metric.monthly_returns(frame)),
                 out / "16_monthly.png")


def draw_turnover(frame: pl.DataFrame, out: Path) -> Path:
    return _save(plots.plot_turnover_cost(frame), out / "17_turnover_cost.png")


def draw_cost(frame: pl.DataFrame, out: Path) -> Path:
    curve = metric.cost_sensitivity(frame)
    return _save(plots.plot_cost_sensitivity(curve, current_bp=COST_RATE * 1e4),
                 out / "18_cost_sensitivity.png")


def draw_liquidity(holdings: pl.DataFrame, amount: pl.DataFrame, out: Path) -> Path:
    data = metric.liquidity_percentile(holdings, amount)
    return _save(plots.plot_liquidity(data), out / "19_liquidity.png")


def draw_period_ic(results: Path, out: Path) -> Path:
    return _save(plots.plot_period_ic(metric.period_ic(results)),
                 out / "20_period_ic.png")


def draw_gain(importance: pd.DataFrame, out: Path) -> Path:
    return _save(plots.plot_gain_level(metric.gain_level(importance)),
                 out / "21_gain_level.png")


def draw_rotation(market, frame: pl.DataFrame, top_k: int, days: int,
                  start: dt.date, out: Path) -> tuple[Path, pd.DataFrame]:
    rot = rotation(market, top_k, days, start=start)
    growth = (1.0 + frame["net"].to_numpy()).cumprod()
    cum = dict(zip(frame["trade_date"].to_list(), growth))
    marks = [cum[pd.Timestamp(d).date()] for d in rot["date"]] + [float(growth[-1])]
    rot["ref"] = np.diff(marks) / marks[:-1]
    fig = plots.plot_period_returns(
        rot, bars="gross", curves=("gross", "net", "ref", "bench"),
        labels={"gross": f"{days} 日轮换·毛", "net": f"{days} 日轮换·净",
                "ref": "缓冲调仓·净", "bench": "等权市场"},
        colors={"ref": plots.THEME.color(2), "bench": plots.THEME.muted},
        title=f"{days} 日清仓轮换：每期收益与累计复利收益")
    return _save(fig, out / "07_rotation.png"), rot

def _save(fig, path: Path) -> Path:
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 编排
# ---------------------------------------------------------------------------


def render(args: argparse.Namespace, scheme=None, market=None, risk_model=None,
           alpha_score: np.ndarray | None = None) -> list[Path]:
    """按参数生成所选图示，返回写出的文件路径。

    ``scheme`` 为空时构造 ``BufferScheme(market, args.top_k)``；传入自定义
    规则时须同时传入其绑定的 ``market``，``risk_model`` / ``alpha_score``
    原样交给回测。
    """
    run = Path(args.run)
    out = Path(args.out) if args.out else run / "plots"
    out.mkdir(parents=True, exist_ok=True)
    skip = set(args.skip.split(",")) if args.skip else set()

    preds = load_predictions(run / "predictions.parquet", args.start, args.end)
    if preds.is_empty():
        raise ValueError(f"{run} 在 {args.start} ~ {args.end} 无预测")

    written = []
    if scheme is None:
        market, _ = load_market(preds, args.start, args.end)
        scheme = BufferScheme(market, args.top_k)
    elif market is None:
        raise ValueError("传入 scheme 时必须同时传入 market")
    frame = backtest(market, scheme, trend_window=args.trend_window,
                     trend_low=args.trend_low, trend_exit=args.trend_exit,
                     start=args.start, end=args.end,
                     risk_model=risk_model, alpha_score=alpha_score)
    total_net = float(np.prod(1.0 + frame["net"].to_numpy()) - 1.0)
    logger.info("回测 %d 日 × %d 只，净收益年化 %.1f%%", frame.height,
                len(market.codes), _annual(total_net, frame.height))

    need_target = {"ic", "decay", "ic_regime",
                   "decile", "decile_heat", "decile_spread"} - skip
    target = (load_target(Path(args.target), args.start, args.end,
                          target_col=args.target_col)
              if need_target else None)

    ic = None
    if {"ic", "ic_regime"} - skip:
        merged = preds.join(target, on=["trade_date", "stock_code"],
                            how="left").to_pandas()
        ic = metric.daily_rank_ic(merged.dropna(subset=["score", args.target_col]),
                                  score_col="score", target_col=args.target_col)

    holdings = None
    if {"industry", "exposure", "attribution", "liquidity"} - skip:
        holdings = collect_holdings(market, scheme, risk_model, alpha_score)

    if "returns" not in skip:
        written.append(draw_returns(frame, out,
                                    title=f"回测净值 {args.start}~{args.end}"))
    if "position" not in skip:
        written.append(draw_position(frame, out, trend_exit=args.trend_exit))
    if "industry" not in skip:
        written.append(draw_industry(holdings, ORIGIN_DB, out))

    if "ic" not in skip:
        written.append(draw_ic(ic, frame, out))
        logger.info("IC %d 日，均值 %.4f，胜率 %.1f%%",
                    len(ic), ic.mean(), (ic > 0).mean() * 100)
    if "decay" not in skip:
        written.append(draw_decay(preds, target, out, args.decay_fmt))

    if {"decile", "decile_heat", "decile_spread"} - skip:
        days = target_horizon(args.target_col)
        label = target_label(args.target_col)
        deciles = metric.prediction_decile_returns(
            preds, target, days=days, target_col=args.target_col)
        if "decile" not in skip:
            written.append(draw_decile(deciles, out, label))
        if "decile_heat" not in skip:
            written.append(draw_decile_heatmap(deciles, out))
        if "decile_spread" not in skip:
            written.append(draw_decile_spread(deciles, out, label))
    if "ic_regime" not in skip:
        regime = metric.market_regime(frame)
        written.append(draw_ic_regime(metric.ic_by_regime(ic, regime), out))
    if "autocorr" not in skip:
        written.append(draw_score_autocorr(metric.score_autocorr(preds), out))

    if {"exposure", "attribution"} - skip:
        model = load_barra_model(args.start, args.end)
        if "exposure" not in skip:
            written.append(draw_style_exposure(
                metric.portfolio_exposure(model, holdings), out))
        if "attribution" not in skip:
            written.append(draw_attribution(
                metric.factor_attribution(model, holdings), out))

    if "rolling" not in skip:
        written.append(draw_rolling(frame, out))
    if "monthly" not in skip:
        written.append(draw_monthly(frame, out))
    if "turnover" not in skip:
        written.append(draw_turnover(frame, out))
    if "cost" not in skip:
        written.append(draw_cost(frame, out))
    if "liquidity" not in skip:
        written.append(draw_liquidity(holdings, load_amount(args.start, args.end),
                                      out))

    if {"drift", "gain"} - skip and (run / "models").exists():
        importance = metric.load_factor_importance(run / "models")
        if "drift" not in skip:
            written.append(draw_drift(importance, out))
        if "gain" not in skip:
            written.append(draw_gain(importance, out))

    if "period_ic" not in skip and (run / "results.json").exists():
        written.append(draw_period_ic(run / "results.json", out))

    if "rotation" not in skip:
        path, rot = draw_rotation(market, frame, args.top_k, args.rot_days,
                                  args.start, out)
        written.append(path)
        logger.info("%d 日轮换 %d 期，毛年化 %.1f%%，净年化 %.1f%%，期均换手 %.0f%%",
                    args.rot_days, len(rot),
                    _annual(float(np.prod(1.0 + rot["gross"]) - 1.0),
                            len(rot) * args.rot_days),
                    _annual(float(np.prod(1.0 + rot["net"]) - 1.0),
                            len(rot) * args.rot_days),
                    rot["turnover"].mean() * 100)
        rot.to_parquet(out / "rotation_periods.parquet")

    return written


def _annual(total: float, days: int) -> float:
    """累计简单收益 → 年化复合收益（%）。"""
    return ((1.0 + total) ** (252 / max(days, 1)) - 1) * 100


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="按 run 目录生成回测与训练图示")
    ap.add_argument("--run", type=Path, required=True, help="run 目录，含 predictions.parquet 与 models/")
    ap.add_argument("--out", type=Path, default=None, help="输出目录（默认 <run>/plots）")
    ap.add_argument("--target", type=Path, default=ROOT / "data/target_y_neutralized.parquet",
                    help="标签面板（默认 data/target_y_neutralized.parquet）")
    ap.add_argument("--target-col", default="ret_10", help="IC 使用的收益列（默认 ret_10）")
    ap.add_argument("--decay-fmt", default="ret_{}", help="IC 期限结构的列名模板")
    ap.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2020, 1, 1))
    ap.add_argument("--end", type=dt.date.fromisoformat, default=dt.date.today())
    ap.add_argument("--top-k", type=int, default=50,
                    help="默认缓冲调仓与轮换基准的持仓数（默认 50）")
    ap.add_argument("--trend-window", type=int, default=20, help="趋势约束回看天数")
    ap.add_argument("--trend-low", type=float, default=0.5, help="趋势触发后的仓位")
    ap.add_argument("--trend-exit", type=float, default=-0.02, help="趋势退出阈值")
    ap.add_argument("--rot-days", type=int, default=10, help="清仓轮换的持有期（交易日）")
    ap.add_argument("--skip", default="", help=f"跳过的图，逗号分隔：{','.join(FIGURES)}")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)
    for path in render(args):
        logger.info("写入 %s", path)
    return 0

if __name__ == "__main__":
    sys.exit(main())
