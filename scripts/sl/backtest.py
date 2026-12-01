"""日频组合回测：行情装载、调仓规则基类、缓冲调仓实现与绩效汇总。

调仓规则继承 :class:`RebalanceScheme`，实现 ``step(signal_idx)`` 并在其中
更新 ``self.weights``；``step`` 内用 ``self.apply(new_weights)`` 记录换手。
默认实现 :class:`BufferScheme` 为缓冲调仓 + 市值区间 + 行业配额。
"""
from __future__ import annotations

import datetime as dt
import logging
import pickle
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.data.parse import ORIGIN_DB, STATUS_DB
from scripts.data.utils import MAINBOARD_PREFIX, mainboard_sql

logger = logging.getLogger(__name__)

KEY_COL = ["trade_date", "stock_code"]
PRICE_LIMIT = ORIGIN_DB.parent/"price_limit.parquet"

BUFFER_HIGH = 0.90
BUFFER_LOW = 0.65
COST_RATE = 0.0015 #考虑佣金+印花+冲击成本，双边计算
SIZE_PANEL = ORIGIN_DB.parent/"factors"/"cleanpanel_by_year"
SIZE_LO = -0.60
SIZE_HI = 0.60


def performance_stats(returns: list, periods_per_year=252, rf=0.0):
    """组合绩效：年化收益、夏普、最大回撤、Calmar、胜率、盈亏比。"""
    r = pl.Series("returns", returns).drop_nans().drop_nulls()
    if len(r) == 0:
        return {}
    r_mean = r.mean()
    r_std = r.std(ddof=1) if len(r) > 1 else float("nan")

    nav = pl.concat([pl.Series("nav", [1.0], dtype=pl.Float64),
                     (1 + r).cast(pl.Float64).cum_prod()])
    total_return = nav.last() - 1
    if total_return <= -1:
        ann_return = -1.0
    else:
        ann_return = (1 + total_return) ** (periods_per_year / len(r)) - 1

    ann_vol = r_std * np.sqrt(periods_per_year) if not np.isnan(r_std) else np.nan

    if r_std > 0 and (not np.isnan(r_std)):
        sharpe = (r_mean - rf / periods_per_year) / r_std * np.sqrt(periods_per_year)
    else:
        sharpe = np.nan

    dd = nav / nav.cum_max() - 1
    max_dd = dd.min()

    if max_dd is not None and max_dd < 0:
        calmar = ann_return / abs(max_dd)
    else:
        calmar = np.nan

    win_rate = (r > 0).mean()
    negtive = r.filter(r < 0)
    postive = r.filter(r > 0)
    if len(negtive) > 0 and len(postive) > 0 and negtive.mean() != 0:
        profit_loss_ratio = postive.mean() / abs(negtive.mean())
    else:
        profit_loss_ratio = np.nan

    return {
        "annual return": ann_return,
        "annual std (vibration)": ann_vol,
        "sharpe": sharpe,
        "Maximum drawdown": max_dd,
        "Calmar": calmar,
        "win rate": win_rate,
        "profit/loss": profit_loss_ratio,
    }


def information_ratio(excess_returns, periods_per_year=252):
    """年化信息比率 IR = mean(excess) / std(excess) * sqrt(periods_per_year)。"""
    r = pl.Series("excess_returns", excess_returns).drop_nans()
    if len(r) == 0 or r.std(ddof=1) == 0:
        return np.nan
    return r.mean() / r.std(ddof=1) * np.sqrt(periods_per_year)


@dataclass
class Market:
    dates: list[dt.date]
    codes: list[str]
    score: np.ndarray
    pct: np.ndarray
    ret: np.ndarray
    excess: np.ndarray
    buyable: np.ndarray
    sellable: np.ndarray
    size: np.ndarray | None = None
    industry: np.ndarray | None = None
    bench: np.ndarray | None = None


class ReturnLoader:
    """按交易日网格重建复权开盘价，返回简单收益、可交易标记、市值分位与行业编码。"""

    def __init__(self, start: dt.date, end: dt.date,
                 status_db: Path = STATUS_DB, price_db: Path = ORIGIN_DB,
                 size_panel: Path | None = SIZE_PANEL,
                 industry_db: Path | None = ORIGIN_DB):
        self.start = start
        self.end = end
        self.status_db = status_db
        self.price_db = price_db
        self.size_panel = size_panel
        self.industry_db = industry_db

    def daily_returns(self) -> pl.DataFrame:
        """按交易日网格重建复权开盘价，停牌/退市日 ffill 且收益记 0。"""
        con = duckdb.connect(str(self.price_db), read_only=True)
        frame = con.execute(
            "SELECT stock_code, CAST(date AS DATE) AS trade_date,"
            " open * adj_factor AS price FROM stock_daily"
            " WHERE date BETWEEN ? AND ? AND " + mainboard_sql(),
            [self.start, self.end]).pl()
        con.close()

        frame = frame.filter(pl.col("price").is_not_null() & (pl.col("price") > 0))
        if frame.is_empty():
            return frame.select(KEY_COL + ["ret", "excess", "has_quote"])

        dates = frame["trade_date"].unique().sort()
        first = frame.group_by("stock_code").agg(
            pl.col("trade_date").min().alias("first_date"))
        grid = (pl.DataFrame({"stock_code": frame["stock_code"].unique().sort()})
                .join(pl.DataFrame({"trade_date": dates}), how="cross")
                .join(first, on="stock_code", how="left")
                .filter(pl.col("trade_date") >= pl.col("first_date"))
                .drop("first_date"))
        quotes = frame.with_columns(pl.lit(True).alias("has_quote"))
        grid = (grid.join(quotes, on=KEY_COL, how="left")
                .sort(KEY_COL)
                .with_columns(pl.col("has_quote").fill_null(False),
                              pl.col("price").forward_fill().over("stock_code"))
                .with_columns(
                    (pl.col("price").shift(-1).over("stock_code")
                     / pl.col("price") - 1.0).alias("ret")))
        benchmark = (grid.filter(pl.col("has_quote")
                                 & pl.col("ret").is_not_null())
                     .group_by("trade_date")
                     .agg(pl.col("ret").mean().alias("benchmark")))
        grid = grid.join(benchmark, on="trade_date", how="left").with_columns(
            (pl.col("ret") - pl.col("benchmark")).alias("excess"))
        return grid.select(KEY_COL + ["ret", "excess", "has_quote"])

    def frame(self) -> pl.DataFrame:
        con = duckdb.connect(str(self.status_db), read_only=True)
        suspend = con.execute(
            "SELECT stock_code, CAST(date AS DATE) AS trade_date, isST, suspend"
            " FROM st_daily WHERE date BETWEEN ? AND ? AND " + mainboard_sql(),
            [self.start, self.end]).pl()
        con.close()

        limit = pl.read_parquet(PRICE_LIMIT).filter(
            pl.col("trade_date").is_between(self.start, self.end),
            pl.col("stock_code").str.slice(0, 3).is_in(MAINBOARD_PREFIX))

        frame = (self.daily_returns()
                 .join(suspend, on=KEY_COL, how="left")
                 .join(limit, on=KEY_COL, how="left"))

        if self.size_panel is not None:
            size = (pl.scan_parquet(self.size_panel, hive_partitioning=True)
                    .select(KEY_COL + ["float_mv"])
                    .filter(pl.col("trade_date").is_between(self.start, self.end))
                    .collect()
                    )
            frame = frame.join(size, on=KEY_COL, how="left").rename({"float_mv": "size"})
        else:
            frame = frame.with_columns(pl.lit(None, dtype=pl.Float32).alias("size"))

        if self.industry_db is not None:
            con = duckdb.connect(str(self.industry_db), read_only=True)
            query = (
                "WITH t AS ("
                " SELECT stock_code, CAST(date AS DATE) AS trade_date, industry_lvl2,"
                " lag(industry_lvl2) OVER (PARTITION BY stock_code ORDER BY date) AS prev"
                " FROM stock_daily WHERE industry_lvl2 IS NOT NULL AND "
                + mainboard_sql() + " AND date <= ?)"
                " SELECT stock_code, trade_date, industry_lvl2 FROM t"
                " WHERE prev IS NULL OR prev <> industry_lvl2")
            industries = con.execute(query, [self.end]).pl()
            con.close()
            names = sorted(industries["industry_lvl2"].unique().to_list())
            mapping = pl.DataFrame({"industry_lvl2": names,
                                    "industry": list(range(len(names)))})
            industries = (industries.join(mapping, on="industry_lvl2", how="left")
                          .sort("stock_code", "trade_date"))
            frame = (frame.sort("stock_code", "trade_date").join_asof(
                industries.select("stock_code", "trade_date", "industry"),
                on="trade_date", by="stock_code", strategy="backward",
                check_sortedness=False))
        else:
            frame = frame.with_columns(pl.lit(None, dtype=pl.Int32).alias("industry"))

        quoted = pl.col("has_quote")
        liquid = quoted & (pl.col("suspend").fill_null(0) != 1)
        return frame.select(
            KEY_COL + ["ret", "excess", "has_quote", "size", "industry",
                       liquid.alias("tradable"),
                       (liquid & (pl.col("isST").fill_null(0) != 1)
                        & (pl.col("open_limit_up").fill_null(0) == 0)).alias("buyable"),
                       (liquid & (pl.col("one_line_down").fill_null(0) == 0)).alias("sellable")])

def build_market(pred: pl.DataFrame, rets: pl.DataFrame) -> Market:
    dates = sorted(set(rets["trade_date"].to_list()))
    codes = sorted(set(rets["stock_code"].to_list()))
    date_pos = {d: i for i, d in enumerate(dates)}
    code_pos = {c: i for i, c in enumerate(codes)}
    shape = (len(dates), len(codes))

    def locate(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        rows = np.fromiter((date_pos[d] for d in frame["trade_date"].to_list()),
                           dtype=np.int32, count=frame.height)
        cols = np.fromiter((code_pos[c] for c in frame["stock_code"].to_list()),
                           dtype=np.int32, count=frame.height)
        return rows, cols

    def numeric(frame: pl.DataFrame, column: str) -> np.ndarray:
        rows, cols = locate(frame)
        grid = np.full(shape, np.nan, dtype=np.float32)
        grid[rows, cols] = frame[column].to_numpy()
        return grid

    def boolean(frame: pl.DataFrame, column: str) -> np.ndarray:
        rows, cols = locate(frame)
        grid = np.zeros(shape, dtype=bool)
        grid[rows, cols] = frame[column].to_numpy()
        return grid

    def integer(frame: pl.DataFrame, column: str) -> np.ndarray:
        rows, cols = locate(frame)
        grid = np.full(shape, -1, dtype=np.int32)
        grid[rows, cols] = frame[column].fill_null(-1).to_numpy()
        return grid

    ret = numeric(rets, "ret")
    excess = numeric(rets, "excess")
    buyable = boolean(rets, "buyable")
    sellable = boolean(rets, "sellable")
    size = numeric(rets, "size") if "size" in rets.columns else None
    industry = integer(rets, "industry") if "industry" in rets.columns else None

    pred = (pred.filter(pl.col("trade_date").is_between(dates[0], dates[-1]))
            .with_columns(
                (pl.col("score").rank() / pl.len()).over("trade_date").alias("pct"))
            .sort(["stock_code", "trade_date"])
            .with_columns(pl.col("score").forward_fill().over("stock_code"),
                          pl.col("pct").forward_fill().over("stock_code")))
    score = numeric(pred, "score")
    pct = numeric(pred, "pct")

    if "has_quote" in rets.columns:
        bench_rows = (rets.filter(pl.col("has_quote"))
                      .group_by("trade_date")
                      .agg(pl.col("ret").mean().alias("bench")))
    else:
        bench_rows = (rets.group_by("trade_date")
                      .agg(pl.col("ret").mean().alias("bench")))
    bench_map = dict(bench_rows.iter_rows())
    bench = np.array([bench_map.get(d, 0.0) for d in dates], dtype=np.float64)
    bench = np.nan_to_num(bench, nan=0.0, posinf=0.0, neginf=0.0)

    return Market(dates=dates, codes=codes, score=score, pct=pct, ret=ret,
                  excess=excess, buyable=buyable, sellable=sellable, size=size,
                  industry=industry, bench=bench)

class RebalanceScheme(ABC):
    """调仓规则基类：在每日收盘后更新 ``weights``，用 ``apply`` 记录换手。"""

    def __init__(self, market: Market):
        self.market = market
        self.n_codes = len(market.codes)
        self.weights = np.zeros(self.n_codes, dtype=np.float64)
        self.actual_weights = np.zeros(self.n_codes, dtype=np.float64)
        self.turnover = 0.0
        self.history: list[tuple[dt.date, np.ndarray]] = []

    def reset(self) -> None:
        """清空跨日状态，使同一规则可重复用于多次回测。"""
        self.weights = np.zeros(self.n_codes, dtype=np.float64)
        self.actual_weights = np.zeros(self.n_codes, dtype=np.float64)
        self.turnover = 0.0
        self.history = []

    def apply(self, new_weights: np.ndarray) -> None:
        self.turnover += 0.5 * float(np.abs(new_weights - self.weights).sum())
        self.weights = new_weights

    def reconcile(self, weights: np.ndarray) -> None:
        """记录实际成交权重，不覆盖目标权重。"""
        self.actual_weights = np.asarray(weights, dtype=np.float64).copy()

    def record(self, date: dt.date, weights: np.ndarray | None = None) -> None:
        """记录某日的组合权重，默认取当前 ``self.weights``。"""
        value = self.weights if weights is None else weights
        self.history.append((date, np.asarray(value, dtype=np.float64).copy()))

    def save_weights(self, path: Path) -> None:
        """把已记录的逐日组合权重保存为 pickle 长表。"""
        rows = []
        for date, weights in self.history:
            for i in np.flatnonzero(weights > 0):
                rows.append((date, self.market.codes[i], float(weights[i])))
        frame = pl.DataFrame(rows, schema=["trade_date", "stock_code", "weight"],
                             orient="row")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(frame, file)

    @abstractmethod
    def step(self, signal_idx: int) -> None:
        """决定 signal_idx 日收盘后的目标权重，必须写入 ``self.weights``。"""


class BufferScheme(RebalanceScheme):
    """缓冲调仓：按排名分位持有，受市值区间约束；卖出受阻由回测成交模拟处理。

    Args:
        - market: 市场状态，`Market`类
        - top_k: 组合选择预测结果的top k支股票
        - high: 动态调仓上限，若持仓数量不满足top_k从排名超过该分位数的股票中选择买入
        - low: 动态调仓下限，若持仓股票排名低于该分位数则卖出
        - size_lo: 限制流动市值(float_mv)的下限
        - size_hi: 限制流动市值(float_mv)的上限
        - persist: 最低连续持仓日期，默认0，不做约束

    """

    def __init__(self, market: Market, top_k: int,
                 high: float = BUFFER_HIGH, low: float = BUFFER_LOW,
                 size_lo: float = SIZE_LO, size_hi: float = SIZE_HI,
                 persist: int = 0):
        super().__init__(market)
        self.top_k = top_k
        self.high = high
        self.low = low
        self.persist = persist
        self.size_lo = size_lo
        self.size_hi = size_hi
        self.use_size = market.size is not None and bool(np.isfinite(market.size).any())
        self.held: set[int] = set()

    def reset(self) -> None:
        super().reset()
        self.held = set()

    def reconcile(self, weights: np.ndarray) -> None:
        super().reconcile(weights)
        self.held = set(np.flatnonzero(weights > 0).tolist())

    def in_band(self, signal_idx: int) -> np.ndarray:
        if not self.use_size:
            return np.ones(self.n_codes, dtype=bool)
        size = self.market.size[signal_idx]
        return (size >= self.size_lo) & (size <= self.size_hi)

    def pick(self, signal_idx: int, limit: int) -> list[int]:
        scores = self.market.score[signal_idx]
        candidates = np.flatnonzero(self.market.buyable[signal_idx] & np.isfinite(scores)
                                    & self.in_band(signal_idx))
        if candidates.size > limit:
            order = np.argsort(-scores[candidates], kind="stable")
            candidates = candidates[order[:limit]]
        return candidates.tolist()

    def make_weights(self, indices) -> np.ndarray:
        weights = np.zeros(self.n_codes, dtype=np.float64)
        indices = list(indices)
        if indices:
            weights[indices] = 1.0 / len(indices)
        return weights

    def step(self, signal_idx: int) -> None:
        pct = self.market.pct[signal_idx]
        scores = self.market.score[signal_idx]

        keep = {i for i in self.held
                if np.isfinite(pct[i]) and pct[i] >= self.low}

        slots = self.top_k - len(keep)
        if slots > 0:
            condition = (self.market.buyable[signal_idx]
                         & np.isfinite(scores) & np.isfinite(pct)
                         & (pct >= self.high) & self.in_band(signal_idx))
            for lag in range(1, self.persist + 1):
                previous = self.market.pct[max(signal_idx - lag, 0)]
                condition = condition & np.isfinite(previous) & (previous >= self.high)
            eligible = np.flatnonzero(condition)
            fresh = [i for i in eligible.tolist() if i not in keep]
            fresh.sort(key=lambda i: -scores[i])
            for i in fresh[:slots]:
                keep.add(i)

        self.held = keep
        self.apply(self.make_weights(sorted(keep)))

class Backtester:
    """回测引擎。默认根据20日市场累计收益趋势控制仓位

    Args:
        market: `Market`类，含逐日市场信息。`:func:Market`
        scheme: `RebalanceScheme`类，包含逐日的step策略
        cost_rate: 成本，一般使用佣金+印花+滑点+冲击成本，使用时按双边计算
        trend_window: 市场累计收益的统计窗口，默认20日
        trend_low: 触发设定的阈值后，执行减仓的比例，默认0.5，减半仓
        trend_exit: 市场累计收益减仓的预设值，默认-.02，低于-2%后减半仓
        risk_model: 可选的风控模型，需实现 ``reweight(signal_idx, weights,
            alpha)``，返回新的权重数组；``alpha`` 为 ``alpha_score`` 的当日
            切片，未提供时为 None。为空时保持 scheme 的权重
        alpha_score: 可选的 (T, N) 预测矩阵，供风控模型使用
        dd_trigger: 组合回撤超过该比例时降仓，None 表示关闭；使用滞后一期 NAV
        dd_brake: 触发后的仓位比例
        dd_release: 回撤恢复到该比例以内时恢复满仓，默认 ``dd_trigger / 2``
        vol_target: 按组合已实现波动缩放的年化目标，0 表示关闭；使用滞后一期收益
        vol_window: 已实现波动的回看交易日数
        rebuy_return: 降仓状态下，市场单日收益超过该阈值即恢复满仓
        trend_min_days: 趋势信号至少需要的交易日数，不足时维持当前仓位
        weight_path: 可选的组合权重保存路径；非空时回测结束写入 pickle
    """

    def __init__(self, market: Market, scheme: RebalanceScheme,
                 cost_rate: float = COST_RATE,
                 trend_window: int = 20, trend_low: float = 0.5,
                 trend_exit: float | None = -0.02,
                 risk_model=None, alpha_score: np.ndarray | None = None,
                 dd_trigger: float | None = None, dd_brake: float = 0.5,
                 dd_release: float | None = None,
                 vol_target: float = 0.0, vol_window: int = 60,
                 rebuy_return: float = 0.0, trend_min_days: int = 0,
                 weight_path: Path | None = None):
        self.market = market
        self.scheme = scheme
        self.cost_rate = cost_rate
        self.trend_window = trend_window
        self.trend_low = trend_low
        self.trend_exit = trend_exit
        self.risk_model = risk_model
        self.alpha_score = alpha_score
        self.dd_trigger = dd_trigger
        self.dd_brake = dd_brake
        self.dd_release = (dd_release if dd_release is not None
                           else (dd_trigger / 2 if dd_trigger else None))
        self.vol_target = vol_target
        self.vol_window = vol_window
        self.rebuy_return = rebuy_return
        self.trend_min_days = trend_min_days
        self.weight_path = weight_path
        self._raw_hist: list[float] = []
        if trend_window > 0:
            if market.bench is not None:
                self.bench = market.bench
            else:
                r = np.where(np.isfinite(market.ret), market.ret, np.nan)
                counts = np.sum(~np.isnan(r), axis=1)
                sums = np.nansum(r, axis=1)
                self.bench = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
        else:
            self.bench = None
        self._trend_pos = 1.0
        self._dd_pos = 1.0
        self._nav = 1.0
        self._nav_hist: list[float] = []
        self._peak_known = 1.0

    def position(self, signal_idx: int) -> float:
        """基准过去 trend_window 日累计收益低于 trend_exit 时降到 trend_low，
        回到 0 以上恢复满仓，中间带维持原仓位；trend_exit 为 None 时无迟滞。"""
        if self.bench is None:
            return 1.0
        lo = max(0, signal_idx - self.trend_window)
        if signal_idx - lo < self.trend_min_days:
            return self._trend_pos
        window = self.bench[lo:signal_idx]
        r = float(np.prod(1.0 + window) - 1.0) if window.size else 0.0
        if self.trend_exit is None:
            return 1.0 if r > 0 else self.trend_low
        if self._trend_pos == 1.0 and r < self.trend_exit:
            self._trend_pos = self.trend_low
        elif self._trend_pos != 1.0 and (
                r > 0 or (self.rebuy_return > 0 and signal_idx >= 1
                          and self.bench[signal_idx - 1] > self.rebuy_return)):
            self._trend_pos = 1.0
        return self._trend_pos

    def _fill(self, target: np.ndarray, prev: np.ndarray,
              signal_idx: int) -> np.ndarray:
        """按下一交易日可买/可卖标记模拟成交，返回实际权重。"""
        actual = prev.copy()
        can_sell = self.market.sellable[signal_idx]
        for i in np.flatnonzero((target < actual) & can_sell):
            actual[i] = target[i]
        cash = max(0.0, 1.0 - float(actual.sum()))
        can_buy = self.market.buyable[signal_idx]
        buy = (target > actual) & can_buy
        desired = np.where(buy, target - actual, 0.0)
        need = float(desired.sum())
        if need > cash:
            desired *= cash / need if need > 0 else 0.0
        return actual + desired

    def run(self, start: dt.date, end: dt.date) -> pl.DataFrame:
        dates = self.market.dates
        valid = [k for k, d in enumerate(dates)
                 if start <= d <= end and k + 2 < len(dates)]
        if not valid:
            raise ValueError("窗口内没有足够交易日")

        ret = np.where(np.isfinite(self.market.ret), self.market.ret, 0.0)
        excess = np.where(np.isfinite(self.market.excess), self.market.excess, 0.0)

        self.scheme.reset()
        self._trend_pos = 1.0
        self._dd_pos = 1.0
        self._nav = 1.0
        self._nav_hist = []
        self._peak_known = 1.0
        self._raw_hist = []
        records = []
        prev = np.zeros(len(self.market.codes), dtype=np.float64)
        for k in valid:
            self.scheme.turnover = 0.0
            self.scheme.step(k)
            target = self.scheme.weights
            if self.risk_model is not None and target.any():
                alpha = (self.alpha_score[k]
                         if self.alpha_score is not None else None)
                target = self.risk_model.reweight(k, target, alpha)
            raw_gross = float(np.dot(target, ret[k + 1]))
            pos = self.position(k)
            if self.dd_trigger is not None:
                known_nav = (self._nav_hist[-2]
                             if len(self._nav_hist) >= 2 else 1.0)
                self._peak_known = max(self._peak_known, known_nav)
                drawdown = known_nav / self._peak_known - 1.0
                if self._dd_pos == 1.0 and drawdown < -self.dd_trigger:
                    self._dd_pos = self.dd_brake
                elif self._dd_pos < 1.0 and drawdown > -self.dd_release:
                    self._dd_pos = 1.0
                pos *= self._dd_pos
            known_raw = self._raw_hist[:-1]
            if self.vol_target > 0 and len(known_raw) >= self.vol_window:
                realized = float(np.std(known_raw[-self.vol_window:], ddof=1))
                pos *= min(1.0, self.vol_target / max(realized * np.sqrt(252), 1e-6))
            target = target * pos
            weights = self._fill(target, prev, k + 1)
            self.scheme.reconcile(weights)
            self.scheme.record(dates[k], weights)
            turnover = 0.5 * float(np.abs(weights - prev).sum())
            cost = turnover * self.cost_rate * 2
            gross = float(np.dot(weights, ret[k + 1]))
            records.append({
                "trade_date": dates[k],
                "gross": gross,
                # 满仓等权市场同期收益；net_excess 则是按实际仓位缩放的市场基准
                "benchmark": (float(self.market.bench[k + 1])
                              if self.market.bench is not None else 0.0),
                "gross_excess": float(np.dot(weights, excess[k + 1])),
                "cost": cost,
                "turnover": turnover,
                "scheme_turnover": self.scheme.turnover,
                "position": pos,
                "invested": float(weights.sum()),
                "holdings": int((weights > 0).sum()),
            })
            prev = weights
            self._raw_hist.append(raw_gross)
            self._nav *= (1.0 + gross - cost)
            self._nav_hist.append(self._nav)

        if self.weight_path is not None:
            self.scheme.save_weights(self.weight_path)
            logger.info("写入组合权重 %s", self.weight_path)

        return pl.DataFrame(records).with_columns([
            (pl.col("gross") - pl.col("cost")).alias("net"),
            (pl.col("gross_excess") - pl.col("cost")).alias("net_excess"),
        ])

    def summarize(self, frame: pl.DataFrame) -> dict:
        net = frame["net"].to_numpy()
        net_excess = frame["net_excess"].to_numpy()
        bench = net - net_excess
        net_stats = performance_stats(net.tolist(), periods_per_year=252)
        bench_stats = performance_stats(bench.tolist(), periods_per_year=252)
        return {
            "periods": len(net),
            "gross": performance_stats(frame["gross"].to_list(), periods_per_year=252),
            "net": net_stats,
            "benchmark": bench_stats,
            "excess_overlay": performance_stats(net_excess.tolist(), periods_per_year=252),
            "excess_annual": net_stats["annual return"] - bench_stats["annual return"],
            "information_ratio": information_ratio(net_excess, periods_per_year=252),
            "turnover_per_day": float(frame["turnover"].mean()),
            "position_mean": (float(frame["position"].mean())
                              if "position" in frame.columns else 1.0),
            "invested_mean": (float(frame["invested"].mean())
                              if "invested" in frame.columns else 1.0),
            "holdings_mean": float(frame["holdings"].mean()),
            "holdings_min": int(frame["holdings"].min()),
            "holdings_max": int(frame["holdings"].max()),
        }

def yearly_stats(frame: pl.DataFrame) -> list[dict]:
    ppy = 252
    rows = []
    for year, sub in frame.group_by(pl.col("trade_date").dt.year().alias("year"),
                                    maintain_order=True):
        net = sub["net"].to_numpy()
        excess = sub["net_excess"].to_numpy()
        net_stats = performance_stats(net.tolist(), periods_per_year=ppy)
        bench_stats = performance_stats((net - excess).tolist(), periods_per_year=ppy)
        rows.append({
            "year": int(year[0]),
            "periods": len(net),
            "gross_ann": performance_stats(sub["gross"].to_list(),
                                           periods_per_year=ppy)["annual return"],
            "net_ann": net_stats["annual return"],
            "bench_ann": bench_stats["annual return"],
            "excess_ann": net_stats["annual return"] - bench_stats["annual return"],
        })
    return sorted(rows, key=lambda r: r["year"])


def run_scheme(scheme: RebalanceScheme, start: dt.date, end: dt.date,
               cost_rate: float = COST_RATE, trend_window: int = 0,
               trend_low: float = 0.5, trend_exit: float | None = -0.02,
               risk_model=None, alpha_score: np.ndarray | None = None,
               dd_trigger: float | None = None, dd_brake: float = 0.5,
               dd_release: float | None = None,
               vol_target: float = 0.0, vol_window: int = 60,
               rebuy_return: float = 0.0, trend_min_days: int = 0,
               weight_path: Path | None = None
               ) -> tuple[pl.DataFrame, dict]:
    """用任意调仓规则跑回测，返回逐日明细与绩效汇总。"""
    backtest = Backtester(scheme.market, scheme, cost_rate, trend_window,
                          trend_low, trend_exit, risk_model, alpha_score,
                          dd_trigger, dd_brake, dd_release,
                          vol_target, vol_window, rebuy_return, trend_min_days,
                          weight_path=weight_path)
    frame = backtest.run(start, end)
    return frame, backtest.summarize(frame)


def buffer_eval(
    predictions: pl.DataFrame,
    k: int = 50,
    high: float = BUFFER_HIGH,
    low: float = BUFFER_LOW,
    size_panel: Path | None = SIZE_PANEL,
    size_lo: float = SIZE_LO,
    size_hi: float = SIZE_HI,
    cost_rate: float = COST_RATE,
    trend_window: int = 20,
    trend_low: float = 0.5,
    trend_exit: float | None = -0.02,
    rebuy_return: float = 0.0,
    trend_min_days: int = 0,
    weight_path: Path | None = None,
) -> dict:
    """缓冲调仓组合的绩效块：逐日盯市，受市值区间与行业配额约束。"""
    pred = predictions.select(["trade_date", "stock_code", "score"])
    start = pred["trade_date"].min()
    end = pred["trade_date"].max()
    rets = ReturnLoader(start, end, size_panel=size_panel).frame()
    market = build_market(pred, rets)
    scheme = BufferScheme(market, k, high, low,
                          size_lo=size_lo, size_hi=size_hi)
    backtest = Backtester(market, scheme, cost_rate, trend_window,
                          trend_low, trend_exit, rebuy_return=rebuy_return,
                          trend_min_days=trend_min_days,
                          weight_path=weight_path)
    return backtest.summarize(backtest.run(start, end))