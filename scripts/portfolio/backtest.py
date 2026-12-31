"""日频组合回测：行情装载、调仓规则、成交模拟与绩效汇总。

* ``Market`` / ``ReturnLoader`` / ``build_market``：行情与 (T, N) 矩阵；
* ``RebalanceScheme`` / ``BufferScheme``：缓冲调仓规则；
* ``TradingCostModel``：佣金、印花税、过户费、滑点与平方根冲击成本；
* ``Backtester``：成交、整手约束、费用、趋势/回撤/波动仓位叠加；
* ``performance_stats`` / ``yearly_stats``：绩效统计。
"""
from __future__ import annotations

import datetime as dt
import logging
import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass
from operator import itemgetter
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from scripts.common.paths import ORIGIN_DB, STATUS_DB, SW_INDUSTRY
from scripts.common.schema import KEY_COL
from scripts.common.universe import MAINBOARD_PREFIX, mainboard_sql

logger = logging.getLogger(__name__)


PRICE_LIMIT = ORIGIN_DB.parent / "price_limit.parquet"
SCORE_FFILL_LIMIT = 5  # 预测缺失超过该交易日数后不再沿用旧分数
DELIST_NO_QUOTE_DAYS = 60  # 连续无报价超过该交易日数，按最后报价强制清算
ADV_WINDOW = 20  # 冲击成本使用的成交额滚动均值窗口（交易日）


@dataclass
class Market:
    """回测矩阵；``buyable``/``sellable`` 仅表示开盘成交可行性。"""

    dates: list[dt.date]
    codes: list[str]
    score: np.ndarray
    pct: np.ndarray
    ret: np.ndarray
    excess: np.ndarray
    buyable: np.ndarray
    sellable: np.ndarray
    delist: np.ndarray | None = None
    size: np.ndarray | None = None
    bench: np.ndarray | None = None
    raw_open: np.ndarray | None = None
    adv: np.ndarray | None = None
    free_float_mv: np.ndarray | None = None
    signal_valid: np.ndarray | None = None
    is_st: np.ndarray | None = None


class ReturnLoader:
    """重建复权开盘价网格，返回收益、市场事实与开盘成交掩码。

    ``size = z(log(close × free_float_share))``；``cap = close × total_share``
    保留给 Barra。``buyable``/``sellable`` 只包含停牌、开盘涨跌停、退市等
    成交约束；ST 等投资偏好由策略层的 ``UniverseFilter`` 决定。
    ``stock_panel()`` 一次读库，供回测与风险模型共用。
    """

    def __init__(self, start: dt.date, end: dt.date,
                 status_db: Path = STATUS_DB, price_db: Path = ORIGIN_DB,
                 panel_start: dt.date | None = None,
                 adv_window: int = ADV_WINDOW):
        self.start = start
        self.end = end
        self.status_db = status_db
        self.price_db = price_db
        self.panel_start = panel_start or start
        self.adv_window = int(adv_window)
        self.stock_panel_cache: pl.DataFrame | None = None

    def stock_panel(self) -> pl.DataFrame:
        """读取一次原始行情面板，供收益回测与风险模型共同复用。"""
        if self.stock_panel_cache is None:
            sw_path = SW_INDUSTRY.as_posix().replace("'", "''")
            con = duckdb.connect(str(self.price_db), read_only=True)
            self.stock_panel_cache = con.execute(
                "SELECT s.stock_code, CAST(s.date AS DATE) AS trade_date,"
                " s.open * s.adj_factor AS open, s.open AS raw_open,"
                " s.close * s.adj_factor AS close,"
                " s.close * s.total_share AS cap,"
                " s.close * NULLIF(s.free_float_share, 0) AS free_float_mv,"
                " s.volume / 10 AS volume, s.amount AS amount,"
                " s.total_share, s.free_float_share, s.pe_ttm, s.pb, s.ps_ttm, s.dv_ttm,"
                " sw.sw_lvl1_code AS industry"
                " FROM stock_daily s"
                f" LEFT JOIN read_parquet('{sw_path}') sw"
                " ON sw.stock_code = s.stock_code AND sw.date = s.date"
                " WHERE s.date BETWEEN ? AND ? AND "
                + mainboard_sql("s.stock_code") + " ORDER BY s.stock_code, s.date",
                [self.panel_start, self.end]).pl()
            con.close()
        return self.stock_panel_cache

    def daily_returns(self) -> pl.DataFrame:
        """按交易日网格重建复权开盘价，停牌/退市日 ffill 且收益记 0。

        同时保留未复权开盘价 ``raw_open`` 与成交额滚动均值 ``adv``（千元），
        分别用于整手约束和滑点/冲击成本；``adv`` 仅使用当日及以前数据。
        返回的 ``delist`` 仅表示连续无报价的兜底清算信号，退市整理期状态
        由 ``frame()`` 从 PIT 状态表 ``isDelisting`` 并入。
        """
        frame = (self.stock_panel()
                 .filter(pl.col("trade_date").is_between(self.start, self.end))
                 .select(["stock_code", "trade_date", "open", "raw_open",
                          "close", "amount"])
                 .rename({"open": "price"}))
        frame = frame.filter(pl.col("price").is_not_null() & (pl.col("price") > 0))
        if frame.is_empty():
            return pl.DataFrame(schema={
                "trade_date": pl.Date, "stock_code": pl.Utf8,
                "ret": pl.Float64, "excess": pl.Float64,
                "has_quote": pl.Boolean, "delist": pl.Boolean,
                "raw_open": pl.Float64, "adv": pl.Float64})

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
                .with_columns(
                    pl.col("has_quote").fill_null(False),
                    pl.col("price").forward_fill().over("stock_code"),
                    pl.col("raw_open").forward_fill().over("stock_code"),
                    pl.col("amount").fill_null(0.0))
                .with_columns(
                    (pl.col("price").shift(-1).over("stock_code")
                     / pl.col("price") - 1.0).alias("ret"),
                    # 连续无报价是时点可观测的兜底清算信号；退市整理期由
                    # PIT 状态表 isDelisting 在 frame() 中并入。
                    (pl.col("has_quote").cast(pl.Int8)
                     .rolling_sum(window_size=DELIST_NO_QUOTE_DAYS,
                                  min_samples=DELIST_NO_QUOTE_DAYS)
                     .over("stock_code") == 0).fill_null(False).alias("delist"),
                    (pl.col("amount")
                     .rolling_mean(window_size=self.adv_window, min_samples=1)
                     .over("stock_code").alias("adv"))))
        benchmark = (grid.filter(pl.col("has_quote")
                                 & pl.col("ret").is_not_null())
                     .group_by("trade_date")
                     .agg(pl.col("ret").mean().alias("benchmark")))
        grid = grid.join(benchmark, on="trade_date", how="left").with_columns(
            (pl.col("ret") - pl.col("benchmark")).alias("excess"))
        return grid.select(KEY_COL + ["ret", "excess", "has_quote", "delist",
                                      "raw_open", "adv"])

    def frame(self) -> pl.DataFrame:
        """返回全量网格及信号资格、投资事实和开盘成交掩码。

        不按 ST 或开盘涨停删除任何行；这些状态仅作为列供策略或成交层
        在对应时点使用。
        """
        con = duckdb.connect(str(self.status_db), read_only=True)
        columns = {
            row[0] for row in con.execute("DESCRIBE st_daily").fetchall()
        }
        delisting_expr = (
            "isDelisting" if "isDelisting" in columns
            else "CAST(NULL AS TINYINT) AS isDelisting"
        )
        status_query = f"""
            SELECT stock_code, CAST(date AS DATE) AS trade_date,
                   isST, {delisting_expr}, suspend
            FROM st_daily
            WHERE date BETWEEN ? AND ? AND {mainboard_sql()}
        """
        suspend = con.execute(
            status_query, [self.start, self.end]
        ).pl()
        con.close()

        limit = (pl.scan_parquet(PRICE_LIMIT)
                 .filter(pl.col("trade_date").is_between(self.start, self.end),
                         pl.col("stock_code").str.slice(0, 3).is_in(MAINBOARD_PREFIX))
                 .collect())

        frame = (self.daily_returns()
                 .join(suspend, on=KEY_COL, how="left")
                 .join(limit, on=KEY_COL, how="left"))

        mv = (self.stock_panel()
              .filter(pl.col("trade_date").is_between(self.start, self.end))
              .select(KEY_COL + ["free_float_mv"]))
        log_mv = pl.col("free_float_mv").log()
        frame = frame.join(mv, on=KEY_COL, how="left").with_columns(
            ((log_mv - log_mv.mean().over("trade_date"))
             / log_mv.std().over("trade_date")).cast(pl.Float32).alias("size"))

        if "delist" not in frame.columns:
            frame = frame.with_columns(pl.lit(False).alias("delist"))
        frame = frame.with_columns(
            (pl.col("delist").fill_null(False)
             | pl.col("isDelisting").fill_null(0).eq(1)).alias("delist")
        )
        quoted_rows = frame.filter(pl.col("has_quote"))
        missing_status = quoted_rows.filter(pl.col("suspend").is_null()).height
        missing_limit = quoted_rows.filter(pl.col("open_limit_up").is_null()).height
        if missing_status or missing_limit:
            logger.warning("状态覆盖缺失：suspend %d 行，涨跌停 %d 行（按可交易放行）",
                           missing_status, missing_limit)
        quoted = pl.col("has_quote")
        liquid = quoted & (pl.col("suspend").fill_null(0) != 1)
        delist = pl.col("delist").fill_null(False)
        return frame.select(
            KEY_COL + ["ret", "excess", "has_quote", "size", "free_float_mv",
                       "delist", "raw_open", "adv",
                       pl.col("isST").fill_null(0).eq(1).alias("is_st"),
                       (liquid & ~delist).alias("signal_valid"),
                       (liquid & (pl.col("open_limit_up").fill_null(0) == 0)
                        & ~delist).alias("buyable"),
                       # 卖出同样只使用开盘已知信息；退市整理期按最后报价强制清算
                       ((liquid & (pl.col("open_limit_down").fill_null(0) == 0))
                        | delist).alias("sellable")])


def grid_locate(frame: pl.DataFrame, date_pos: dict,
                code_pos: dict) -> tuple[np.ndarray, np.ndarray]:
    """把长表的 (trade_date, stock_code) 映射为日期/代码下标。"""
    rows = np.fromiter((date_pos[d] for d in frame["trade_date"].to_list()),
                       dtype=np.int32, count=frame.height)
    cols = np.fromiter((code_pos[c] for c in frame["stock_code"].to_list()),
                       dtype=np.int32, count=frame.height)
    return rows, cols


def grid_numeric(frame: pl.DataFrame, column: str, shape: tuple[int, int],
                 date_pos: dict, code_pos: dict) -> np.ndarray:
    """把长表数值列铺成 (T, N) 矩阵，缺失为 NaN。"""
    rows, cols = grid_locate(frame, date_pos, code_pos)
    grid = np.full(shape, np.nan, dtype=np.float32)
    grid[rows, cols] = frame[column].to_numpy()
    return grid


def grid_boolean(frame: pl.DataFrame, column: str, shape: tuple[int, int],
                 date_pos: dict, code_pos: dict) -> np.ndarray:
    """把长表布尔列铺成 (T, N) 矩阵，缺失为 False。"""
    rows, cols = grid_locate(frame, date_pos, code_pos)
    grid = np.zeros(shape, dtype=bool)
    grid[rows, cols] = frame[column].to_numpy()
    return grid


def build_market(pred: pl.DataFrame, rets: pl.DataFrame) -> Market:
    dates = sorted(set(rets["trade_date"].to_list()))
    codes = sorted(set(rets["stock_code"].to_list()))
    date_pos = {d: i for i, d in enumerate(dates)}
    code_pos = {c: i for i, c in enumerate(codes)}
    shape = (len(dates), len(codes))

    ret = grid_numeric(rets, "ret", shape, date_pos, code_pos)
    excess = grid_numeric(rets, "excess", shape, date_pos, code_pos)
    buyable = grid_boolean(rets, "buyable", shape, date_pos, code_pos)
    sellable = grid_boolean(rets, "sellable", shape, date_pos, code_pos)
    signal_valid = (grid_boolean(rets, "signal_valid", shape, date_pos, code_pos)
                    if "signal_valid" in rets.columns else None)
    is_st = (grid_boolean(rets, "is_st", shape, date_pos, code_pos)
             if "is_st" in rets.columns else None)
    delist = (grid_boolean(rets, "delist", shape, date_pos, code_pos)
              if "delist" in rets.columns
              else np.zeros(shape, dtype=bool))
    size = (grid_numeric(rets, "size", shape, date_pos, code_pos)
            if "size" in rets.columns else None)
    raw_open = (grid_numeric(rets, "raw_open", shape, date_pos, code_pos)
                if "raw_open" in rets.columns else None)
    adv = (grid_numeric(rets, "adv", shape, date_pos, code_pos)
           if "adv" in rets.columns else None)
    free_float_mv = (grid_numeric(rets, "free_float_mv", shape, date_pos, code_pos)
                     if "free_float_mv" in rets.columns else None)

    pred = (pred.filter(pl.col("trade_date").is_between(dates[0], dates[-1]))
            # 只保留回测行情网格中存在的 (日期, 代码)，避免下标越界
            .join(rets.select(KEY_COL).unique(), on=KEY_COL, how="semi")
            .unique(subset=KEY_COL, keep="last")
            .with_columns(
                (pl.col("score").rank() / pl.len()).over("trade_date").alias("pct"))
            .sort(["stock_code", "trade_date"])
            .with_columns(
                pl.col("score").forward_fill(limit=SCORE_FFILL_LIMIT).over("stock_code"),
                pl.col("pct").forward_fill(limit=SCORE_FFILL_LIMIT).over("stock_code")))
    score = grid_numeric(pred, "score", shape, date_pos, code_pos)
    pct = grid_numeric(pred, "pct", shape, date_pos, code_pos)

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
                  excess=excess, buyable=buyable, sellable=sellable,
                  delist=delist, size=size, bench=bench,
                  raw_open=raw_open, adv=adv, free_float_mv=free_float_mv,
                  signal_valid=signal_valid, is_st=is_st)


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

    if max_dd is not None and max_dd < -1e-12:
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


def yearly_stats(frame: pl.DataFrame, periods_per_year: int = 252) -> list[dict]:
    """按自然年拆解净收益、基准与年化超额。"""
    rows = []
    for year, sub in frame.group_by(pl.col("trade_date").dt.year().alias("year"),
                                    maintain_order=True):
        net = sub["net"].to_numpy()
        excess = sub["net_excess"].to_numpy()
        net_stats = performance_stats(net.tolist(), periods_per_year=periods_per_year)
        bench_stats = performance_stats((net - excess).tolist(),
                                        periods_per_year=periods_per_year)
        rows.append({
            "year": int(year[0]),
            "periods": len(net),
            "gross_ann": performance_stats(sub["gross"].to_list(),
                                           periods_per_year=periods_per_year)["annual return"],
            "net_ann": net_stats["annual return"],
            "bench_ann": bench_stats["annual return"],
            "excess_ann": net_stats["annual return"] - bench_stats["annual return"],
        })
    return sorted(rows, key=itemgetter("year"))


BUFFER_HIGH = 0.90
BUFFER_LOW = 0.65
SIZE_Q_LO = 0.10
SIZE_Q_HI = 1.00


@dataclass(frozen=True)
class UniverseFilter:
    """候选池投资约束：ST、每日市值分位带与绝对市值/ADV 下限按需组合。

    ``size_q_lo/size_q_hi`` 为每日截面 ``size`` 的分位阈值（0~1）；
    ``min_ff_cap_yi`` / ``min_adv_yi`` 的单位为亿元，分别对应最小流通市值、最小ADV值
    ``free_float_mv``（万元）与 ``adv``（千元）。``exclude_st`` 默认排除 ST，
    是策略偏好，不改变行情矩阵本身。所有条件均使用信号日及以前的数据，
    默认只约束新买入；分位阈值在传入的基础信号池内计算。
    """

    size_q_lo: float | None = SIZE_Q_LO
    size_q_hi: float | None = SIZE_Q_HI
    min_ff_cap_yi: float | None = None
    min_adv_yi: float | None = None
    exclude_st: bool = True

    def __post_init__(self) -> None:
        for name in ("size_q_lo", "size_q_hi"):
            value = getattr(self, name)
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} 必须在 [0, 1] 内")
        if (self.size_q_lo is not None and self.size_q_hi is not None
                and self.size_q_lo > self.size_q_hi):
            raise ValueError("size_q_lo 不能大于 size_q_hi")

    def mask(self, market: Market, signal_idx: int,
             base_mask: np.ndarray | None = None) -> np.ndarray:
        """返回 signal_idx 日满足基础池、ST、市值与流动性条件的掩码。

        Args:
            market: 回测市场矩阵。
            signal_idx: 信号日下标。
            base_mask: 可选的基础信号池；分位阈值仅在该池的有效 ``size`` 内计算。
        """
        ok = np.ones(len(market.codes), dtype=bool)
        if base_mask is not None:
            ok &= np.asarray(base_mask, dtype=bool)
        if self.exclude_st and market.is_st is not None:
            ok &= ~market.is_st[signal_idx]
        if self.size_q_lo is not None or self.size_q_hi is not None:
            if market.size is None:
                raise ValueError("size_q 过滤需要 market.size")
            size = market.size[signal_idx]
            finite = np.isfinite(size) & ok
            if not finite.any():
                return np.zeros(len(market.codes), dtype=bool)
            vals = size[finite]
            lo = (np.quantile(vals, self.size_q_lo)
                  if self.size_q_lo is not None else -np.inf)
            hi = (np.quantile(vals, self.size_q_hi)
                  if self.size_q_hi is not None else np.inf)
            ok &= np.isfinite(size) & (size >= lo) & (size <= hi)
        if self.min_ff_cap_yi is not None:
            if market.free_float_mv is None:
                raise ValueError("min_ff_cap_yi 过滤需要 market.free_float_mv")
            mv = market.free_float_mv[signal_idx]
            ok &= np.isfinite(mv) & (mv >= self.min_ff_cap_yi * 1e4)
        if self.min_adv_yi is not None:
            if market.adv is None:
                raise ValueError("min_adv_yi 过滤需要 market.adv")
            adv = market.adv[signal_idx]
            ok &= np.isfinite(adv) & (adv >= self.min_adv_yi * 1e5)
        return ok


class RebalanceScheme(ABC):
    """调仓规则基类：在每日收盘后更新 ``weights``，用 ``apply`` 记录换手。"""

    def __init__(self, market: Market):
        self.market = market
        self.n_codes = len(market.codes)
        self.weights = np.zeros(self.n_codes, dtype=np.float64)
        self.actual_weights = np.zeros(self.n_codes, dtype=np.float64)
        self.turnover = 0.0
        self.trade = True
        self.history: list[tuple[dt.date, np.ndarray]] = []

    def reset(self) -> None:
        """清空跨日状态，使同一规则可重复用于多次回测。"""
        self.weights = np.zeros(self.n_codes, dtype=np.float64)
        self.actual_weights = np.zeros(self.n_codes, dtype=np.float64)
        self.turnover = 0.0
        self.trade = True
        self.history = []

    def apply(self, new_weights: np.ndarray) -> None:
        # 目标换手相对漂移后的实际权重，而不是上一日目标
        self.turnover += 0.5 * float(np.abs(new_weights - self.actual_weights).sum())
        self.weights = new_weights

    def reconcile(self, weights: np.ndarray) -> None:
        """记录实际成交权重，不覆盖目标权重。"""
        self.actual_weights = np.asarray(weights, dtype=np.float64).copy()

    def record(self, date: dt.date, weights: np.ndarray | None = None) -> None:
        """记录某日的组合权重，默认取当前 ``self.weights``。"""
        value = self.weights if weights is None else weights
        self.history.append((date, np.asarray(value, dtype=np.float64).copy()))

    def signal_universe(self, signal_idx: int) -> np.ndarray:
        """返回信号日可用的基础股票池：有报价、未停牌且非退市整理。"""
        if self.market.signal_valid is not None:
            return self.market.signal_valid[signal_idx]
        if self.market.delist is not None:
            return ~self.market.delist[signal_idx]
        return np.ones(self.n_codes, dtype=bool)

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
    """缓冲调仓：``pct ≥ high`` 新买入，``pct < low`` 卖出，中间持有。

    ``size_filter`` 只约束新买入，同时负责 ST 等策略偏好；开盘涨跌停、停牌
    等成交约束由 ``Backtester.fill_orders`` 在实际成交日执行。``persist`` 要求
    过去若干日持续达标。卖出受阻时实际持仓可暂时超过 ``top_k``。
    """

    def __init__(self, market: Market, top_k: int,
                 high: float = BUFFER_HIGH, low: float = BUFFER_LOW,
                 size_filter: UniverseFilter | None = None,
                 persist: int = 0):
        super().__init__(market)
        self.top_k = top_k
        self.high = high
        self.low = low
        self.size_filter = size_filter if size_filter is not None else UniverseFilter()
        self.persist = persist
        self.held: set[int] = set()

    def reset(self) -> None:
        super().reset()
        self.held = set()

    def reconcile(self, weights: np.ndarray) -> None:
        super().reconcile(weights)
        self.held = set(np.flatnonzero(weights > 0).tolist())

    def in_band(self, signal_idx: int,
                base_mask: np.ndarray | None = None) -> np.ndarray:
        return self.size_filter.mask(self.market, signal_idx, base_mask=base_mask)

    def pick(self, signal_idx: int, limit: int,
             condition: np.ndarray | None = None) -> list[int]:
        """按分数降序选前 ``limit`` 只：信号有效、分数有效、满足策略约束。

        ``condition`` 为额外的布尔筛选条件。
        """
        scores = self.market.score[signal_idx]
        base_mask = self.signal_universe(signal_idx)
        mask = (np.isfinite(scores) & base_mask
                & self.in_band(signal_idx, base_mask=base_mask))
        if condition is not None:
            mask = mask & condition
        candidates = np.flatnonzero(mask)
        order = np.argsort(-scores[candidates], kind="stable")[:limit]
        return candidates[order].tolist()

    def make_weights(self, indices) -> np.ndarray:
        weights = np.zeros(self.n_codes, dtype=np.float64)
        indices = list(indices)
        if indices:
            weights[indices] = 1.0 / len(indices)
        return weights

    def step(self, signal_idx: int) -> None:
        self.trade = True
        pct = self.market.pct[signal_idx]
        delist = (self.market.delist[signal_idx]
                  if self.market.delist is not None else np.zeros(self.n_codes, dtype=bool))

        keep = {i for i in self.held
                if not delist[i] and np.isfinite(pct[i]) and pct[i] >= self.low}

        slots = self.top_k - len(keep)
        if slots > 0:
            condition = ~delist & np.isfinite(pct) & (pct >= self.high)
            for lag in range(1, self.persist + 1):
                previous = self.market.pct[max(signal_idx - lag, 0)]
                condition = condition & np.isfinite(previous) & (previous >= self.high)
            fresh = [i for i in self.pick(signal_idx, slots + len(keep), condition)
                     if i not in keep]
            for i in fresh[:slots]:
                keep.add(i)

        self.held = keep
        self.apply(self.make_weights(sorted(keep)))


COST_MIN = 5
COST_COMMISION_RATE = 0.0003
COST_TRANS_RATE = 0.00001
COST_SLIPPAGE_RATE = 0.0005  # 单边固定滑点率（冲击成本之外）
COST_IMPACT_COEF = 0.01      # 平方根冲击成本系数：coef × sqrt(成交额 / ADV)
COST_IMPACT_CAP = 0.05       # 单笔冲击成本率上限
LOT_SIZE = 100               # A 股 1 手股数
OTHRE_RATE = 0.003  # 旧口径其他费率，保留兼容
COST_RATE = 0.0015  # 旧口径单边综合费率，仅用于展示/敏感度参考
# 印花税与过户费的 PIT 生效日（前者仅卖出，后者买卖双向）
STAMP_DUTY_HISTORY = ((dt.date(2023, 8, 28), 0.0005),
                      (dt.date(2008, 9, 19), 0.001))
TRANS_RATE_HISTORY = ((dt.date(2022, 4, 29), 0.00001),
                      (dt.date(2015, 8, 1), 0.00002))
DEFAULT_CAPITAL = 100_000.0  # 最低佣金与整手约束换算所需的组合初始资金


def rate_on(day: dt.date, history: tuple[tuple[dt.date, float], ...],
             fallback: float) -> float:
    """按日期取已生效的费率；早于所有生效日时用 fallback。"""
    for start, rate in history:
        if day >= start:
            return rate
    return fallback


@dataclass
class TradingCostModel:
    """交易成本模型：佣金、过户费、印花税、固定滑点与平方根冲击成本。

    冲击成本按单票成交额占其信号日 ADV（过去 ``ADV_WINDOW`` 日成交额均值，
    千元）的比例估算：``impact_rate_i = min(impact_coef × sqrt(participation_i),
    max_impact_rate)``；ADV 缺失按 100% 参与率保守处理。
    """

    commission_rate: float = COST_COMMISION_RATE
    min_commission: float = COST_MIN
    stamp_duty: float | None = None
    trans_rate: float | None = None
    slippage_rate: float = COST_SLIPPAGE_RATE
    impact_coef: float = COST_IMPACT_COEF
    max_impact_rate: float = COST_IMPACT_CAP

    def __post_init__(self) -> None:
        values = (self.commission_rate, self.min_commission, self.slippage_rate,
                  self.impact_coef, self.max_impact_rate)
        if any(value < 0 for value in values):
            raise ValueError("交易费率与冲击成本参数不能为负")

    def effective_rates(self, day: dt.date) -> tuple[float, float]:
        """返回交易日的印花税（卖出）与过户费率（双向）。"""
        stamp = (self.stamp_duty if self.stamp_duty is not None
                 else rate_on(day, STAMP_DUTY_HISTORY, 0.001))
        trans = (self.trans_rate if self.trans_rate is not None
                 else rate_on(day, TRANS_RATE_HISTORY, 0.00002))
        return float(stamp), float(trans)

    def estimate(self, nav_value: float, delta: np.ndarray,
                 adv: np.ndarray | None, day: dt.date) -> dict[str, float]:
        """估算单日交易成本（占组合净值比例）及分项。

        Args:
            nav_value: 成交前组合总市值（元），需为正。
            delta: 当日各股票权重变化（成交后权重 - 成交前权重）。
            adv: 信号日各股票 ADV（千元），None 表示不计冲击成本。
            day: 成交日，用于取 PIT 印花税/过户费率。

        Returns:
            含 ``fee`` / ``slippage`` / ``impact`` / ``cost`` 及买卖换手
            ``buy_turn`` / ``sell_turn`` 的字典，均为占净值比例。
        """
        zeros = {"fee": 0.0, "slippage": 0.0, "impact": 0.0, "cost": 0.0,
                 "buy_turn": 0.0, "sell_turn": 0.0}
        if nav_value <= 0:
            return zeros
        delta = np.asarray(delta, dtype=np.float64)
        buy_turn = float(np.maximum(delta, 0.0).sum())
        sell_turn = float(np.maximum(-delta, 0.0).sum())
        if buy_turn + sell_turn <= 0:
            return zeros
        stamp, trans = self.effective_rates(day)
        buy_fee = 0.0
        if buy_turn > 0:
            buy_fee = (max(buy_turn * nav_value * self.commission_rate,
                           self.min_commission)
                       + buy_turn * nav_value * trans)
        sell_fee = 0.0
        if sell_turn > 0:
            sell_fee = (max(sell_turn * nav_value * self.commission_rate,
                            self.min_commission)
                        + sell_turn * nav_value * (stamp + trans))
        fee = (buy_fee + sell_fee) / nav_value
        traded = np.abs(delta) * nav_value
        slippage = float(traded.sum() * self.slippage_rate) / nav_value
        impact = 0.0
        if adv is not None and self.impact_coef > 0 and traded.sum() > 0:
            adv = np.asarray(adv, dtype=np.float64)
            valid = np.isfinite(adv) & (adv > 0)
            participation = np.ones_like(traded)
            participation[valid] = traded[valid] / (adv[valid] * 1000.0)
            impact_rate = np.minimum(
                self.impact_coef * np.sqrt(np.maximum(participation, 0.0)),
                self.max_impact_rate)
            impact = float((traded * impact_rate).sum()) / nav_value
        return {"fee": fee, "slippage": slippage, "impact": impact,
                "cost": fee + slippage + impact,
                "buy_turn": buy_turn, "sell_turn": sell_turn}


class Backtester:
    """回测引擎：成交模拟、费用、整手约束与仓位叠加。

    仓位叠加：趋势（``trend_window/trend_exit/trend_low``）、回撤刹车
    （``dd_trigger/dd_brake/dd_release``）、波动目标（``vol_target``）。
    ``risk_model`` 需实现 ``reweight(k, weights, alpha)``；``alpha_score``
    为 (T, N) 矩阵。``stamp_duty``/``trans_rate`` 为 None 时按日期取 PIT 值。
    ``lot_size`` > 0 且行情含未复权开盘价时，买卖按整手股数取整；否则退回
    连续权重成交。``slippage_rate``/``impact_coef`` 控制交易执行成本。
    """

    def __init__(self, market: Market, scheme: RebalanceScheme,
                 commission_rate: float = COST_COMMISION_RATE,
                 min_commission: float = COST_MIN,
                 stamp_duty: float | None = None,
                 trans_rate: float | None = None,
                 capital: float = DEFAULT_CAPITAL,
                 slippage_rate: float = COST_SLIPPAGE_RATE,
                 impact_coef: float = COST_IMPACT_COEF,
                 max_impact_rate: float = COST_IMPACT_CAP,
                 lot_size: int = LOT_SIZE,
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
        self.commission_rate = commission_rate
        self.min_commission = min_commission
        self.stamp_duty = stamp_duty
        self.trans_rate = trans_rate
        self.capital = float(capital)
        if self.capital <= 0:
            raise ValueError("capital 必须为正")
        self.slippage_rate = float(slippage_rate)
        self.impact_coef = float(impact_coef)
        self.max_impact_rate = float(max_impact_rate)
        self.lot_size = int(lot_size)
        if self.lot_size < 0:
            raise ValueError("lot_size 不能为负，0 表示关闭整手约束")
        self.cost_model = TradingCostModel(
            commission_rate=self.commission_rate,
            min_commission=self.min_commission,
            stamp_duty=self.stamp_duty,
            trans_rate=self.trans_rate,
            slippage_rate=self.slippage_rate,
            impact_coef=self.impact_coef,
            max_impact_rate=self.max_impact_rate)
        self.trend_window = trend_window
        self.trend_low = trend_low
        self.trend_exit = trend_exit
        self.risk_model = risk_model
        if alpha_score is not None:
            alpha_score = np.asarray(alpha_score, dtype=np.float64)
            expected = (len(market.dates), len(market.codes))
            if alpha_score.shape != expected:
                raise ValueError(
                    f"alpha_score 形状应为 {expected}，实际 {alpha_score.shape}")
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
        self.raw_history: list[float] = []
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
        self.trend_position = 1.0
        self.drawdown_position = 1.0
        self.nav_value = 1.0
        self.nav_history: list[float] = []
        self.peak_known = 1.0

    def position(self, signal_idx: int) -> float:
        """基准过去 trend_window 日累计收益低于 trend_exit 时降到 trend_low，
        回到 0 以上恢复满仓，中间带维持原仓位；trend_exit 为 None 时无迟滞。"""
        if self.bench is None:
            return 1.0
        lo = max(0, signal_idx - self.trend_window)
        if signal_idx - lo < self.trend_min_days:
            return self.trend_position
        window = self.bench[lo:signal_idx]
        r = float(np.prod(1.0 + window) - 1.0) if window.size else 0.0
        if self.trend_exit is None:
            return 1.0 if r > 0 else self.trend_low
        if self.trend_position == 1.0 and r < self.trend_exit:
            self.trend_position = self.trend_low
        elif self.trend_position != 1.0 and (
                r > 0 or (self.rebuy_return > 0 and signal_idx >= 1
                          and self.bench[signal_idx - 1] > self.rebuy_return)):
            self.trend_position = 1.0
        return self.trend_position

    def fill_orders(self, target: np.ndarray, prev: np.ndarray,
                    signal_idx: int, nav_value: float | None = None) -> np.ndarray:
        """按成交日开盘已知的可买/可卖标记模拟成交，返回实际权重。

        ``signal_idx`` 为成交日；``buyable``/``sellable`` 只表达开盘时的成交
        可行性（停牌、开盘涨跌停、退市等），不能使用当日 high/low/close 等
        收盘后才知道的信息；ST 等策略偏好已由选股层处理。退市整理期股票
        强制清零目标并清算。
        提供 ``nav_value`` 且行情含 ``raw_open`` 时按整手股数取整。
        """
        target = np.array(target, dtype=np.float64, copy=True)
        if self.market.delist is not None:
            target[self.market.delist[signal_idx]] = 0.0
        forced = (self.market.delist[signal_idx]
                  if self.market.delist is not None
                  else np.zeros(target.shape, dtype=bool))
        can_sell = self.market.sellable[signal_idx] | forced
        can_buy = self.market.buyable[signal_idx]
        price = (self.market.raw_open[signal_idx]
                 if self.market.raw_open is not None else None)
        if (self.lot_size > 0 and nav_value is not None
                and nav_value > 0 and price is not None):
            return self.fill_orders_lots(target, prev, nav_value,
                                         can_buy, can_sell, price)
        actual = prev.copy()
        for i in np.flatnonzero((target < actual) & can_sell):
            actual[i] = target[i]
        cash = max(0.0, 1.0 - float(actual.sum()))
        buy = (target > actual) & can_buy
        desired = np.where(buy, target - actual, 0.0)
        need = float(desired.sum())
        if need > cash:
            desired *= cash / need if need > 0 else 0.0
        return actual + desired

    def fill_orders_lots(self, target: np.ndarray, prev: np.ndarray,
                         nav_value: float, can_buy: np.ndarray,
                         can_sell: np.ndarray, price: np.ndarray) -> np.ndarray:
        """整手约束下的成交模拟：先按整手卖出，再在可用现金内按整手买入。"""
        lot_value = np.asarray(price, dtype=np.float64) * self.lot_size
        valid = np.isfinite(lot_value) & (lot_value > 0)
        safe_lot = np.where(valid, lot_value, 1.0)
        cur_lots = np.where(
            valid, np.rint(np.maximum(prev, 0.0) * nav_value / safe_lot), 0
        ).astype(np.int64)
        target_lots = np.where(
            valid, np.rint(np.maximum(target, 0.0) * nav_value / safe_lot), 0
        ).astype(np.int64)
        new_lots = cur_lots.copy()
        sell_mask = valid & can_sell & (target_lots < cur_lots)
        new_lots[sell_mask] = target_lots[sell_mask]
        out = prev.copy()
        out[valid] = new_lots[valid] * lot_value[valid] / nav_value
        out[~valid] = prev[~valid]
        cash = max(0.0, 1.0 - float(out.sum()))
        buy_mask = valid & can_buy & (target_lots > new_lots)
        extra_lots = np.where(buy_mask, target_lots - new_lots, 0).astype(np.int64)
        need = float((extra_lots[valid] * lot_value[valid]).sum()) / nav_value
        if need > cash and need > 0:
            scale = cash / need
            extra_lots = np.floor(extra_lots.astype(np.float64) * scale).astype(np.int64)
        new_lots = new_lots + extra_lots
        out[valid] = new_lots[valid] * lot_value[valid] / nav_value
        return out

    @staticmethod
    def drift_weights(weights: np.ndarray, ret: np.ndarray,
                      cost: float = 0.0) -> np.ndarray:
        """按当日收益与费用把权重标记到市值，现金权重按同一分母调整。"""
        port = float(np.dot(weights, ret))
        denom = 1.0 + port - cost
        if denom <= 1e-12:
            return weights.copy()
        return weights * (1.0 + ret) / denom

    def run(self, start: dt.date, end: dt.date) -> pl.DataFrame:
        dates = self.market.dates
        valid = [k for k, d in enumerate(dates)
                 if start <= d <= end and k + 2 < len(dates)]
        if not valid:
            raise ValueError("窗口内没有足够交易日")

        ret = np.where(np.isfinite(self.market.ret), self.market.ret, 0.0)
        excess = np.where(np.isfinite(self.market.excess), self.market.excess, 0.0)

        self.scheme.reset()
        self.trend_position = 1.0
        self.drawdown_position = 1.0
        self.nav_value = 1.0
        self.nav_history = []
        self.peak_known = 1.0
        self.raw_history = []
        records = []
        prev = np.zeros(len(self.market.codes), dtype=np.float64)
        for k in valid:
            self.scheme.turnover = 0.0
            self.scheme.step(k)
            trade = getattr(self.scheme, "trade", True)
            if trade:
                target = self.scheme.weights
                if self.risk_model is not None and target.any():
                    alpha = (self.alpha_score[k]
                             if self.alpha_score is not None else None)
                    target = self.risk_model.reweight(k, target, alpha)
            else:
                # 非调仓日：持有漂移后的实际权重，不对旧目标补单
                target = prev.copy()
            raw_gross = float(np.dot(target, ret[k + 1]))
            pos = self.position(k)
            if self.dd_trigger is not None:
                known_nav = (self.nav_history[-2]
                             if len(self.nav_history) >= 2 else 1.0)
                self.peak_known = max(self.peak_known, known_nav)
                drawdown = known_nav / self.peak_known - 1.0
                if self.drawdown_position == 1.0 and drawdown < -self.dd_trigger:
                    self.drawdown_position = self.dd_brake
                elif self.drawdown_position < 1.0 and drawdown > -self.dd_release:
                    self.drawdown_position = 1.0
                pos *= self.drawdown_position
            known_raw = self.raw_history[:-1]
            if self.vol_target > 0 and len(known_raw) >= self.vol_window:
                realized = float(np.std(known_raw[-self.vol_window:], ddof=1))
                pos *= min(1.0, self.vol_target / max(realized * np.sqrt(252), 1e-6))
            target = target * pos
            nav_value = self.capital * self.nav_value
            weights = self.fill_orders(target, prev, k + 1, nav_value)
            self.scheme.reconcile(weights)
            self.scheme.record(dates[k], weights)
            delta = weights - prev
            adv = self.market.adv[k] if self.market.adv is not None else None
            cost_info = self.cost_model.estimate(
                nav_value, delta, adv, dates[k + 1])
            cost = cost_info["cost"]
            turnover = 0.5 * (cost_info["buy_turn"] + cost_info["sell_turn"])
            gross = float(np.dot(weights, ret[k + 1]))
            records.append({
                "trade_date": dates[k],
                "gross": gross,
                # 满仓等权市场同期收益；net_excess 则是按实际仓位缩放的市场基准
                "benchmark": (float(self.market.bench[k + 1])
                              if self.market.bench is not None else 0.0),
                "gross_excess": float(np.dot(weights, excess[k + 1])),
                "fee": cost_info["fee"],
                "slippage": cost_info["slippage"],
                "impact": cost_info["impact"],
                "cost": cost,
                "turnover": turnover,
                "scheme_turnover": self.scheme.turnover,
                "position": pos,
                "invested": float(weights.sum()),
                "holdings": int((weights > 0).sum()),
            })
            # 收盘后按当日收益与费用把权重标记到市值，作为下一交易日的实际持仓
            prev = self.drift_weights(weights, ret[k + 1], cost)
            self.scheme.reconcile(prev)
            self.raw_history.append(raw_gross)
            self.nav_value *= (1.0 + gross - cost)
            self.nav_history.append(self.nav_value)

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
            "cost_annual": float(frame["cost"].mean() * 252.0),
            "slippage_annual": (float(frame["slippage"].mean() * 252.0)
                                if "slippage" in frame.columns else 0.0),
            "impact_annual": (float(frame["impact"].mean() * 252.0)
                              if "impact" in frame.columns else 0.0),
            "position_mean": (float(frame["position"].mean())
                              if "position" in frame.columns else 1.0),
            "invested_mean": (float(frame["invested"].mean())
                              if "invested" in frame.columns else 1.0),
            "holdings_mean": float(frame["holdings"].mean()),
            "holdings_min": int(frame["holdings"].min()),
            "holdings_max": int(frame["holdings"].max()),
        }


def run_scheme(scheme: RebalanceScheme, start: dt.date, end: dt.date,
               commission_rate: float = COST_COMMISION_RATE,
               trend_window: int = 0,
               trend_low: float = 0.5, trend_exit: float | None = -0.02,
               risk_model=None, alpha_score: np.ndarray | None = None,
               dd_trigger: float | None = None, dd_brake: float = 0.5,
               dd_release: float | None = None,
               vol_target: float = 0.0, vol_window: int = 60,
               rebuy_return: float = 0.0, trend_min_days: int = 0,
               weight_path: Path | None = None,
               capital: float = DEFAULT_CAPITAL,
               slippage_rate: float = COST_SLIPPAGE_RATE,
               impact_coef: float = COST_IMPACT_COEF,
               max_impact_rate: float = COST_IMPACT_CAP,
               lot_size: int = LOT_SIZE
               ) -> tuple[pl.DataFrame, dict]:
    """用任意调仓规则跑回测，返回逐日明细与绩效汇总。"""
    backtest = Backtester(scheme.market, scheme,
                          commission_rate=commission_rate,
                          capital=capital,
                          slippage_rate=slippage_rate,
                          impact_coef=impact_coef,
                          max_impact_rate=max_impact_rate,
                          lot_size=lot_size,
                          trend_window=trend_window, trend_low=trend_low,
                          trend_exit=trend_exit, risk_model=risk_model,
                          alpha_score=alpha_score, dd_trigger=dd_trigger,
                          dd_brake=dd_brake, dd_release=dd_release,
                          vol_target=vol_target, vol_window=vol_window,
                          rebuy_return=rebuy_return,
                          trend_min_days=trend_min_days,
                          weight_path=weight_path)
    frame = backtest.run(start, end)
    return frame, backtest.summarize(frame)


def buffer_eval(
    predictions: pl.DataFrame,
    k: int = 50,
    high: float = BUFFER_HIGH,
    low: float = BUFFER_LOW,
    size_q_lo: float | None = SIZE_Q_LO,
    size_q_hi: float | None = SIZE_Q_HI,
    min_ff_cap_yi: float | None = None,
    min_adv_yi: float | None = None,
    commission_rate: float = COST_COMMISION_RATE,
    trend_window: int = 20,
    trend_low: float = 0.5,
    trend_exit: float | None = -0.02,
    rebuy_return: float = 0.0,
    trend_min_days: int = 0,
    weight_path: Path | None = None,
    capital: float = DEFAULT_CAPITAL,
    slippage_rate: float = COST_SLIPPAGE_RATE,
    impact_coef: float = COST_IMPACT_COEF,
    max_impact_rate: float = COST_IMPACT_CAP,
    lot_size: int = LOT_SIZE,
    exclude_st: bool = True,
) -> dict:
    """缓冲调仓组合的绩效块：逐日盯市，受每日市值分位与绝对市值/ADV 过滤约束。"""
    pred = predictions.select(["trade_date", "stock_code", "score"])
    start = pred["trade_date"].min()
    end = pred["trade_date"].max()
    rets = ReturnLoader(start, end).frame()
    market = build_market(pred, rets)
    scheme = BufferScheme(
        market, k, high, low,
        size_filter=UniverseFilter(
            size_q_lo=size_q_lo, size_q_hi=size_q_hi,
            min_ff_cap_yi=min_ff_cap_yi, min_adv_yi=min_adv_yi,
            exclude_st=exclude_st))
    backtest = Backtester(market, scheme,
                          commission_rate=commission_rate,
                          capital=capital,
                          slippage_rate=slippage_rate,
                          impact_coef=impact_coef,
                          max_impact_rate=max_impact_rate,
                          lot_size=lot_size,
                          trend_window=trend_window, trend_low=trend_low,
                          trend_exit=trend_exit,
                          rebuy_return=rebuy_return,
                          trend_min_days=trend_min_days,
                          weight_path=weight_path)
    return backtest.summarize(backtest.run(start, end))
