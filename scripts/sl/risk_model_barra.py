"""Barra 风格风险模型。

风格因子：Size、Beta、Momentum、ResidualVol、NonlinearSize、BookToPrice、
EarningsYield、SalesToPrice、DividendYield、Liquidity、Growth，外加行业哑变量。
t 日暴露只使用 t 日收盘前可知的数据，横截面回归的目标是 t+1 日收益，与 backtest 的
open[t+1] 入场、open[t+2] 出场口径一致。

1. 计算精度一律保持float64；
2. 原始数据单位处理保持数据契约与因子面板处理保持一致
用法：
  e:/code/venv/Scripts/python.exe scripts/sl/risk_model_barra.py
  e:/code/venv/Scripts/python.exe scripts/sl/risk_model_barra.py --start 2020-01-01 --optimize
  e:/code/venv/Scripts/python.exe scripts/sl/risk_model_barra.py \
      --start 2024-01-01 --end 2024-06-30 --weights weights.pkl
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import pickle
import sys
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from numba import njit

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.parse import ORIGIN_DB
from scripts.data.utils import MAINBOARD_PREFIX

logger = logging.getLogger("risk_model")
STYLE = ["Size", "Beta", "Momentum", "ResidualVol", "NonlinearSize",
         "BookToPrice", "EarningsYield", "SalesToPrice", "DividendYield",
         "Liquidity", "Growth"]

UNIVERSE_DEMEAN = {"Size", "NonlinearSize", "Beta"}
TRADING_DAYS = 252
WINSOR = 3.0
MIN_BETA_OBS = 120
MIN_STOCKS = 200
SKIP_DAYS = 21
SHRINK_K = 40
EIGEN_SHRINK = 0.5
VOL_CEILING = 2.0


def load_panel(start: dt.date, end: dt.date, db: Path = ORIGIN_DB) -> pl.DataFrame:
    """读取行情、股本、估值与行业，只保留主板且行业非空的股票。"""
    con = duckdb.connect(str(db), read_only=True)
    query="""
    SELECT stock_code,
        date AS trade_date,
        open * adj_factor AS open,
        close * total_share AS cap,
        close * adj_factor AS close,
        volume / 10 AS volume,
        pe_ttm, pb, ps_ttm, dv_ttm,
        free_float_share, total_share,
        industry_lvl2 AS industry,
    FROM stock_daily
    WHERE date BETWEEN ? and ?
    """
    frame = con.execute(query, [start, end]).pl()
    # frame = con.execute(
    #     "SELECT stock_code, CAST(date AS DATE) AS trade_date,"
    #     " open, close, adj_factor, volume,"
    #     " pe_ttm, pb, ps_ttm, dv_ttm,"
    #     " total_share, free_float_share, industry_lvl2"
    #     " FROM stock_daily WHERE date BETWEEN ? AND ?",
    #     [start, end]).pl()
    con.close()
    return frame.filter(
        pl.col("stock_code").str.slice(0, 3).is_in(MAINBOARD_PREFIX),
        pl.col("industry").is_not_null(),
        pl.col("open") > 0, pl.col("close") > 0,
    )

def load_weights(path: Path):
    """从 pickle 文件读取组合权重。

    支持 ``(N,)`` / ``(T, N)`` ndarray，或含
    ``trade_date`` / ``stock_code`` / ``weight`` 的长表 DataFrame。
    """
    with Path(path).open("rb") as file:
        return pickle.load(file)


def save_weights(weights, path: Path) -> None:
    """把组合权重写入 pickle，供 :func:`load_weights` 读取。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(weights, file)


def _as_date(value):
    """把 datetime / 时间戳 / ISO 字符串统一成 date。"""
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, str):
        return dt.date.fromisoformat(value[:10])
    return value


def ffill_column(values: np.ndarray) -> np.ndarray:
    """按列前值填充，保留上市前的空值。"""
    idx = np.where(np.isfinite(values), np.arange(values.shape[0])[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return values[idx, np.arange(values.shape[1])]


@njit(cache=True, inline="always")
def _select(a, n, k):
    """a[:n] 中第 k 小的值（0-based），原地分区。"""
    lo = 0
    hi = n - 1
    while lo < hi:
        pivot = a[(lo + hi) >> 1]
        i = lo
        j = hi
        while i <= j:
            while a[i] < pivot:
                i += 1
            while a[j] > pivot:
                j -= 1
            if i <= j:
                tmp = a[i]
                a[i] = a[j]
                a[j] = tmp
                i += 1
                j -= 1
        if k <= j:
            hi = j
        elif k >= i:
            lo = i
        else:
            return a[k]
    return a[k]


@njit(cache=True, inline="always")
def _median(a, n):
    """a[:n] 的中位数，原地分区。"""
    k = n // 2
    if n % 2:
        return _select(a, n, k)
    _select(a, n, k)
    top = a[0]
    for i in range(1, k):
        if a[i] > top:
            top = a[i]
    return 0.5 * (top + a[k])


@njit(cache=True, boundscheck=False)
def _standardize_rows(x, code, cap, ok, rows, out, ind_mean, n_ind,
                      winsor, min_stocks, demean_industry):
    """逐行缩尾、去均值并标准化的 numba 内核。"""
    n = x.shape[1]
    vals = np.empty(n, dtype=np.float64)
    dev = np.empty(n, dtype=np.float64)
    wsum = np.zeros(n_ind, dtype=np.float64)
    ssum = np.zeros(n_ind, dtype=np.float64)
    isum = np.zeros(n_ind, dtype=np.float64)
    for r in range(rows.size):
        t = rows[r]
        n_ok = 0
        for j in range(n):
            if ok[t, j]:
                vals[n_ok] = x[t, j]
                n_ok += 1
        if n_ok < min_stocks:
            continue
        med = _median(vals, n_ok)
        for j in range(n_ok):
            dev[j] = abs(vals[j] - med)
        mad = _median(dev, n_ok) * 1.4826
        lo = med - winsor * mad
        hi = med + winsor * mad
        clipped = mad > 1e-12

        for i in range(n_ind):
            wsum[i] = 0.0
            ssum[i] = 0.0
        for j in range(n):
            if ok[t, j]:
                c = int(code[t, j])
                xv = x[t, j]
                if clipped:
                    if xv < lo:
                        xv = lo
                    elif xv > hi:
                        xv = hi
                wsum[c] += cap[t, j]
                ssum[c] += cap[t, j] * xv

        if demean_industry:
            mean_all = 0.0
        else:
            tot_w = 0.0
            tot_s = 0.0
            for i in range(n_ind):
                tot_w += wsum[i]
                tot_s += ssum[i]
            mean_all = tot_s / tot_w

        var_sum = 0.0
        w_sum = 0.0
        for i in range(n_ind):
            isum[i] = 0.0
        for j in range(n):
            if ok[t, j]:
                c = int(code[t, j])
                xv = x[t, j]
                if clipped:
                    if xv < lo:
                        xv = lo
                    elif xv > hi:
                        xv = hi
                if demean_industry and wsum[c] > 0:
                    z = xv - ssum[c] / wsum[c]
                else:
                    z = xv - mean_all
                var_sum += cap[t, j] * z * z
                w_sum += cap[t, j]
                isum[c] += cap[t, j] * z

        std = np.sqrt(var_sum / w_sum)
        inv = 1.0 / std if std > 1e-12 else 1.0

        for j in range(n):
            c = int(code[t, j])
            if c < 0:
                out[t, j] = np.nan
                continue
            xv = x[t, j]
            if clipped:
                if xv < lo:
                    xv = lo
                elif xv > hi:
                    xv = hi
            if demean_industry and wsum[c] > 0:
                out[t, j] = (xv - ssum[c] / wsum[c]) * inv
            else:
                out[t, j] = (xv - mean_all) * inv
        for i in range(n_ind):
            ind_mean[t, i] = isum[i] * inv / wsum[i] if wsum[i] > 0 else 0.0


def _cumsum(array: np.ndarray) -> np.ndarray:
    """返回长度 T+1 的前缀和，首行为零。"""
    out = np.zeros((array.shape[0] + 1,) + array.shape[1:], dtype=np.float64)
    np.cumsum(array, axis=0, out=out[1:])
    return out


def _window(cs: np.ndarray, window: int) -> np.ndarray:
    """前缀和转成 t 日窗口 [t-window+1, t] 的和。"""
    total = cs.shape[0] - 1
    out = np.full((total,) + cs.shape[1:], np.nan, dtype=np.float64)
    if total >= window:
        out[window - 1:] = cs[window:] - cs[:total - window + 1]
    return out


def window_sum(values: np.ndarray, valid: np.ndarray, window: int) -> np.ndarray:
    """逐列对 valid 为真的元素求滑动和。"""
    return _window(_cumsum(np.where(valid, values, 0.0)), window)


def window_count(valid: np.ndarray, window: int) -> np.ndarray:
    """逐列求滑动窗口内的有效观测数。"""
    return _window(_cumsum(valid.astype(np.float64)), window)


def rolling_std(values: np.ndarray, window: int, min_obs: int = MIN_BETA_OBS) -> np.ndarray:
    """逐列滑动标准差，有效观测不足 min_obs 时返回 NaN。"""
    ok = np.isfinite(values)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = window_count(ok, window)
        s1 = window_sum(values, ok, window)
        s2 = window_sum(values * values, ok, window)
        valid = n >= min_obs
        mean = np.where(valid, s1 / n, np.nan)
        var = np.where(valid, s2 / n - mean * mean, np.nan)
    return np.sqrt(np.maximum(var, 0.0))


def ewma_cov(factor: np.ndarray, end: int, halflife: int, lag: int = 2) -> np.ndarray:
    """因子收益的 EWMA 协方差，附 Newey-West 自相关修正；end 为最后一个可用日。"""
    window = factor[: end + 1]
    window = window[np.isfinite(window).all(axis=1)]
    if window.shape[0] < 20:
        return np.full((factor.shape[1],) * 2, np.nan)
    n = window.shape[0]
    weights = 0.5 ** ((n - 1 - np.arange(n)) / halflife)
    weights /= weights.sum()
    centered = window - weights @ window
    cov = (centered * weights[:, None]).T @ centered
    for l in range(1, lag + 1):
        overlap = (centered[l:] * weights[: n - l, None]).T @ centered[: n - l]
        cov += (1.0 - l / (lag + 1)) * (overlap + overlap.T)
    return cov


def ewma_var(values: np.ndarray, end: int, halflife: int) -> np.ndarray:
    """逐列的特异方差 EWMA，缺失日沿用上一期估计。"""
    lam = 0.5 ** (1.0 / halflife)
    state = np.full(values.shape[1], np.nan)
    for t in range(end + 1):
        v = values[t].astype(np.float64)
        ok = np.isfinite(v)
        blended = np.where(np.isfinite(state), lam * state + (1 - lam) * v, v)
        state = np.where(ok, blended, state)
    return state

def ewma_var_at(values: np.ndarray, ends, halflife: int) -> np.ndarray:
    """在升序的多个 end 上返回特异方差 EWMA，单次前向扫描。"""
    lam = 0.5 ** (1.0 / halflife)
    state = np.full(values.shape[1], np.nan)
    out = np.full((len(ends), values.shape[1]), np.nan)
    k = 0
    for t in range(int(ends[-1]) + 1):
        v = values[t].astype(np.float64)
        ok = np.isfinite(v)
        blended = np.where(np.isfinite(state), lam * state + (1 - lam) * v, v)
        state = np.where(ok, blended, state)
        while k < len(ends) and ends[k] == t:
            out[k] = state
            k += 1
    return out


def psd_project(matrix: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """特征值截断，把协方差矩阵投影到半正定。"""
    value, vector = np.linalg.eigh((matrix + matrix.T) / 2.0)
    return (vector * np.maximum(value, floor)) @ vector.T

def eigen_adjust(cov: np.ndarray, shrink: float = EIGEN_SHRINK) -> np.ndarray:
    """低于均值的特征值向均值收缩，缩放后保持协方差矩阵的迹。"""
    value, vector = np.linalg.eigh((cov + cov.T) / 2.0)
    mean = value.mean()
    adjusted = np.where(value < mean, value + shrink * (mean - value), value)
    adjusted *= value.sum() / adjusted.sum()
    return (vector * np.maximum(adjusted, 1e-12)) @ vector.T


def volatility_adjust(cov: np.ndarray, factor: np.ndarray, end: int,
                      window: int = TRADING_DAYS,
                      ceiling: float = VOL_CEILING) -> np.ndarray:
    """近期因子收益的偏误统计量，只上调协方差。"""
    recent = factor[max(0, end - window + 1): end + 1]
    recent = recent[np.isfinite(recent).all(axis=1)]
    if recent.shape[0] < 60:
        return cov
    stat = np.einsum("ij,jk,ik->i", recent, np.linalg.pinv(cov), recent)
    scale = np.sqrt(np.mean(stat) / cov.shape[0])
    return cov * float(np.clip(scale, 1.0, ceiling)) ** 2


class MarketPanel:
    """行情长表的矩阵化视图，供风险模型按 (日期, 代码) 取数。"""

    def __init__(self, frame: pl.DataFrame, start: dt.date):
        self.frame = frame
        self.dates = sorted(frame["trade_date"].unique().to_list())
        self.codes = sorted(frame["stock_code"].unique().to_list())
        self.build_rows = [i for i, d in enumerate(self.dates) if d >= start]
        self.date_index = pl.DataFrame({"trade_date": self.dates}).with_row_index("_i")
        self.code_index = pl.DataFrame({"stock_code": self.codes}).with_row_index("_j")

    def grid(self, column: str, fill=float("nan"), dtype=np.float64,
             frame: pl.DataFrame | None = None) -> np.ndarray:
        """把长表列铺成 (T, N) 矩阵，缺失填 fill；frame 缺省用面板自身。"""
        source = self.frame if frame is None else frame
        joined = (source.select(["trade_date", "stock_code", column])
                  .join(self.date_index, on="trade_date", how="inner")
                  .join(self.code_index, on="stock_code", how="inner"))
        out = np.full((len(self.dates), len(self.codes)), fill, dtype=dtype)
        out[joined["_i"].to_numpy(), joined["_j"].to_numpy()] = (
            joined[column].to_numpy().astype(dtype))
        return out

    def industry_grid(self) -> tuple[np.ndarray, list[str]]:
        """把行业字符串映射为整数编码，返回 (T, N) 编码矩阵与行业名列表。"""
        names = sorted(self.frame["industry"].unique().to_list())
        mapping = {name: i for i, name in enumerate(names)}
        coded = self.frame.with_columns(
            pl.col("industry").replace_strict(mapping, return_dtype=pl.Int16)
            .alias("ind_code"))
        return self.grid("ind_code", fill=-1, dtype=np.int16, frame=coded), names


class BarraRiskModel:
    """Barra 风格风险模型：暴露构造、横截面回归、因子协方差与特异风险。

    window 为贝塔与波动率的滚动窗口（交易日），halflife 为因子协方差的 EWMA 半衰期。
    """

    def __init__(self, panel: MarketPanel, window: int = TRADING_DAYS,
                 halflife: int = 90):
        self.panel = panel
        self.window = window
        self.halflife = halflife
        self.rows = panel.build_rows
        self.ind, self.industries = panel.industry_grid()
        self.cap = None
        self.exposure = None
        self.ind_mean = None
        self.factor = None
        self.resid_var = None
        self.r2 = None
        self.optimizer = None
        self.names = self.industries + STYLE

    def load(self) -> None:
        """装载价格、市值、换手、估值与次日收益矩阵。"""
        panel = self.panel
        self.open_px = panel.grid("open")
        self.cap = panel.grid("cap")
        # self.open_px = (panel.grid("open")
        #                 * panel.grid("adj_factor"))
        # self.cap = (panel.grid("total_share")
        #             * panel.grid("close"))
        free_share = panel.grid("free_float_share")
        volume = panel.grid("volume")
        self.turnover = np.where(free_share > 0, volume / free_share / 100.0, np.nan)

        pe = panel.grid("pe_ttm")
        pb = panel.grid("pb")
        ps = panel.grid("ps_ttm")
        dv = panel.grid("dv_ttm")
        self.ep = np.where(pe > 0, 1.0 / pe, np.nan)
        self.bp = np.where(pb > 0, 1.0 / pb, np.nan)
        self.sp = np.where(ps > 0, 1.0 / ps, np.nan)
        self.dv = dv
        del pe, pb, ps

        filled = ffill_column(self.open_px)
        ret = np.full_like(filled, np.nan)
        ret[:-1] = filled[1:] / filled[:-1] - 1.0
        self.forward = np.full_like(ret, np.nan)
        self.forward[:-1] = ret[1:]

    def build_exposures(self) -> dict[str, np.ndarray]:
        """构造 t 日收盘可得的原始风格因子。"""
        total = self.open_px.shape[0]
        ret = np.full_like(self.open_px, np.nan, dtype=np.float64)
        ret[:-1] = self.open_px[1:] / self.open_px[:-1] - 1.0
        known = np.full_like(ret, np.nan, dtype=np.float64)
        known[1:] = ret[:-1]

        weights = np.where(np.isfinite(ret) & np.isfinite(self.cap), self.cap, 0.0)
        mkt = np.nansum(np.where(np.isfinite(ret), ret, 0.0) * weights, axis=1)
        mkt = mkt / np.maximum(weights.sum(axis=1), 1e-12)
        mkt_known = np.full(total, np.nan)
        mkt_known[1:] = mkt[:-1]
        del weights, mkt

        beta, resid = self._beta(known, mkt_known)
        momentum = self._momentum(ret)
        del known

        roe = np.where((self.ep > 0) & (self.bp > 0), self.ep / self.bp, np.nan)
        growth = np.full(ret.shape, np.nan)
        growth[TRADING_DAYS:] = roe[TRADING_DAYS:] / roe[:-TRADING_DAYS] - 1.0

        liquidity = self._liquidity()
        return {
            "Size": np.log(np.where(self.cap > 0, self.cap, np.nan)),
            "Beta": beta,
            "Momentum": momentum,
            "ResidualVol": rolling_std(resid, self.window),
            "BookToPrice": self.bp,
            "EarningsYield": self.ep,
            "SalesToPrice": self.sp,
            "DividendYield": np.where(np.isfinite(self.dv), self.dv, 0.0),
            "Liquidity": liquidity,
            "Growth": growth,
        }

    def _beta(self, known: np.ndarray, mkt_known: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """滚动市场模型回归，返回贝塔与残差收益。"""
        x = np.broadcast_to(mkt_known[:, None], known.shape)
        ok = np.isfinite(known) & np.isfinite(x)
        with np.errstate(invalid="ignore", divide="ignore"):
            n = window_count(ok, self.window)
            sx = window_sum(x, ok, self.window)
            sy = window_sum(known, ok, self.window)
            sxx = window_sum(x * x, ok, self.window)
            sxy = window_sum(known * x, ok, self.window)
            valid = n >= MIN_BETA_OBS
            mx = np.where(valid, sx / n, np.nan)
            my = np.where(valid, sy / n, np.nan)
            var = np.where(valid, sxx / n - mx * mx, np.nan)
            beta = np.where(valid & (var > 1e-10), (sxy / n - mx * my) / var, np.nan)
        del n, sx, sy, sxx, sxy, valid
        return beta, known - beta * mkt_known[:, None]

    def _momentum(self, ret: np.ndarray) -> np.ndarray:
        """跳过最近 21 日的滚动累计简单收益。"""
        cum = _cumsum(np.where(np.isfinite(ret), np.log1p(ret), 0.0))
        cnt = _cumsum(np.isfinite(ret).astype(np.float64))
        momentum = np.full(ret.shape, np.nan)
        start = self.window + SKIP_DAYS
        if ret.shape[0] > start:
            rows = np.arange(start, ret.shape[0])
            span = (cum[rows - SKIP_DAYS]
                    - cum[rows - self.window - SKIP_DAYS])
            count = cnt[rows - SKIP_DAYS] - cnt[rows - self.window - SKIP_DAYS]
            momentum[rows] = np.where(count >= self.window * 0.7,
                                      np.expm1(span), np.nan)
        return momentum

    def _liquidity(self) -> np.ndarray:
        """近 21 日换手占过去一年换手的比重，取对数。"""
        recent = window_sum(self.turnover, np.isfinite(self.turnover), SKIP_DAYS)
        long = window_sum(self.turnover, np.isfinite(self.turnover), self.window)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where((recent > 0) & (long > recent),
                            np.log(recent / (long - recent)), np.nan)

    def standardize(self, raw: dict[str, np.ndarray]) -> None:
        """MAD 缩尾 → 行业(或全市场)市值加权去均值 → 市值加权标准化。"""
        base = self._base_mask()
        out, means = {}, {}
        for name, values in raw.items():
            out[name], means[name] = self._standardize_one(
                values, name not in UNIVERSE_DEMEAN, base)
        out["NonlinearSize"], means["NonlinearSize"] = self._standardize_one(
            out["Size"].astype(np.float64) ** 3, False, base)
        self.standardized = out
        self.ind_mean = np.stack([means[name] for name in STYLE], axis=2)

    def _base_mask(self) -> np.ndarray:
        """各期市值与行业均有效的股票 mask，供各因子复用。"""
        base = np.zeros((len(self.panel.dates), len(self.panel.codes)), dtype=bool)
        for t in self.rows:
            base[t] = (np.isfinite(self.cap[t]) & (self.cap[t] > 0)
                       & (self.ind[t] >= 0))
        return base

    def _standardize_one(self, raw: np.ndarray, demean_industry: bool,
                         base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """标准化单个因子，返回标准化暴露与行业内加权均值。"""
        out = np.full(raw.shape, np.nan, dtype=np.float64)
        ind_mean = np.full((raw.shape[0], len(self.industries)), np.nan,
                           dtype=np.float64)
        _standardize_rows(raw, self.ind, self.cap, base & np.isfinite(raw),
                          np.asarray(self.rows), out, ind_mean,
                          len(self.industries), WINSOR, MIN_STOCKS,
                          demean_industry)
        return out, ind_mean

    def build(self) -> None:
        """构造原始暴露、标准化并完成横截面回归。"""
        self.standardize(self.build_exposures())
        self.fit()

    def fit(self) -> None:
        """逐日 WLS 回归，得到因子收益、残差平方与截面 R²。"""
        self.exposure = np.stack(
            [self.standardized[name] for name in STYLE], axis=2).astype(np.float64)
        k_style = len(STYLE)
        k_all = len(self.industries) + k_style
        factor = np.full((len(self.panel.dates), k_all), np.nan)
        resid_var = np.full(self.exposure.shape[:2], np.nan, dtype=np.float64)
        r2 = np.full(len(self.panel.dates), np.nan)
        for t in self.rows:
            coef, squares, value = self._fit_one(t)
            if coef is None:
                continue
            factor[t] = coef
            resid_var[t] = squares
            r2[t] = value
        self.factor = factor
        self.resid_var = resid_var
        self.r2 = r2
        coverage = np.isfinite(self.exposure).all(axis=2).sum(axis=1)
        logger.info("完整暴露覆盖 中位 %d 只/日，因子收益有效 %d/%d 日",
                    int(np.median(coverage[self.rows])),
                    int(np.isfinite(factor[self.rows]).all(axis=1).sum()), len(self.rows))

    def _fit_one(self, t: int):
        y = self.forward[t]
        ok = (np.isfinite(y) & np.isfinite(self.cap[t]) & (self.cap[t] > 0)
              & (self.ind[t] >= 0) & np.isfinite(self.exposure[t]).all(axis=1))
        idx = np.flatnonzero(ok)
        if idx.size < MIN_STOCKS:
            return None, None, None
        k_all = len(self.industries) + len(STYLE)
        design = np.zeros((idx.size, k_all))
        design[np.arange(idx.size), self.ind[t, idx]] = 1.0
        design[:, len(self.industries):] = self.exposure[t, idx]

        w = np.sqrt(self.cap[t, idx])
        w = w / w.sum()
        xt = design * w[:, None]
        gram = design.T @ xt
        gram += np.eye(k_all) * 1e-8 * max(np.trace(gram) / k_all, 1e-12)
        coef = np.linalg.solve(gram, xt.T @ y[idx])
        residual = y[idx] - design @ coef
        sse = float(w @ residual ** 2)
        sst = float(w @ (y[idx] - w @ y[idx]) ** 2)
        r2 = 1.0 - sse / sst if sst > 0 else np.nan
        sq = residual ** 2
        med = np.median(sq)
        mad = np.median(np.abs(sq - med)) * 1.4826
        if mad > 1e-16:
            sq = np.minimum(sq, med + WINSOR * mad)
        squares = np.full(self.exposure.shape[1], np.nan, dtype=np.float64)
        squares[idx] = sq
        return coef, squares, r2

    def factor_covariance(self, end: int | None = None) -> np.ndarray:
        """因子协方差：EWMA + Newey-West → 特征值调整 → 波动率偏误修正。"""
        t = self.last_row if end is None else end
        cov = psd_project(ewma_cov(self.factor, t, self.halflife))
        cov = psd_project(eigen_adjust(cov))
        return volatility_adjust(cov, self.factor, t)

    def specific_variance(self, end: int | None = None,
                          raw: np.ndarray | None = None) -> np.ndarray:
        """特异方差：残差平方 EWMA，再向同市值分组的中位数收缩。"""
        t = self.last_row if end is None else end
        if raw is None:
            raw = ewma_var(self.resid_var, t, self.halflife // 2)
        prior = self._group_prior(raw, t)
        span = self.resid_var[max(0, t - TRADING_DAYS + 1): t + 1]
        n_obs = np.isfinite(span).sum(axis=0).astype(np.float64)
        weight = n_obs / (n_obs + SHRINK_K)
        value = np.where(np.isfinite(raw), raw, prior)
        out = weight * value + (1.0 - weight) * prior
        return np.where(np.isfinite(out), out, np.nanmedian(out))

    def _group_prior(self, raw: np.ndarray, t: int) -> np.ndarray:
        """按市值十分组的特异方差中位数，作为收缩先验。"""
        cap = self.cap[t]
        ok = np.isfinite(raw) & (raw > 0) & np.isfinite(cap) & (cap > 0)
        if ok.sum() < MIN_STOCKS:
            return np.full(raw.shape, np.nan)
        edges = np.percentile(cap[ok], list(range(10, 100, 10)))
        group = np.digitize(np.where(np.isfinite(cap), cap, 0.0), edges)
        global_med = float(np.median(raw[ok]))
        prior = np.full(raw.shape, np.nan)
        for g in range(len(edges) + 1):
            mask = ok & (group == g)
            prior[group == g] = (float(np.median(raw[mask]))
                                 if mask.sum() >= 20 else global_med)
        return prior

    @property
    def last_row(self) -> int:
        return self.rows[-1]

    def design(self, t: int) -> np.ndarray:
        """t 日的完整设计矩阵（行业哑变量 + 风格暴露），缺失暴露按行业内加权均值补齐。"""
        code = self.ind[t]
        valid = (code >= 0) & np.isfinite(self.exposure[t]).all(axis=1)
        block = np.zeros((len(self.panel.codes), len(self.names)))
        block[np.arange(len(self.panel.codes))[valid], code[valid]] = 1.0
        exposure = self.exposure[t]
        missing = ~np.isfinite(exposure)
        if missing.any():
            prior = np.where((code >= 0)[:, None],
                             self.ind_mean[t][np.clip(code, 0, None)], 0.0)
            exposure = np.where(missing, np.where(np.isfinite(prior), prior, 0.0),
                                exposure)
        block[:, len(self.industries):] = exposure
        return block

    def _weight_grid(self, weights) -> np.ndarray:
        """把 (N,) / (T, N) 数组或权重长表对齐到 panel 网格。"""
        if self.exposure is None:
            raise ValueError("请先调用 build() 构造暴露")
        if hasattr(weights, "columns") and not isinstance(weights, np.ndarray):
            return self._long_weight_grid(weights)
        array = np.asarray(weights, dtype=np.float64)
        if array.ndim == 1:
            if array.size != len(self.panel.codes):
                raise ValueError(f"权重长度应为 {len(self.panel.codes)}")
            grid = np.zeros(self.exposure.shape[:2])
            grid[self.last_row] = array
            return grid
        if array.shape != self.exposure.shape[:2]:
            raise ValueError(
                f"权重形状应为 {self.exposure.shape[:2]}，实际 {array.shape}")
        return array

    def _long_weight_grid(self, frame) -> np.ndarray:
        """把 (trade_date, stock_code, weight) 长表对齐到 panel 网格。"""
        if not isinstance(frame, pl.DataFrame):
            frame = pl.from_pandas(frame)
        required = {"trade_date", "stock_code", "weight"}
        if not required.issubset(frame.columns):
            raise ValueError(f"权重长表需要列 {sorted(required)}")
        date_map = {d: i for i, d in enumerate(self.panel.dates)}
        code_map = {c: j for j, c in enumerate(self.panel.codes)}
        dates = frame["trade_date"].to_list()
        codes = frame["stock_code"].to_list()
        values = frame["weight"].to_numpy().astype(np.float64)
        ri = np.fromiter((date_map.get(_as_date(d), -1) for d in dates),
                         dtype=np.int64, count=len(dates))
        ci = np.fromiter((code_map.get(c, -1) for c in codes),
                         dtype=np.int64, count=len(codes))
        ok = (ri >= 0) & (ci >= 0) & np.isfinite(values)
        grid = np.zeros(self.exposure.shape[:2])
        np.add.at(grid, (ri[ok], ci[ok]), values[ok])
        return grid

    def portfolio_exposure(self, weights) -> pl.DataFrame:
        """把组合权重投影到市场风险模型，返回逐日风格暴露长表。"""
        grid = self._weight_grid(weights)
        rows = []
        for t in self.rows:
            w = grid[t]
            held = (w > 0) & (self.ind[t] >= 0)
            if not held.any():
                continue
            date = self.panel.dates[t]
            for j, name in enumerate(STYLE):
                value = self.exposure[t, :, j]
                good = held & np.isfinite(value)
                if good.any():
                    rows.append((date, name,
                                 float(np.average(value[good], weights=w[good]))))
        return pl.DataFrame(rows, schema=["trade_date", "style", "exposure"],
                            orient="row")

    def portfolio_attribution(self, weights, *, normalize: bool = False,
                              fill_missing: bool = True) -> pl.DataFrame:
        """把组合权重投影到市场风险模型，按日分解行业/风格/特异收益。

        weights 为 (N,) 时作用于最后一个交易日，为 (T, N) 时逐日计算。
        贡献以组合权重为单位；normalize=True 时除以当日有效权重和。
        fill_missing=True 时用行业内加权均值补齐缺失的风格暴露。
        """
        grid = self._weight_grid(weights)
        n_ind = len(self.industries)
        k_all = len(self.names)
        rows = []
        for t in self.rows:
            w = grid[t]
            if not (w > 0).any():
                continue
            factor = self.factor[t]
            if not np.isfinite(factor).all():
                continue
            ind = self.ind[t]
            exp = self.exposure[t]
            fwd = self.forward[t]
            ok = (w > 0) & (ind >= 0) & np.isfinite(fwd)
            if not fill_missing:
                ok &= np.isfinite(exp).all(axis=1)
            if not ok.any():
                continue
            if fill_missing:
                prior = self.ind_mean[t][np.clip(ind, 0, None)]
                exp = np.where(np.isfinite(exp), exp, prior)
                exp = np.where(np.isfinite(exp), exp, 0.0)
            ww = w[ok]
            invested = float(ww.sum())
            if invested <= 0:
                continue
            ii = ind[ok]
            ee = exp[ok]
            industry = float(np.bincount(ii, weights=ww, minlength=n_ind)
                             @ factor[:n_ind])
            style = float((ww @ ee) @ factor[n_ind:])
            design = np.zeros((ii.size, k_all))
            design[np.arange(ii.size), ii] = 1.0
            design[:, n_ind:] = ee
            specific = float(ww @ (fwd[ok] - design @ factor))
            total = industry + style + specific
            scale = invested if normalize else 1.0
            rows.append((self.panel.dates[t], industry / scale, style / scale,
                         specific / scale, total / scale, invested))
        return pl.DataFrame(
            rows, schema=["trade_date", "industry", "style", "specific",
                          "total", "invested"], orient="row")

    def bias_test(self, step: int = 21, horizon: int = 21, n_port: int = 200,
                  size: int = 50, seed: int = 0) -> dict:
        """随机等权组合的实现方差与预测方差之比，统计量接近 1 表示无偏。"""
        rng = np.random.default_rng(seed)
        ratios, years = [], []
        samples = [t for t in self.rows[::step]
                   if t + horizon < self.forward.shape[0]]
        if not samples:
            return {}
        raw_all = ewma_var_at(self.resid_var, samples, self.halflife // 2)
        for i, t in enumerate(samples):
            ok = (np.isfinite(self.cap[t]) & (self.cap[t] > 0) & (self.ind[t] >= 0)
                  & np.isfinite(self.exposure[t]).all(axis=1))
            idx = np.flatnonzero(ok)
            if idx.size < MIN_STOCKS:
                continue
            cov_f = ewma_cov(self.factor, t, self.halflife)
            if not np.isfinite(cov_f).all():
                continue
            cov_f = psd_project(cov_f)
            delta = self.specific_variance(t, raw=raw_all[i])[idx]

            design = np.zeros((idx.size, len(self.names)))
            design[np.arange(idx.size), self.ind[t, idx]] = 1.0
            design[:, len(self.industries):] = self.exposure[t, idx]
            blocks = self.forward[t: t + horizon][:, idx]
            blocks = np.where(np.isfinite(blocks), blocks, 0.0)

            for _ in range(n_port):
                pick = rng.choice(idx.size, size=size, replace=False)
                weight = np.zeros(idx.size)
                weight[pick] = 1.0 / size
                projected = design.T @ weight
                predicted = float(projected @ cov_f @ projected + (weight ** 2) @ delta)
                realized = float(blocks[:, pick].mean(axis=1).var(ddof=1))
                if predicted > 0 and np.isfinite(realized):
                    ratios.append(realized / predicted)
                    years.append(self.panel.dates[t].year)
        if not ratios:
            return {}
        ratio = np.asarray(ratios)
        year = np.asarray(years)
        return {
            "bias_statistic": float(np.sqrt(np.mean(ratio))),
            "bias_median": float(np.median(ratio)),
            "bias_q10": float(np.percentile(ratio, 10)),
            "bias_q90": float(np.percentile(ratio, 90)),
            "bias_within_2x": float(np.mean((ratio > 0.5) & (ratio < 2.0))),
            "bias_obs": int(ratio.size),
            "bias_by_year": {int(y): float(ratio[year == y].mean())
                             for y in np.unique(year)},
        }

    def factor_report(self) -> list[dict]:
        """因子年化收益、波动、IR、t 值与胜率。"""
        scale = np.sqrt(TRADING_DAYS)
        out = []
        for j, name in enumerate(self.names):
            series = self.factor[self.rows, j]
            series = series[np.isfinite(series)]
            if series.size < 20:
                out.append({"factor": name, "ann_return": float("nan"),
                            "ann_vol": float("nan"), "ir": float("nan"),
                            "t_stat": float("nan"), "win_rate": float("nan")})
                continue
            mean = series.mean() * TRADING_DAYS
            vol = series.std(ddof=1) * scale
            out.append({
                "factor": name,
                "ann_return": float(mean),
                "ann_vol": float(vol),
                "ir": float(mean / vol) if vol > 0 else float("nan"),
                "t_stat": float(series.mean() / (series.std(ddof=1) / np.sqrt(series.size))),
                "win_rate": float((series > 0).mean()),
            })
        return out

    def summary(self) -> dict:
        """汇总因子统计、截面解释度、特异波动与偏差检验。"""
        report = self.factor_report()
        delta = self.specific_variance()
        return {
            "start": str(self.panel.dates[self.rows[0]]),
            "end": str(self.panel.dates[self.rows[-1]]),
            "dates": len(self.rows),
            "stocks": len(self.panel.codes),
            "factors": self.names,
            "style": report[len(self.industries):],
            "industry": report[:len(self.industries)],
            "r2_mean": float(np.nanmean(self.r2[self.rows])),
            "specific_vol_median": float(np.sqrt(np.nanmedian(delta) * TRADING_DAYS)),
            "bias": self.bias_test(),
            "optimizer": self.optimizer,
        }

    def optimize(self, top: int = 500) -> dict:
        """用 cvxpy 在最新截面求最小方差组合。"""
        import cvxpy as cp
        block = self.design(self.last_row)
        cap = self.cap[self.last_row]
        delta = self.specific_variance()
        ok = ((self.ind[self.last_row] >= 0) & np.isfinite(cap) & (cap > 0)
              & np.isfinite(self.exposure[self.last_row]).all(axis=1)
              & np.isfinite(block).all(axis=1))
        idx = np.flatnonzero(ok)
        idx = idx[np.argsort(-cap[idx])[:top]]
        sub = block[idx]
        cov = sub @ self.factor_covariance() @ sub.T + np.diag(
            np.maximum(delta[idx], 1e-12))

        weight = cp.Variable(idx.size, nonneg=True)
        problem = cp.Problem(cp.Minimize(cp.quad_form(weight, cp.psd_wrap(cov))),
                             [cp.sum(weight) == 1, weight <= 0.05])
        problem.solve(solver=cp.OSQP, eps_abs=1e-8, eps_rel=1e-8, max_iter=200_000)
        w = np.clip(weight.value, 0, None)
        w = w / w.sum()
        equal = np.full(idx.size, 1.0 / idx.size)
        vol = float(np.sqrt(w @ cov @ w * TRADING_DAYS))
        vol_equal = float(np.sqrt(equal @ cov @ equal * TRADING_DAYS))
        return {
            "universe": int(idx.size),
            "holdings": int((w > 1e-4).sum()),
            "min_var_ann_vol": vol,
            "equal_weight_ann_vol": vol_equal,
            "risk_reduction": 1.0 - vol / vol_equal,
            "solver_status": problem.status,
        }

    def save(self, path: Path) -> None:
        """写出因子收益、协方差、特异风险与汇总。"""
        path.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({
            "trade_date": [self.panel.dates[t] for t in self.rows for _ in self.names],
            "factor": self.names * len(self.rows),
            "return": self.factor[self.rows].reshape(-1),
        }).write_parquet(path / "factor_returns.parquet")
        np.savez_compressed(path / "model.npz",
                            dates=np.array([str(d) for d in self.panel.dates]),
                            codes=np.array(self.panel.codes),
                            names=np.array(self.names),
                            cov_f=self.factor_covariance(),
                            delta=self.specific_variance(),
                            exposure=self.exposure[self.last_row],
                            industry=self.ind[self.last_row])
        (path / "summary.json").write_text(
            json.dumps(self.summary(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8")


def report(model: BarraRiskModel, weights=None) -> None:
    """打印风格因子与行业因子统计、配置信息与偏差检验。

    weights 为可选的组合权重：``(N,)`` 作用于最后一个交易日，``(T, N)``
    按 panel 日期对齐；提供时额外打印该组合的暴露与收益归因。
    """
    summary = model.summary()
    print("\n市场横截面因子统计")
    print("%-16s %10s %10s %8s %8s %9s" %
          ("风格因子", "年化收益", "年化波动", "IR", "t值", "胜率"))
    for row in summary["style"]:
        print("%-16s %9.2f%% %9.2f%% %8.3f %8.2f %8.1f%%"
              % (row["factor"], 100 * row["ann_return"], 100 * row["ann_vol"],
                 row["ir"], row["t_stat"], 100 * row["win_rate"]))

    ranked = sorted(summary["industry"],
                    key=lambda r: -(r["ir"] if np.isfinite(r["ir"]) else -99))
    print("\n%-24s %9s %9s %8s %8s" % ("行业因子(前5后5)", "年化收益", "年化波动", "IR", "t值"))
    for row in ranked[:5] + ranked[-5:]:
        print("%-24s %8.2f%% %8.2f%% %8.3f %8.2f"
              % (row["factor"], 100 * row["ann_return"], 100 * row["ann_vol"],
                 row["ir"], row["t_stat"]))
    print("\n截面 R2 均值 %.3f | 特异波动中位数 %.2f%%"
          % (summary["r2_mean"], 100 * summary["specific_vol_median"]))
    if summary["bias"]:
        print("偏差检验: 统计量 %.3f  中位 %.3f  10%%~90%% %.2f~%.2f  2倍内 %.1f%%"
              % (summary["bias"]["bias_statistic"], summary["bias"]["bias_median"],
                 summary["bias"]["bias_q10"], summary["bias"]["bias_q90"],
                 100 * summary["bias"]["bias_within_2x"]))
        print("逐年 实现/预测: " + "  ".join(
            "%d %.2f" % (y, v) for y, v in summary["bias"]["bias_by_year"].items()))

    if weights is None:
        return
    exposure = model.portfolio_exposure(weights)
    attribution = model.portfolio_attribution(weights)
    print("\n组合风格暴露（按日均值）")
    if exposure.is_empty():
        print("  无有效持仓")
    else:
        mean = (exposure.group_by("style")
                .agg(pl.col("exposure").mean())
                .sort("style"))
        for name, value in mean.iter_rows():
            print("%-16s %9.3f" % (name, value))
    if attribution.is_empty():
        print("组合归因：无有效前瞻收益")
        return
    sums = attribution.select(
        pl.col("industry").sum().alias("industry"),
        pl.col("style").sum().alias("style"),
        pl.col("specific").sum().alias("specific"),
        pl.col("total").sum().alias("total"),
        pl.col("invested").mean().alias("invested"),
        pl.len().alias("days")).row(0, named=True)
    print("\n组合收益归因（累计简单收益，%d 日，平均有效权重 %.0f%%）"
          % (sums["days"], 100 * sums["invested"]))
    print("行业 %8.2f%% | 风格 %8.2f%% | 特异 %8.2f%% | 合计 %8.2f%%"
          % (100 * sums["industry"], 100 * sums["style"],
             100 * sums["specific"], 100 * sums["total"]))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    ap = argparse.ArgumentParser(description="Barra 风格风险模型")
    ap.add_argument("--start", default="2018-01-01", type=str)
    ap.add_argument("--end", default="2025-12-31", type=str)
    ap.add_argument("--lookback-days", default=400, type=int)
    ap.add_argument("--window", default=TRADING_DAYS, type=int)
    ap.add_argument("--halflife", default=90, type=int)
    ap.add_argument("--out", default=None, type=Path)
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--weights", default=None, type=Path,
                    help="pickle 组合权重：ndarray (N,)/(T,N)，或长表 "
                         "DataFrame(trade_date, stock_code, weight)")
    args = ap.parse_args(argv)

    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)
    frame = load_panel(start - dt.timedelta(days=args.lookback_days), end)
    panel = MarketPanel(frame, start)
    logger.info("面板 %d 日 × %d 只 | 建模 %d 日 | %s ~ %s",
                len(panel.dates), len(panel.codes), len(panel.build_rows),
                panel.dates[0], panel.dates[-1])

    model = BarraRiskModel(panel, args.window, args.halflife)
    model.load()
    model.build()
    logger.info("暴露矩阵 %s", model.exposure.shape)

    if args.optimize:
        model.optimizer = model.optimize()
        print("最小方差组合: %d 只持仓，年化波动 %.2f%%（等权 %.2f%%，降 %.1f%%）"
              % (model.optimizer["holdings"], 100 * model.optimizer["min_var_ann_vol"],
                 100 * model.optimizer["equal_weight_ann_vol"],
                 100 * model.optimizer["risk_reduction"]))
    weights = load_weights(args.weights) if args.weights else None
    report(model, weights)
    if args.out:
        model.save(args.out)
        logger.info("写入 %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
