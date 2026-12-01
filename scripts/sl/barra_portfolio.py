"""用 Barra 风险模型构建组合并回测。

每个调仓日在候选池上求解均值-方差问题：

    max_w  alpha' w - (lambda / 2) w' Sigma w
    s.t.   sum(w) = 1, 0 <= w <= max_weight
           行业权重偏离等权基准不超过 ind_band

其中 Sigma = B F B' + diag(delta) 为年化协方差，B 由行业哑变量与风格暴露组成，
F 为因子协方差，delta 为特异方差。权重在调仓间隔内保持不变，非调仓日不交易。

alpha_scale 为每单位截面 z-score 的预期日收益，进入目标函数前乘以 252 年化，
与年化 Sigma 量纲一致。风险估计只使用 t-2 及以前已实现的因子收益，因为
factor[t] 的收益在 t+2 开盘才实现。

用法：
  e:/code/venv/Scripts/python.exe scripts/sl/barra_portfolio.py buffer \
      --run runs/lgb_20261103
  e:/code/venv/Scripts/python.exe scripts/sl/barra_portfolio.py optimizer \
      --run runs/lgb_20261103 --start 2022-01-01 --universe 200 --rebalance 5
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

import cvxpy as cp
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.parse import ORIGIN_DB, STATUS_DB  # noqa: E402
from scripts.sl.backtest import (COST_RATE, SIZE_HI, SIZE_LO,  # noqa: E402
                                 BufferScheme, Market, RebalanceScheme,
                                 ReturnLoader, build_market, run_scheme)
from scripts.sl.risk_model_barra import (TRADING_DAYS, BarraRiskModel,  # noqa: E402
                                         MarketPanel, ewma_var_at, load_panel)

logger = logging.getLogger("barra_portfolio")

RISK_LAG = 2
MODEL_HISTORY_DAYS = 252
EXPOSURE_WARMUP_DAYS = 300
WEIGHT_MODES = ("equal", "inv_vol", "minvar", "meanvar", "bl")


def cross_section_z(values: np.ndarray) -> np.ndarray:
    """截面标准化，标准差为零时返回零向量。"""
    return (values - values.mean()) / max(float(values.std()), 1e-12)


class BarraScheme(RebalanceScheme):
    """按 Barra 风险模型定期求解均值-方差组合的调仓规则。

    Args:
        market: 回测行情
        model: 已 build 的 Barra 风险模型
        universe: 候选池大小，按预测分数取前 N 只
        rebalance: 调仓间隔（交易日）
        risk_aversion: 风险厌恶系数
        alpha_scale: 每单位 z-score 的预期日收益，目标函数内按 252 日年化
        max_weight: 单票权重上限
        ind_band: 行业权重相对等权基准的最大偏离
        style_neutral: 是否约束风格暴露为零
        turnover_penalty: 换手 L1 惩罚系数，越大越倾向保持原权重
        size_lo / size_hi: 候选池的市值分位区间，与缓冲区策略保持一致
    """

    def __init__(self, market: Market, model: BarraRiskModel, *,
                 universe: int = 300, rebalance: int = 10,
                 risk_aversion: float = 1.0, alpha_scale: float = 0.005,
                 max_weight: float = 0.05, ind_band: float = 0.10,
                 style_neutral: bool = False, turnover_penalty: float = 0.0,
                 size_lo: float = SIZE_LO, size_hi: float = SIZE_HI):
        super().__init__(market)
        if rebalance < 1:
            raise ValueError("rebalance 必须大于等于 1")
        self.model = model
        self.universe = universe
        self.rebalance = rebalance
        self.risk_aversion = risk_aversion
        self.alpha_scale = alpha_scale
        self.max_weight = max_weight
        self.ind_band = ind_band
        self.style_neutral = style_neutral
        self.turnover_penalty = turnover_penalty
        self.size_lo = size_lo
        self.size_hi = size_hi
        self._use_size = (market.size is not None
                          and bool(np.isfinite(market.size).any()))
        self._count = 0
        self._warned = False

        date_map = {d: i for i, d in enumerate(model.panel.dates)}
        code_map = {c: j for j, c in enumerate(model.panel.codes)}
        self._rows = np.array([date_map.get(d, -1) for d in market.dates])
        self._codes = np.array([code_map.get(c, -1) for c in market.codes])
        self._cols = np.clip(self._codes, 0, None)
        self._sample = sorted({int(t) - RISK_LAG for t in self._rows
                               if t >= RISK_LAG})
        self._spec = (ewma_var_at(model.resid_var, self._sample,
                                  model.halflife // 2)
                      if self._sample else None)
        self._spec_index = {t: i for i, t in enumerate(self._sample)}

    def reset(self) -> None:
        super().reset()
        self._count = 0

    def _warn_failure(self, reason: str) -> None:
        """同类求解失败只提示一次，避免逐日刷屏。"""
        if not self._warned:
            logger.warning("Barra 优化求解失败，后续同类失败不再提示：%s", reason)
            self._warned = True

    def step(self, signal_idx: int) -> None:
        due = self._count % self.rebalance == 0
        self._count += 1
        if not due:
            return
        t = int(self._rows[signal_idx])
        if t < 0:
            return
        weights = self._solve(signal_idx, t)
        if weights is not None:
            self.apply(weights)

    def _solve(self, k: int, t: int) -> np.ndarray | None:
        market = self.market
        scores = market.score[k]
        ok = market.buyable[k] & (self._codes >= 0) & np.isfinite(scores)
        if self._use_size:
            size = market.size[k]
            ok = ok & (size >= self.size_lo) & (size <= self.size_hi)
        idx = np.flatnonzero(ok)
        if idx.size < 20:
            return None
        if idx.size > self.universe:
            order = np.argsort(-scores[idx], kind="stable")[:self.universe]
            idx = idx[order]
        held = np.flatnonzero(self.actual_weights > 0)
        held = held[(self._codes[held] >= 0) & np.isfinite(scores[held])]
        idx = np.union1d(idx, held)
        scores = scores[idx]

        cols = self._cols[idx]
        exp = self.model.exposure[t, cols]
        ind = self.model.ind[t, cols]
        good = np.isfinite(exp).all(axis=1) & (ind >= 0)
        if good.sum() < 20:
            return None
        idx, cols, scores = idx[good], cols[good], scores[good]
        exp, ind = exp[good], ind[good]
        n = idx.size

        risk_row = t - RISK_LAG
        if risk_row < 0 or risk_row not in self._spec_index:
            return None
        alpha = cross_section_z(scores) * self.alpha_scale * TRADING_DAYS

        n_ind = len(self.model.industries)
        k_all = n_ind + exp.shape[1]
        delta = self.model.specific_variance(
            risk_row, raw=self._spec[self._spec_index[risk_row]])[cols]
        factor_cov = self.model.factor_covariance(risk_row)
        if not (np.isfinite(factor_cov).all() and np.isfinite(delta).all()):
            return None
        design = np.zeros((n, k_all))
        design[np.arange(n), ind] = 1.0
        design[:, n_ind:] = exp
        sigma = (design @ factor_cov @ design.T
                 + np.diag(np.maximum(delta, 1e-12))) * TRADING_DAYS
        sigma = (sigma + sigma.T) / 2.0 + np.eye(n) * 1e-10

        weight = cp.Variable(n, nonneg=True)
        reward = (alpha @ weight
                  - 0.5 * self.risk_aversion
                  * cp.quad_form(weight, cp.psd_wrap(sigma)))
        bench = np.full(n, 1.0 / n)
        bench_ind = np.bincount(ind, weights=bench, minlength=n_ind)
        cap = max(self.max_weight, 1.0 / n)
        constraints = [cp.sum(weight) == 1, weight <= cap,
                       cp.abs(design[:, :n_ind].T @ weight - bench_ind)
                       <= self.ind_band]
        if self.style_neutral:
            constraints.append(exp.T @ weight == 0)
        if self.turnover_penalty > 0:
            prev = self.actual_weights[idx]
            drift = cp.Variable(n, nonneg=True)
            constraints += [drift >= weight - prev, drift >= prev - weight]
            reward = reward - self.turnover_penalty * cp.sum(drift)
        objective = cp.Maximize(reward)
        problem = cp.Problem(objective, constraints)
        try:
            problem.solve(solver=cp.CLARABEL)
        except Exception as exc:
            try:
                problem.solve(solver=cp.OSQP, eps_abs=1e-5, eps_rel=1e-5,
                              max_iter=100_000)
            except Exception as exc2:
                self._warn_failure(f"CLARABEL: {exc}; OSQP: {exc2}")
                return None
        if problem.status not in ("optimal", "optimal_inaccurate"):
            self._warn_failure(f"status={problem.status}")
            return None
        values = np.clip(weight.value, 0.0, None)
        values[values < 1e-4] = 0.0
        total = float(values.sum())
        if total <= 0:
            return None
        out = np.zeros(len(market.codes))
        out[idx] = values / total
        return out


class BarraWeights:
    """按 Barra 风险模型在给定持仓上重新分配权重。

    Args:
        model: 已 build 的 Barra 风险模型
        market: 回测行情，用于日期与代码对齐
        mode: ``equal`` 原样返回 / ``inv_vol`` 逆波动率 / ``minvar`` 最小方差
            / ``meanvar`` 均值-方差 / ``bl`` Black-Litterman 后验均值-方差
        risk_aversion: meanvar / bl 模式的风险厌恶系数
        alpha_scale: meanvar 模式每单位 z-score 的预期日收益，内部按 252 日年化
        max_weight: 单票权重上限
        target_vol: 年化组合波动率目标，0 表示不缩放仓位
        max_exposure: 波动率目标允许的最大仓位
        tau / delta / view_scale / view_conf: BL 的协方差收缩系数、均衡风险厌恶、
            每单位 z 的年化观点收益与观点置信度
        blend: 风险权重与等权混合的比例，0 表示纯风险权重
    """

    def __init__(self, model: BarraRiskModel, market: Market, *,
                 mode: str = "inv_vol", risk_aversion: float = 1.0,
                 alpha_scale: float = 0.01, max_weight: float = 0.05,
                 target_vol: float = 0.0, max_exposure: float = 1.0,
                 tau: float = 0.05, delta: float = 2.5,
                 view_scale: float = 0.1, view_conf: float = 1.0,
                 blend: float = 0.0):
        if mode not in WEIGHT_MODES:
            raise ValueError(f"未知权重模式: {mode}")
        self.model = model
        self.market = market
        self.mode = mode
        self.risk_aversion = risk_aversion
        self.alpha_scale = alpha_scale
        self.max_weight = max_weight
        self.target_vol = target_vol
        self.max_exposure = max_exposure
        self.tau = tau
        self.delta = delta
        self.view_scale = view_scale
        self.view_conf = view_conf
        self.blend = blend
        self._warned = False
        date_map = {d: i for i, d in enumerate(model.panel.dates)}
        code_map = {c: j for j, c in enumerate(model.panel.codes)}
        self._rows = np.array([date_map.get(d, -1) for d in market.dates])
        self._codes = np.array([code_map.get(c, -1) for c in market.codes])
        self._cols = np.clip(self._codes, 0, None)
        self._sample = sorted({int(t) - RISK_LAG for t in self._rows
                               if t >= RISK_LAG})
        self._spec = (ewma_var_at(model.resid_var, self._sample,
                                  model.halflife // 2)
                      if self._sample else None)
        self._spec_index = {t: i for i, t in enumerate(self._sample)}

    def _warn_failure(self, reason: str) -> None:
        """同类求解失败只提示一次，避免逐日刷屏。"""
        if not self._warned:
            logger.warning("Barra 权重求解失败，沿用原权重：%s", reason)
            self._warned = True

    def reweight(self, signal_idx: int, weights: np.ndarray,
                 alpha: np.ndarray | None = None) -> np.ndarray:
        """在 weights 非零的持仓上按 Barra 协方差重新分配权重。"""
        if self.mode == "equal" and self.target_vol <= 0:
            return weights
        held = np.flatnonzero(weights > 0)
        if held.size < 5:
            return weights
        t = int(self._rows[signal_idx])
        risk_row = t - RISK_LAG
        if (t < 0 or risk_row < 0 or self._spec is None
                or risk_row not in self._spec_index):
            return weights
        cols = self._cols[held]
        exp = self.model.exposure[t, cols]
        ind = self.model.ind[t, cols]
        good = ((self._codes[held] >= 0) & np.isfinite(exp).all(axis=1)
                & (ind >= 0))
        if good.sum() < max(5, held.size // 2):
            return weights
        out = np.zeros(len(weights))
        held, cols = held[good], cols[good]
        exp, ind = exp[good], ind[good]
        n = held.size

        n_ind = len(self.model.industries)
        k_all = n_ind + exp.shape[1]
        delta = self.model.specific_variance(
            risk_row, raw=self._spec[self._spec_index[risk_row]])[cols]
        factor_cov = self.model.factor_covariance(risk_row)
        if not (np.isfinite(factor_cov).all() and np.isfinite(delta).all()):
            return weights
        design = np.zeros((n, k_all))
        design[np.arange(n), ind] = 1.0
        design[:, n_ind:] = exp
        sigma = (design @ factor_cov @ design.T
                 + np.diag(np.maximum(delta, 1e-12))) * TRADING_DAYS
        sigma = (sigma + sigma.T) / 2.0 + np.eye(n) * 1e-10

        if self.mode == "equal":
            out[held] = 1.0 / n
        elif self.mode == "inv_vol":
            vol = np.sqrt(np.maximum(np.diag(sigma), 1e-12))
            raw = 1.0 / vol
            out[held] = self._cap(raw / raw.sum())
        else:
            weight = cp.Variable(n, nonneg=True)
            risk = cp.quad_form(weight, cp.psd_wrap(sigma))
            if self.mode == "bl":
                mu = self._black_litterman(t, cols, held, sigma, signal_idx, alpha)
                objective = cp.Maximize(
                    mu @ weight - 0.5 * self.risk_aversion * risk)
            elif self.mode == "meanvar":
                source = (alpha if alpha is not None
                          else self.market.score[signal_idx])
                a = (cross_section_z(np.asarray(source[held], dtype=float))
                     * self.alpha_scale * TRADING_DAYS)
                objective = cp.Maximize(
                    a @ weight - 0.5 * self.risk_aversion * risk)
            else:
                objective = cp.Minimize(risk)
            cap = max(self.max_weight, 1.0 / n)
            problem = cp.Problem(objective, [cp.sum(weight) == 1, weight <= cap])
            try:
                problem.solve(solver=cp.CLARABEL)
            except Exception as exc:
                try:
                    problem.solve(solver=cp.OSQP, eps_abs=1e-5, eps_rel=1e-5)
                except Exception as exc2:
                    self._warn_failure(f"CLARABEL: {exc}; OSQP: {exc2}")
                    return weights
            if problem.status not in ("optimal", "optimal_inaccurate"):
                self._warn_failure(f"status={problem.status}")
                return weights
            values = np.clip(weight.value, 0.0, None)
            total = float(values.sum())
            if total <= 0:
                return weights
            out[held] = values / total

        if self.blend > 0 and self.mode != "equal":
            out[held] = (1.0 - self.blend) / n + self.blend * out[held]

        if self.target_vol > 0:
            held_w = out[held]
            vol = float(np.sqrt(max(held_w @ sigma @ held_w, 1e-12)))
            out *= min(self.max_exposure, self.target_vol / vol)
        return out

    def _black_litterman(self, t: int, cols: np.ndarray, held: np.ndarray,
                         sigma: np.ndarray, signal_idx: int,
                         alpha: np.ndarray | None) -> np.ndarray:
        """Black-Litterman 后验收益：市值均衡先验加 alpha 观点。"""
        cap = np.asarray(self.model.cap[t, cols], dtype=float)
        cap = np.where(np.isfinite(cap) & (cap > 0), cap, 0.0)
        prior = cap / cap.sum() if cap.sum() > 0 else np.full(held.size, 1.0 / held.size)
        pi = self.delta * sigma @ prior
        source = alpha if alpha is not None else self.market.score[signal_idx]
        view = (cross_section_z(np.asarray(source[held], dtype=float))
                * self.view_scale)
        tau_sigma = self.tau * sigma
        omega = np.diag(np.maximum(np.diag(sigma) * self.tau / self.view_conf, 1e-12))
        return pi + tau_sigma @ np.linalg.solve(tau_sigma + omega, view - pi)

    def _cap(self, values: np.ndarray) -> np.ndarray:
        values = np.maximum(values, 0.0)
        values[values < 1e-4] = 0.0
        total = float(values.sum())
        if total <= 0:
            return np.full(len(values), 1.0 / len(values))
        values = values / total
        cap = max(self.max_weight, 1.0 / len(values))
        for _ in range(10):
            over = values > cap
            if not over.any():
                break
            excess = float((values[over] - cap).sum())
            values[over] = cap
            free = values < cap - 1e-12
            if not free.any():
                break
            free_sum = float(values[free].sum())
            if free_sum <= 0:
                break
            values[free] += excess * values[free] / free_sum
        return values / values.sum()


def run_barra_backtest(
        run: str | Path, *,
        start: dt.date = dt.date(2020, 1, 1),
        end: dt.date = dt.date.today(),
        mode: str = "buffer",
        weight_mode: str = "inv_vol",
        top_k: int = 50,
        universe: int = 300,
        rebalance: int = 10,
        risk_aversion: float = 1.0,
        alpha_scale: float = 0.005,
        max_weight: float = 0.05,
        ind_band: float = 0.10,
        style_neutral: bool = False,
        turnover_penalty: float = 0.0,
        target_vol: float = 0.0,
        max_exposure: float = 1.0,
        blend: float = 0.0,
        tau: float = 0.05,
        delta: float = 2.5,
        view_scale: float = 0.1,
        view_conf: float = 1.0,
        dd_trigger: float | None = None,
        dd_brake: float = 0.5,
        dd_release: float | None = None,
        vol_target: float = 0.0,
        vol_window: int = 60,
        rebuy_return: float = 0.0,
        trend_min_days: int = 0,
        alpha_score: np.ndarray | None = None,
        cost_rate: float = COST_RATE,
        trend_window: int = 0,
        trend_low: float = 0.5,
        trend_exit: float | None = None,
        lookback_days: int = 900,
        weight_path: Path | None = None) -> dict:
    """用 Barra 风险模型构建组合并回测。

    Args:
        run: run 目录，含 ``predictions.parquet``
        start / end: 回测区间
        mode: ``buffer`` 缓冲选股后按 Barra 分配权重；``optimizer`` 纯均值-方差优化
        weight_mode: ``buffer`` 模式下的权重方案，``equal`` / ``inv_vol`` /
            ``minvar`` / ``meanvar`` / ``bl``
        top_k: ``buffer`` 模式的目标持仓数
        universe: ``optimizer`` 模式的候选池大小
        rebalance: ``optimizer`` 模式的调仓间隔（交易日）
        risk_aversion: 风险厌恶系数
        alpha_scale: 每单位 z-score 的预期日收益，目标函数内按 252 日年化
        max_weight: 单票权重上限
        ind_band: 行业权重相对等权基准的最大偏离
        style_neutral: 是否约束风格暴露为零
        turnover_penalty: 换手 L1 惩罚系数
        target_vol: ``buffer`` 模式下按 Barra 预测波动缩放总仓位，0 表示关闭
        max_exposure: 波动率目标允许的最大仓位
        blend: 风险权重与等权混合的比例
        tau / delta / view_scale / view_conf: BL 的协方差收缩系数、均衡风险厌恶、
            每单位 z 的年化观点收益与观点置信度
        dd_trigger / dd_brake / dd_release: 组合回撤刹车参数
        alpha_score: 可选的 (T, N) 预测矩阵，供风控模型使用
        cost_rate: 单边费率
        trend_window / trend_low / trend_exit: 趋势叠加参数，``trend_window=0`` 关闭
        lookback_days: Barra 模型的日历日回看；最后 252 个交易日用于估计因子收益，
            更早的日期用于暴露预热
        weight_path: 可选的组合权重 pickle 写出路径

    Returns:
        含 ``frame``（逐日收益）、``summary``（绩效）、``scheme``、``model``、
        ``market``、``risk_model`` 的字典
    """
    if mode not in ("buffer", "optimizer"):
        raise ValueError(f"未知模式: {mode}")
    if weight_mode not in WEIGHT_MODES:
        raise ValueError(f"未知权重模式: {weight_mode}")
    run = Path(run)
    preds = (pl.read_parquet(run / "predictions.parquet")
             .select(["trade_date", "stock_code", "score"])
             .filter(pl.col("trade_date").is_between(start, end)))
    if preds.is_empty():
        raise ValueError(f"{run} 在 {start} ~ {end} 无预测")
    rets = ReturnLoader(start, end, status_db=STATUS_DB, industry_db=ORIGIN_DB).frame()
    market = build_market(preds, rets)

    frame = load_panel(start - dt.timedelta(days=lookback_days), end)
    dates = sorted(frame["trade_date"].unique().to_list())
    if not dates:
        raise ValueError(f"Barra 面板在 {start} ~ {end} 无行情")
    start_row = int(np.searchsorted(np.array(dates, dtype="datetime64[D]"),
                                    np.datetime64(start, "D")))
    if start_row < MODEL_HISTORY_DAYS + EXPOSURE_WARMUP_DAYS:
        logger.warning("lookback_days=%d 只覆盖 %d 个交易日，"
                       "Barra 暴露预热或因子收益历史不足", lookback_days, start_row)
    model_start = dates[max(0, start_row - MODEL_HISTORY_DAYS)]
    panel = MarketPanel(frame, model_start)
    model = BarraRiskModel(panel)
    model.load()
    model.build()
    logger.info("Barra 面板 %d 只 × %d 日", len(panel.codes), len(model.rows))

    if mode == "buffer":
        scheme = BufferScheme(market, top_k)
        risk_model = BarraWeights(
            model, market, mode=weight_mode, risk_aversion=risk_aversion,
            alpha_scale=alpha_scale, max_weight=max_weight,
            target_vol=target_vol, max_exposure=max_exposure,
            tau=tau, delta=delta, view_scale=view_scale,
            view_conf=view_conf, blend=blend)
    else:
        scheme = BarraScheme(
            market, model, universe=universe, rebalance=rebalance,
            risk_aversion=risk_aversion, alpha_scale=alpha_scale,
            max_weight=max_weight, ind_band=ind_band,
            style_neutral=style_neutral, turnover_penalty=turnover_penalty)
        risk_model = None
    result, summary = run_scheme(
        scheme, start, end, cost_rate=cost_rate, trend_window=trend_window,
        trend_low=trend_low, trend_exit=trend_exit,
        risk_model=risk_model, alpha_score=alpha_score,
        dd_trigger=dd_trigger, dd_brake=dd_brake, dd_release=dd_release,
        vol_target=vol_target, vol_window=vol_window,
        rebuy_return=rebuy_return, trend_min_days=trend_min_days,
        weight_path=weight_path)
    return {"frame": result, "summary": summary,
            "scheme": scheme, "model": model, "market": market,
            "risk_model": risk_model}


def add_common_args(ap: argparse.ArgumentParser) -> None:
    """添加两个模式共用的回测区间、风控叠加与输出参数。"""
    ap.add_argument("--run", type=Path, required=True, help="run 目录")
    ap.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2020, 1, 1))
    ap.add_argument("--end", type=dt.date.fromisoformat, default=dt.date.today())
    ap.add_argument("--risk-aversion", type=float, default=1.0)
    ap.add_argument("--alpha-scale", type=float, default=0.005,
                    help="每单位 z-score 的预期日收益")
    ap.add_argument("--max-weight", type=float, default=0.05)
    ap.add_argument("--dd-trigger", type=float, default=None,
                    help="组合回撤刹车触发阈值，例如 0.08")
    ap.add_argument("--dd-brake", type=float, default=0.5,
                    help="触发回撤刹车后的仓位比例")
    ap.add_argument("--dd-release", type=float, default=None,
                    help="回撤恢复到该比例以内时恢复满仓")
    ap.add_argument("--vol-target", type=float, default=0.0,
                    help="按已实现波动缩放的年化目标，0 表示关闭")
    ap.add_argument("--vol-window", type=int, default=60,
                    help="已实现波动回看交易日数")
    ap.add_argument("--rebuy-return", type=float, default=0.0,
                    help="降仓后市场单日涨幅超过该值即恢复满仓，0 表示关闭")
    ap.add_argument("--trend-min-days", type=int, default=0,
                    help="趋势信号至少需要的交易日数，0 表示允许部分窗口")
    ap.add_argument("--cost-rate", type=float, default=COST_RATE)
    ap.add_argument("--trend-window", type=int, default=0)
    ap.add_argument("--trend-low", type=float, default=0.5)
    ap.add_argument("--trend-exit", type=float, default=None)
    ap.add_argument("--lookback-days", type=int, default=900)
    ap.add_argument("--out", type=Path, default=None, help="逐日收益写出路径")
    ap.add_argument("--weights-out", type=Path, default=None,
                    help="组合权重 pickle 写出路径")


def add_buffer_args(ap: argparse.ArgumentParser) -> None:
    """添加缓冲选股 + Barra 权重模式的参数。"""
    ap.add_argument("--top-k", type=int, default=50, help="持仓数")
    ap.add_argument("--weight-mode", choices=WEIGHT_MODES, default="equal")
    ap.add_argument("--target-vol", type=float, default=0.0,
                    help="年化预测波动率目标，0 表示关闭")
    ap.add_argument("--max-exposure", type=float, default=1.0,
                    help="波动率目标允许的最大仓位")
    ap.add_argument("--blend", type=float, default=0.0,
                    help="风险权重与等权混合的比例")
    ap.add_argument("--bl-tau", type=float, default=0.05,
                    help="BL 协方差收缩系数")
    ap.add_argument("--bl-delta", type=float, default=2.5,
                    help="BL 均衡风险厌恶")
    ap.add_argument("--bl-view-scale", type=float, default=0.1,
                    help="BL 每单位 z-score 的年化观点收益")
    ap.add_argument("--bl-view-conf", type=float, default=1.0,
                    help="BL 观点置信度")


def add_optimizer_args(ap: argparse.ArgumentParser) -> None:
    """添加候选池直接优化的参数。"""
    ap.add_argument("--universe", type=int, default=300, help="候选池大小")
    ap.add_argument("--rebalance", type=int, default=10,
                    help="调仓间隔（交易日）")
    ap.add_argument("--ind-band", type=float, default=0.10,
                    help="行业权重相对等权基准的最大偏离")
    ap.add_argument("--style-neutral", action="store_true",
                    help="全部风格因子暴露中性化；候选池风格单边时可能无解")
    ap.add_argument("--turnover-penalty", type=float, default=0.0,
                    help="换手 L1 惩罚系数")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Barra 组合构建回测")
    sub = ap.add_subparsers(dest="command", required=True)

    buffer_ap = sub.add_parser("buffer", help="缓冲选股后按 Barra 权重分配")
    add_common_args(buffer_ap)
    add_buffer_args(buffer_ap)

    optimizer_ap = sub.add_parser("optimizer", help="候选池内直接求解均值-方差")
    add_common_args(optimizer_ap)
    add_optimizer_args(optimizer_ap)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    args = parse_args(argv)
    common = dict(
        start=args.start, end=args.end, risk_aversion=args.risk_aversion,
        alpha_scale=args.alpha_scale, max_weight=args.max_weight,
        dd_trigger=args.dd_trigger, dd_brake=args.dd_brake,
        dd_release=args.dd_release,
        vol_target=args.vol_target, vol_window=args.vol_window,
        rebuy_return=args.rebuy_return, trend_min_days=args.trend_min_days,
        cost_rate=args.cost_rate, trend_window=args.trend_window,
        trend_low=args.trend_low, trend_exit=args.trend_exit,
        lookback_days=args.lookback_days, weight_path=args.weights_out)
    if args.command == "buffer":
        result = run_barra_backtest(
            args.run, mode="buffer", weight_mode=args.weight_mode,
            top_k=args.top_k, target_vol=args.target_vol,
            max_exposure=args.max_exposure, blend=args.blend,
            tau=args.bl_tau, delta=args.bl_delta,
            view_scale=args.bl_view_scale, view_conf=args.bl_view_conf,
            **common)
    else:
        result = run_barra_backtest(
            args.run, mode="optimizer", universe=args.universe,
            rebalance=args.rebalance, ind_band=args.ind_band,
            style_neutral=args.style_neutral,
            turnover_penalty=args.turnover_penalty, **common)

    frame, stats = result["frame"], result["summary"]
    net = stats["net"]
    logger.info("净年化 %.2f%% | 夏普 %.2f | 最大回撤 %.2f%% | 换手 %.2f%%/日 | 持仓 %.0f",
                net["annual return"] * 100, net["sharpe"],
                net["Maximum drawdown"] * 100,
                stats["turnover_per_day"] * 100, stats["holdings_mean"])
    logger.info("超额年化 %.2f%% | 信息比率 %.2f",
                stats["excess_annual"] * 100, stats["information_ratio"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(args.out)
        logger.info("写入 %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
