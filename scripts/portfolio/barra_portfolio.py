"""Barra 组合：μ 标定、风险权重/均值-方差优化与回测入口。

* ``AlphaCalibrator`` / ``build_mu_calibration``：score z → 年化 μ；
* ``BarraScheme``：候选池上直接求解均值-方差；
* ``BarraWeights``：在既有持仓上重新分配权重；
* ``run_barra_backtest``：数据、模型、回测的编排与 CLI。

风险模型见 :mod:`scripts.portfolio.barra_model`，CNE5 差异见 ``README.md``。
"""
from __future__ import annotations

import argparse
import bisect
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

from scripts.common.paths import ORIGIN_DB, STATUS_DB  # noqa: E402
from scripts.common.windows import TRADING_DAYS  # noqa: E402
from scripts.portfolio.backtest import (COST_COMMISION_RATE, SIZE_Q_HI,  # noqa: E402
                                        SIZE_Q_LO, BufferScheme, Market,
                                        RebalanceScheme, ReturnLoader,
                                        UniverseFilter, build_market,
                                        run_scheme)
from scripts.portfolio.barra_model import (STYLE, BarraRiskModel,  # noqa: E402
                                           MarketPanel, ewma_var_at,
                                           load_panel)

logger = logging.getLogger("barra_portfolio")


RISK_LAG = 2
WEIGHT_MODES = ("equal", "inv_vol", "minvar", "meanvar", "bl")

ALPHA_SCALE = 0.00064  # 无校准数据时的日频 fallback：约 16.2%/年/z
MU_CAP = 0.30          # 单票年化预期收益上限，避免极端 z 主导优化


def cross_section_z(values: np.ndarray) -> np.ndarray:
    """截面标准化，标准差为零时返回零向量。"""
    return (values - values.mean()) / max(float(values.std()), 1e-12)

def expected_alpha(scores: np.ndarray, date: dt.date,
                   calibrator: "AlphaCalibrator | None",
                   alpha_scale: float) -> np.ndarray:
    """score 的截面 z-score → 年化主动预期收益。"""
    z = cross_section_z(np.asarray(scores, dtype=np.float64))
    if calibrator is not None:
        return calibrator.expected_return(z, date, alpha_scale)
    return z * alpha_scale * TRADING_DAYS


def build_mu_calibration(predictions: pl.DataFrame, target_path,
                         *, horizon: int = 10, window: int = 252,
                         min_days: int = 120) -> "AlphaCalibrator | None":
    """用实现标签估计 score z 对前瞻超额收益的截面斜率。

    对每个历史交易日 s，只用该日截面做 ``y_excess_h ~ 1 + z`` 回归；
    斜率在 t 日只使用 s <= t-h-1 的样本（前瞻标签在 s+h+1 才完全实现），
    再做 trailing mean，避免前视。
    """
    target_col = f"y_excess_{horizon}"
    schema = pl.scan_parquet(target_path).collect_schema().names()
    if target_col not in schema:
        logger.warning("目标文件缺少 %s，跳过 μ 标定", target_col)
        return None

    preds = (predictions.select(["trade_date", "stock_code", "score"])
             .drop_nulls()
             .unique(subset=["trade_date", "stock_code"], keep="last"))
    if preds.is_empty():
        return None
    start, end = preds["trade_date"].min(), preds["trade_date"].max()
    target = (pl.scan_parquet(target_path)
              .select(["trade_date", "stock_code", target_col])
              .filter(pl.col("trade_date").is_between(start, end))
              .collect())
    merged = preds.join(target, on=["trade_date", "stock_code"], how="inner")
    if merged.is_empty():
        return None

    mean = pl.col("score").mean().over("trade_date")
    std = pl.col("score").std(ddof=0).over("trade_date")
    z = (pl.when(std > 1e-12).then((pl.col("score") - mean) / std)
         .otherwise(0.0).alias("z"))
    q_lo = pl.col(target_col).quantile(0.01).over("trade_date")
    q_hi = pl.col(target_col).quantile(0.99).over("trade_date")
    y = (pl.when(pl.col(target_col) < q_lo).then(q_lo)
         .when(pl.col(target_col) > q_hi).then(q_hi)
         .otherwise(pl.col(target_col)).alias("y"))
    merged = merged.with_columns(z, y)

    slopes = (merged.group_by("trade_date")
              .agg((pl.col("z") * pl.col("y")).mean().alias("slope"))
              .sort("trade_date")
              .with_columns(pl.col("slope").shift(horizon + 1).alias("slope_lag"))
              .with_columns(
                  pl.col("slope_lag")
                  .rolling_mean(window_size=window, min_samples=min_days)
                  .alias("slope_ma")))
    slopes = slopes.filter(pl.col("slope_ma").is_finite())
    if slopes.is_empty():
        logger.warning("μ 标定样本不足（horizon=%d），回退 alpha_scale", horizon)
        return None
    logger.info("μ 标定：%d 个交易日，斜率均值 %.5f，最新 %.5f",
                slopes.height, float(slopes["slope"].mean()),
                float(slopes["slope_ma"].drop_nulls()[-1]))
    return AlphaCalibrator(slopes.select(["trade_date", "slope_ma"]), horizon)


class AlphaCalibrator:
    """把 score z 映射成年化主动预期收益 μ 的标定器。"""

    def __init__(self, slopes: pl.DataFrame, horizon: int = 10):
        self.horizon = int(horizon)
        frame = slopes.drop_nulls().sort("trade_date")
        self.dates = frame["trade_date"].to_list()
        self.values = frame["slope_ma"].to_numpy().astype(np.float64)

    def slope(self, date: dt.date) -> float | None:
        pos = bisect.bisect_right(self.dates, date) - 1
        if pos < 0:
            return None
        value = float(self.values[pos])
        return value if np.isfinite(value) else None

    def expected_return(self, z: np.ndarray, date: dt.date,
                        fallback_scale: float = ALPHA_SCALE) -> np.ndarray:
        """返回年化主动预期收益；无标定时回退到 z × fallback_scale × 252。"""
        z = np.asarray(z, dtype=np.float64)
        slope = self.slope(date)
        if slope is None:
            return z * fallback_scale * TRADING_DAYS
        mu = z * slope * (TRADING_DAYS / max(self.horizon, 1))
        return np.clip(mu, -MU_CAP, MU_CAP)


class WarnOnce:
    """同类求解失败只提示一次，避免逐日刷屏。"""

    warn_label = "Barra"

    def warn_failure(self, reason: str) -> None:
        if not self.warned:
            logger.warning("%s求解失败，后续同类失败不再提示：%s",
                           self.warn_label, reason)
            self.warned = True


def solve_qp(problem: cp.Problem, warn, *,
              osqp_kwargs: dict | None = None) -> bool:
    """CLARABEL 优先、失败回退 OSQP；返回是否得到可用解。"""
    try:
        problem.solve(solver=cp.CLARABEL)
    except Exception as exc:
        try:
            problem.solve(solver=cp.OSQP, eps_abs=1e-5, eps_rel=1e-5,
                          **(osqp_kwargs or {}))
        except Exception as exc2:
            warn(f"CLARABEL: {exc}; OSQP: {exc2}")
            return False
    if problem.status not in ("optimal", "optimal_inaccurate"):
        warn(f"status={problem.status}")
        return False
    return True


class ModelGrid:
    """Barra 模型与回测市场的日期/代码对齐，以及风险矩阵构造。"""

    def __init__(self, model: BarraRiskModel, market: Market):
        self.model = model
        date_map = {d: i for i, d in enumerate(model.panel.dates)}
        code_map = {c: j for j, c in enumerate(model.panel.codes)}
        self.rows = np.array([date_map.get(d, -1) for d in market.dates])
        self.codes = np.array([code_map.get(c, -1) for c in market.codes])
        self.cols = np.clip(self.codes, 0, None)
        self.sample = sorted({int(t) - RISK_LAG for t in self.rows
                              if t >= RISK_LAG})
        self.spec = (ewma_var_at(model.resid_var, self.sample,
                                 model.halflife // 2)
                     if self.sample else None)
        self.spec_index = {t: i for i, t in enumerate(self.sample)}

    def has_risk(self, risk_row: int) -> bool:
        return risk_row >= 0 and risk_row in self.spec_index

    def risk_matrix(self, t: int, risk_row: int, cols: np.ndarray,
                    *, min_count: int = 1):
        """返回 ``(exp, ind, cap, good, sigma)``；不可用时返回 None。

        ``good`` 标记风格/行业/市值可用的候选；sigma 只包含 good 子集，
        调用方需用 ``good`` 同步过滤自己的索引数组。
        """
        if not self.has_risk(risk_row):
            return None
        design = self.model.design_dummy(t)
        k_style = len(STYLE)
        exp = design[cols, 1:1 + k_style]
        ind = self.model.ind[t, cols]
        cap = self.model.cap[t, cols]
        good = (np.isfinite(exp).all(axis=1) & (ind >= 0)
                & np.isfinite(cap) & (cap > 0))
        if int(good.sum()) < min_count:
            return None
        cols = cols[good]
        exp, ind, cap = exp[good], ind[good], cap[good]
        delta = self.model.specific_variance(
            risk_row, raw=self.spec[self.spec_index[risk_row]])[cols]
        factor_cov = self.model.factor_covariance(risk_row)
        if not (np.isfinite(factor_cov).all() and np.isfinite(delta).all()):
            return None
        specific = self.model.specific_covariance(risk_row, cols, delta)
        factor_design = design[cols]
        sigma = (factor_design @ factor_cov @ factor_design.T + specific) * TRADING_DAYS
        sigma = (sigma + sigma.T) / 2.0 + np.eye(len(cols)) * 1e-10
        return exp, ind, cap, good, sigma


class BarraScheme(WarnOnce, RebalanceScheme):
    """每 ``rebalance`` 日在候选池上求解均值-方差组合。

    目标 ``max α'w - (λ/2)(w-b)'Σ(w-b)``，约束 ``Σw=1``、``0≤w≤max_weight``、
    行业偏离 ``|A'w - A'b| ≤ ind_band``；``style_neutral`` 时主动风格暴露为零。
    """

    warn_label = "Barra 优化"

    def __init__(self, market: Market, model: BarraRiskModel, *,
                 universe: int = 300, rebalance: int = 10,
                 risk_aversion: float = 1.0, alpha_scale: float = ALPHA_SCALE,
                 max_weight: float = 0.05, ind_band: float = 0.10,
                 style_neutral: bool = False, turnover_penalty: float = 0.0,
                 size_filter: UniverseFilter | None = None,
                 calibrator: "AlphaCalibrator | None" = None):
        super().__init__(market)
        if rebalance < 1:
            raise ValueError("rebalance 必须大于等于 1")
        self.model = model
        self.universe = universe
        self.rebalance = rebalance
        self.risk_aversion = risk_aversion
        self.alpha_scale = alpha_scale
        self.calibrator = calibrator
        self.max_weight = max_weight
        self.ind_band = ind_band
        self.style_neutral = style_neutral
        self.turnover_penalty = turnover_penalty
        self.size_filter = size_filter if size_filter is not None else UniverseFilter()
        self.step_count = 0
        self.warned = False
        self.grid = ModelGrid(model, market)

    def reset(self) -> None:
        super().reset()
        self.step_count = 0

    def step(self, signal_idx: int) -> None:
        self.trade = False
        due = self.step_count % self.rebalance == 0
        self.step_count += 1
        if not due:
            return
        t = int(self.grid.rows[signal_idx])
        if t < 0:
            return
        weights = self.solve_weights(signal_idx, t)
        if weights is not None:
            self.apply(weights)
            self.trade = True

    def solve_weights(self, k: int, t: int) -> np.ndarray | None:
        market = self.market
        scores = market.score[k]
        delist = (market.delist[k] if market.delist is not None
                  else np.zeros(len(market.codes), dtype=bool))
        base = self.signal_universe(k) & ~delist & (self.grid.codes >= 0)
        ok = (base & np.isfinite(scores)
              & self.size_filter.mask(market, k, base_mask=base))
        idx = np.flatnonzero(ok)
        if idx.size < 20:
            return None
        if idx.size > self.universe:
            order = np.argsort(-scores[idx], kind="stable")[:self.universe]
            idx = idx[order]
        held = np.flatnonzero(self.actual_weights > 0)
        held = held[~delist[held] & (self.grid.codes[held] >= 0)
                    & np.isfinite(scores[held])]
        idx = np.union1d(idx, held)
        scores = scores[idx]

        cols = self.grid.cols[idx]
        # 缺失风格用行业内加权均值填充，避免仅因某个风格缺失就强制卖出
        got = self.grid.risk_matrix(t, t - RISK_LAG, cols, min_count=20)
        if got is None:
            return None
        exp, ind, _, good, sigma = got
        idx, cols, scores = idx[good], cols[good], scores[good]
        n = idx.size

        alpha = expected_alpha(scores, market.dates[k], self.calibrator,
                               self.alpha_scale)
        # 主动口径：μ 的截面均值扣除，目标函数使用 (w - w_bench)
        alpha = alpha - float(alpha.mean())

        n_ind = len(self.model.industries)
        weight = cp.Variable(n, nonneg=True)
        bench = np.full(n, 1.0 / n)
        reward = (alpha @ weight
                  - 0.5 * self.risk_aversion
                  * cp.quad_form(weight - bench, cp.psd_wrap(sigma)))
        bench_ind = np.bincount(ind, weights=bench, minlength=n_ind)
        industry = np.zeros((n, n_ind))
        industry[np.arange(n), ind] = 1.0
        cap = max(self.max_weight, 1.0 / n)
        constraints = [cp.sum(weight) == 1, weight <= cap,
                       cp.abs(industry.T @ weight - bench_ind)
                       <= self.ind_band]
        if self.style_neutral:
            constraints.append(exp.T @ (weight - bench) == 0)
        if self.turnover_penalty > 0:
            prev = self.actual_weights[idx]
            drift = cp.Variable(n, nonneg=True)
            constraints += [drift >= weight - prev, drift >= prev - weight]
            reward = reward - self.turnover_penalty * cp.sum(drift)
        problem = cp.Problem(cp.Maximize(reward), constraints)
        if not solve_qp(problem, self.warn_failure,
                         osqp_kwargs={"max_iter": 100_000}):
            return None
        values = np.clip(weight.value, 0.0, None)
        values[values < 1e-4] = 0.0
        total = float(values.sum())
        if total <= 0:
            return None
        out = np.zeros(len(market.codes))
        out[idx] = values / total
        return out


class BarraWeights(WarnOnce):
    """在 Buffer 选出的持仓上按风险模型重新分配权重。

    ``mode``：``equal`` / ``inv_vol`` / ``minvar`` / ``meanvar`` / ``bl``；
    ``target_vol>0`` 时按预测波动缩放总仓位；``blend`` 与等权混合。
    持仓集合不变时沿用上次权重，集合变化只调整进出成员。
    """

    warn_label = "Barra 权重"

    def __init__(self, model: BarraRiskModel, market: Market, *,
                 mode: str = "inv_vol", risk_aversion: float = 1.0,
                 alpha_scale: float = ALPHA_SCALE, max_weight: float = 0.05,
                 target_vol: float = 0.0, max_exposure: float = 1.0,
                 tau: float = 0.05, delta: float = 2.5,
                 view_scale: float = 0.1, view_conf: float = 1.0,
                 blend: float = 0.0,
                 calibrator: "AlphaCalibrator | None" = None):
        if mode not in WEIGHT_MODES:
            raise ValueError(f"未知权重模式: {mode}")
        self.model = model
        self.market = market
        self.mode = mode
        self.risk_aversion = risk_aversion
        self.alpha_scale = alpha_scale
        self.calibrator = calibrator
        self.max_weight = max_weight
        self.target_vol = target_vol
        self.max_exposure = max_exposure
        self.tau = tau
        self.delta = delta
        self.view_scale = view_scale
        self.view_conf = view_conf
        self.blend = blend
        self.warned = False
        # Buffer 的持仓集合是主规则；集合不变时沿用上次 Barra 权重，避免每日重分配
        self.last_held: tuple[int, ...] | None = None
        self.last_weights: np.ndarray | None = None
        self.grid = ModelGrid(model, market)

    def incremental_weights(self, held: np.ndarray,
                             target_sum: float) -> np.ndarray:
        """持仓集合变化时只调整进出成员，保持继续持有者的相对权重。"""
        previous = self.last_weights
        out = np.zeros(len(self.market.codes))
        if previous is None or target_sum <= 0:
            out[held] = 1.0 / held.size
            return out
        prev_held = np.flatnonzero(previous > 0)
        continuing = np.intersect1d(held, prev_held)
        entrants = np.setdiff1d(held, prev_held)
        entry_weight = target_sum / held.size
        out[entrants] = entry_weight
        cont_target = target_sum - entry_weight * entrants.size
        cont_sum = float(previous[continuing].sum())
        if continuing.size and cont_sum > 0:
            out[continuing] = previous[continuing] * (cont_target / cont_sum)
        elif continuing.size:
            out[continuing] = cont_target / continuing.size
        return out

    def reweight(self, signal_idx: int, weights: np.ndarray,
                 alpha: np.ndarray | None = None) -> np.ndarray:
        """在 weights 非零的持仓上按 Barra 协方差重新分配权重。"""
        if alpha is not None:
            alpha = np.asarray(alpha, dtype=np.float64)
            if alpha.shape != np.asarray(weights).shape:
                raise ValueError(
                    f"alpha 形状应与 weights 一致，实际 {alpha.shape} vs {np.asarray(weights).shape}")
        held = np.flatnonzero(weights > 0)
        if held.size == 0:
            return weights
        held_key = tuple(int(i) for i in held)
        # 持仓集合未变：沿用上次 Barra 权重，持仓进出由 Buffer 分位规则决定
        if (self.target_vol <= 0 and self.last_held == held_key
                and self.last_weights is not None):
            return self.last_weights.copy()
        if self.mode == "equal" and self.target_vol <= 0:
            return weights
        if held.size < 5:
            return weights
        # Barra 只调整仓位：集合变化时沿用继续持有者的相对权重，只处理进出成员
        if self.target_vol <= 0 and self.last_weights is not None:
            out = self.incremental_weights(held, float(weights.sum()))
            self.last_held = held_key
            self.last_weights = out.copy()
            return out
        t = int(self.grid.rows[signal_idx])
        risk_row = t - RISK_LAG
        # 与旧逻辑一致：任一持仓在风险模型里缺代码，整体退回 Buffer 等权
        if (self.grid.codes[held] < 0).any():
            return weights
        if held.size < 5:
            return weights
        cols = self.grid.cols[held]
        got = self.grid.risk_matrix(t, risk_row, cols, min_count=held.size)
        # Barra 只分配仓位，不改变 Buffer 的持仓集合；无法建模时退回 Buffer 等权
        if got is None:
            return weights
        exp, ind, _, good, sigma = got
        out = np.zeros(len(weights))
        held, cols = held[good], cols[good]
        exp, ind = exp[good], ind[good]
        n = held.size

        if self.mode == "equal":
            out[held] = self.cap_weights(np.full(n, 1.0 / n))
        elif self.mode == "inv_vol":
            vol = np.sqrt(np.maximum(np.diag(sigma), 1e-12))
            raw = 1.0 / vol
            out[held] = self.cap_weights(raw / raw.sum())
        else:
            weight = cp.Variable(n, nonneg=True)
            bench = np.full(n, 1.0 / n)
            # 主动风险：(w - w_bench)' Σ (w - w_bench)
            risk = cp.quad_form(weight - bench, cp.psd_wrap(sigma))
            if self.mode == "bl":
                view = self.expected_return(held, signal_idx, alpha)
                mu = self.black_litterman(t, cols, held, sigma, signal_idx,
                                           alpha, view=view)
                mu = mu - float(mu.mean())
                objective = cp.Maximize(
                    mu @ weight - 0.5 * self.risk_aversion * risk)
            elif self.mode == "meanvar":
                a = self.expected_return(held, signal_idx, alpha)
                a = a - float(a.mean())
                objective = cp.Maximize(
                    a @ weight - 0.5 * self.risk_aversion * risk)
            else:
                objective = cp.Minimize(risk)
            cap = max(self.max_weight, 1.0 / n)
            problem = cp.Problem(objective, [cp.sum(weight) == 1, weight <= cap])
            if not solve_qp(problem, self.warn_failure):
                return weights
            values = np.clip(weight.value, 0.0, None)
            # 保留 Buffer 的全部持仓：给极小权重兜底，避免优化器把成员清零
            values = np.maximum(values, 1e-6)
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
        else:
            self.last_held = held_key
            self.last_weights = out.copy()
        return out

    def expected_return(self, held: np.ndarray, signal_idx: int,
                         alpha: np.ndarray | None) -> np.ndarray:
        """返回持仓上的年化主动预期收益；优先使用 μ 标定。"""
        source = alpha if alpha is not None else self.market.score[signal_idx]
        return expected_alpha(np.asarray(source[held], dtype=float),
                              self.market.dates[signal_idx],
                              self.calibrator, self.alpha_scale)

    def black_litterman(self, t: int, cols: np.ndarray, held: np.ndarray,
                         sigma: np.ndarray, signal_idx: int,
                         alpha: np.ndarray | None,
                         view: np.ndarray | None = None) -> np.ndarray:
        """Black-Litterman 后验收益：市值均衡先验加 alpha 观点。"""
        cap = np.asarray(self.model.cap[t, cols], dtype=float)
        cap = np.where(np.isfinite(cap) & (cap > 0), cap, 0.0)
        prior = cap / cap.sum() if cap.sum() > 0 else np.full(held.size, 1.0 / held.size)
        pi = self.delta * sigma @ prior
        if view is None:
            source = alpha if alpha is not None else self.market.score[signal_idx]
            view = (cross_section_z(np.asarray(source[held], dtype=float))
                    * self.view_scale)
        view = np.asarray(view, dtype=float)
        view = view - float(view.mean())
        tau_sigma = self.tau * sigma
        omega = np.diag(np.maximum(np.diag(sigma) * self.tau / self.view_conf, 1e-12))
        system = tau_sigma + omega
        try:
            adjustment = np.linalg.solve(system, view - pi)
        except np.linalg.LinAlgError:
            adjustment = np.linalg.pinv(system) @ (view - pi)
        return pi + tau_sigma @ adjustment

    def cap_weights(self, values: np.ndarray) -> np.ndarray:
        # 保留正权重下限，避免权重方案改变 Buffer 的持仓集合
        values = np.maximum(values, 1e-6)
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


MODEL_HISTORY_DAYS = 252
EXPOSURE_WARMUP_DAYS = 300
DEFAULT_TARGET = ORIGIN_DB.parent / "target_y_neutralized.parquet"


def run_barra_backtest(
        run: str | Path, *,
        start: dt.date = dt.date(2020, 1, 1),
        end: dt.date = dt.date.today(),
        mode: str = "buffer",
        weight_mode: str = "equal",
        top_k: int = 50,
        universe: int = 300,
        rebalance: int = 10,
        risk_aversion: float = 1.0,
        alpha_scale: float = ALPHA_SCALE,
        mu_mode: str = "calibrated",
        target_path: Path = DEFAULT_TARGET,
        mu_horizon: int = 10,
        mu_window: int = 252,
        mu_min_days: int = 120,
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
        commission_rate: float = COST_COMMISION_RATE,
        trend_window: int = 0,
        trend_low: float = 0.5,
        trend_exit: float | None = None,
        lookback_days: int = 900,
        size_q_lo: float | None = SIZE_Q_LO,
        size_q_hi: float | None = SIZE_Q_HI,
        min_ff_cap_yi: float | None = None,
        min_adv_yi: float | None = None,
        exclude_st: bool = True,
        weight_path: Path | None = None) -> dict:
    """Barra 组合回测编排。

    ``buffer``：BufferScheme 选股后按 ``weight_mode`` 分配；``optimizer``：
    候选池上直接求解。``mu_mode="calibrated"`` 用 ``y_excess_h`` 估计 μ，
    失败回退 ``alpha_scale``。``lookback_days`` 中最后 252 个交易日估计因子
    收益，更早部分用于暴露预热。返回 ``frame`` / ``summary`` / ``scheme`` /
    ``model`` / ``market`` / ``risk_model``。
    """
    if mode not in ("buffer", "optimizer"):
        raise ValueError(f"未知模式: {mode}")
    if weight_mode not in WEIGHT_MODES:
        raise ValueError(f"未知权重模式: {weight_mode}")
    if mu_mode not in ("calibrated", "heuristic"):
        raise ValueError(f"未知 μ 模式: {mu_mode}")
    run = Path(run)
    all_preds = (pl.read_parquet(run / "predictions.parquet")
                 .select(["trade_date", "stock_code", "score"])
                 .unique(subset=["trade_date", "stock_code"], keep="last"))
    preds = all_preds.filter(pl.col("trade_date").is_between(start, end))
    if preds.is_empty():
        raise ValueError(f"{run} 在 {start} ~ {end} 无预测")
    calibrator = None
    if mu_mode == "calibrated":
        try:
            calibrator = build_mu_calibration(
                all_preds, Path(target_path), horizon=mu_horizon,
                window=mu_window, min_days=mu_min_days)
        except Exception as exc:  # 标定失败不能阻断回测，回退到 alpha_scale
            logger.warning("μ 标定失败，回退 alpha_scale：%s", exc)
    loader = ReturnLoader(start, end, status_db=STATUS_DB,
                          panel_start=start - dt.timedelta(days=lookback_days))
    rets = loader.frame()
    market = build_market(preds, rets)

    frame = load_panel(start - dt.timedelta(days=lookback_days), end,
                       frame=loader.stock_panel())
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

    size_filter = UniverseFilter(
        size_q_lo=size_q_lo, size_q_hi=size_q_hi,
        min_ff_cap_yi=min_ff_cap_yi, min_adv_yi=min_adv_yi,
        exclude_st=exclude_st)
    if mode == "buffer":
        scheme = BufferScheme(market, top_k, size_filter=size_filter)
        risk_model = BarraWeights(
            model, market, mode=weight_mode, risk_aversion=risk_aversion,
            alpha_scale=alpha_scale, max_weight=max_weight,
            target_vol=target_vol, max_exposure=max_exposure,
            tau=tau, delta=delta, view_scale=view_scale,
            view_conf=view_conf, blend=blend, calibrator=calibrator)
    else:
        scheme = BarraScheme(
            market, model, universe=universe, rebalance=rebalance,
            risk_aversion=risk_aversion, alpha_scale=alpha_scale,
            max_weight=max_weight, ind_band=ind_band,
            style_neutral=style_neutral, turnover_penalty=turnover_penalty,
            size_filter=size_filter, calibrator=calibrator)
        risk_model = None
    result, summary = run_scheme(
        scheme, start, end, commission_rate=commission_rate,
        trend_window=trend_window,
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
    ap.add_argument("--alpha-scale", type=float, default=ALPHA_SCALE,
                    help="无 μ 标定时每单位 z-score 的预期日收益 fallback")
    ap.add_argument("--mu-mode", choices=("calibrated", "heuristic"),
                    default="calibrated",
                    help="calibrated 用标签估计 μ；heuristic 用 alpha_scale")
    ap.add_argument("--target", type=Path, default=DEFAULT_TARGET,
                    help="含 y_excess_h 的标签文件")
    ap.add_argument("--mu-horizon", type=int, default=10)
    ap.add_argument("--mu-window", type=int, default=252)
    ap.add_argument("--mu-min-days", type=int, default=120)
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
    ap.add_argument("--commission-rate", type=float,
                    default=COST_COMMISION_RATE, help="账户佣金费率")
    ap.add_argument("--trend-window", type=int, default=0)
    ap.add_argument("--trend-low", type=float, default=0.5)
    ap.add_argument("--trend-exit", type=float, default=None)
    ap.add_argument("--size-q-lo", type=float, default=SIZE_Q_LO,
                    help="每日 log 自由流通市值下分位（0~1，0 表示不设下界）")
    ap.add_argument("--size-q-hi", type=float, default=SIZE_Q_HI,
                    help="每日 log 自由流通市值上分位（0~1，1 表示不设上界）")
    ap.add_argument("--min-ff-cap-yi", type=float, default=None,
                    help="最低自由流通市值（亿元）")
    ap.add_argument("--min-adv-yi", type=float, default=None,
                    help="最低 20 日平均成交额（亿元）")
    ap.add_argument("--include-st", action="store_false", dest="exclude_st",
                    default=True,
                    help="允许新买入 ST 股票（默认排除）")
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
        alpha_scale=args.alpha_scale, mu_mode=args.mu_mode,
        target_path=args.target, mu_horizon=args.mu_horizon,
        mu_window=args.mu_window, mu_min_days=args.mu_min_days,
        max_weight=args.max_weight,
        dd_trigger=args.dd_trigger, dd_brake=args.dd_brake,
        dd_release=args.dd_release,
        vol_target=args.vol_target, vol_window=args.vol_window,
        rebuy_return=args.rebuy_return, trend_min_days=args.trend_min_days,
        commission_rate=args.commission_rate, trend_window=args.trend_window,
        trend_low=args.trend_low, trend_exit=args.trend_exit,
        size_q_lo=args.size_q_lo, size_q_hi=args.size_q_hi,
        min_ff_cap_yi=args.min_ff_cap_yi, min_adv_yi=args.min_adv_yi,
        exclude_st=args.exclude_st,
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
