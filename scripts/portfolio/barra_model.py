"""Barra 风格风险模型（CNE5 近似）：暴露、截面回归、协方差与特异风险。

与 CNE5 的差异、公式与数据限制见同目录 ``README.md``。
"""
from __future__ import annotations

import datetime as dt
import logging
import pickle
import json
from operator import itemgetter
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from scripts.common.dates import to_date
from scripts.common.paths import FINANCIAL_PIT, ORIGIN_DB, RISK_FREE, SW_INDUSTRY
from scripts.common.universe import MAINBOARD_PREFIX
from scripts.common.windows import TRADING_DAYS
from scripts.portfolio.utils import *

logger = logging.getLogger("risk_model")

STYLE = ["Beta", "Momentum", "Size", "EarningsYield", "ResidualVol",
         "Growth", "BookToPrice", "Leverage", "Liquidity", "NonlinearSize"]

UNIVERSE_DEMEAN = {"Size", "NonlinearSize", "Beta"}
WINSOR = 3.0
MIN_BETA_OBS = 120
MIN_STOCKS = 200
SHRINK_K = 40
EIGEN_SHRINK = 0.5
VOL_FLOOR = 0.5
VOL_CEILING = 2.0

# CNE5 descriptor parameters
BETA_WINDOW = 252
BETA_HALFLIFE = 63  # Beta 与 HSIGMA 共用
DASTD_HALFLIFE = 42
MOMENTUM_WINDOW = 504
MOMENTUM_LAG = 21
MOMENTUM_HALFLIFE = 126
CMRA_MONTHS = 12
CMRA_MONTH_LEN = 21

RESVOL_WEIGHTS = (0.74, 0.16, 0.10)
LIQUIDITY_WEIGHTS = (0.35, 0.35, 0.30)
LEVERAGE_WEIGHTS = (0.38, 0.35, 0.27)

def eigen_adjust(cov: np.ndarray, shrink: float = EIGEN_SHRINK) -> np.ndarray:
    """低于均值的特征值向均值收缩，缩放后保持协方差矩阵的迹。"""
    value, vector = np.linalg.eigh((cov + cov.T) / 2.0)
    mean = value.mean()
    adjusted = np.where(value < mean, value + shrink * (mean - value), value)
    adjusted *= value.sum() / adjusted.sum()
    return (vector * np.maximum(adjusted, 1e-12)) @ vector.T


def volatility_adjust(cov: np.ndarray, factor: np.ndarray, end: int,
                      window: int = TRADING_DAYS,
                      floor: float = VOL_FLOOR,
                      ceiling: float = VOL_CEILING) -> np.ndarray:
    """近 252 日因子收益的 Mahalanobis 尺度校准（CNE5 VRA 的稳健近似）。

    用 ``stat`` 的 99% Winsorized mean 除以因子数估计尺度，允许上调或下调，
    并限制在 ``[floor, ceiling]``；完整 CNE5 VRA 的模拟/Eigenfactor 步骤
    未实现，见模块 docstring。
    """
    recent = factor[max(0, end - window + 1): end + 1]
    recent = recent[np.isfinite(recent).all(axis=1)]
    if recent.shape[0] < 60:
        return cov
    stat = np.einsum("ij,jk,ik->i", recent, np.linalg.pinv(cov), recent)
    stat = stat[np.isfinite(stat)]
    if stat.size < 20:
        return cov
    k = cov.shape[0]
    # Winsorized mean：保留尾部信息，但不让单个极端统计量主导尺度
    upper = max(float(np.percentile(stat, 99.0)), 1.0)
    winsor = np.clip(stat, 0.0, upper)
    scale = np.sqrt(max(float(np.mean(winsor)) / k, 1e-12))
    return cov * float(np.clip(scale, floor, ceiling)) ** 2


def load_panel(start: dt.date, end: dt.date, db: Path = ORIGIN_DB,
               frame: pl.DataFrame | None = None) -> pl.DataFrame:
    """读取主板行情/股本/估值/行业，过滤行业为空与无有效报价的股票。

    ``frame`` 非空时复用 ``ReturnLoader.stock_panel()``，避免重复读库。
    """
    if frame is None:
        sw_path = SW_INDUSTRY.as_posix().replace("'", "''")
        con = duckdb.connect(str(db), read_only=True)
        query = f"""
        SELECT s.stock_code,
            s.date AS trade_date,
            s.open * s.adj_factor AS open,
            s.close * s.total_share AS cap,
            s.close * s.adj_factor AS close,
            s.volume / 10 AS volume,
            s.pe_ttm, s.pb,
            s.free_float_share, s.total_share,
            sw.sw_lvl1_code AS industry
        FROM stock_daily s
        LEFT JOIN read_parquet('{sw_path}') sw
          ON sw.stock_code = s.stock_code AND sw.date = s.date
        WHERE s.date BETWEEN ? and ?
        """
        frame = con.execute(query, [start, end]).pl()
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

def ffill_column(values: np.ndarray) -> np.ndarray:
    """按列前值填充，保留上市前的空值。"""
    idx = np.where(np.isfinite(values), np.arange(values.shape[0])[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return values[idx, np.arange(values.shape[1])]

class MarketPanel:
    """行情长表的矩阵化视图，供风险模型按 (日期, 代码) 取数。"""

    def __init__(self, frame: pl.DataFrame, start: dt.date):
        self.frame = frame
        self.dates = sorted(frame["trade_date"].unique().to_list())
        self.codes = sorted(frame["stock_code"].unique().to_list())
        self.build_rows = [i for i, d in enumerate(self.dates) if d >= start]
        self.date_index = pl.DataFrame({"trade_date": self.dates}).with_row_index("row_pos")
        self.code_index = pl.DataFrame({"stock_code": self.codes}).with_row_index("code_pos")

    def grid(self, column: str, fill=float("nan"), dtype=np.float64,
             frame: pl.DataFrame | None = None) -> np.ndarray:
        """把长表列铺成 (T, N) 矩阵，缺失填 fill；frame 缺省用面板自身。"""
        source = self.frame if frame is None else frame
        joined = (source.select(["trade_date", "stock_code", column])
                  .join(self.date_index, on="trade_date", how="inner")
                  .join(self.code_index, on="stock_code", how="inner"))
        out = np.full((len(self.dates), len(self.codes)), fill, dtype=dtype)
        out[joined["row_pos"].to_numpy(), joined["code_pos"].to_numpy()] = (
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
    """Barra 风险模型：暴露、截面回归、因子协方差与特异风险。

    ``halflife`` 只控制因子协方差 EWMA；CNE5 描述符窗口固定，见 README.md。
    """

    def __init__(self, panel: MarketPanel, halflife: int = 90,
                 financials: pl.DataFrame | str | Path | None = None,
                 risk_free: pl.DataFrame | str | Path | None = None,
                 use_financials: bool = True,
                 use_risk_free: bool = True):
        self.panel = panel
        self.halflife = halflife
        self.rows = panel.build_rows
        self.ind, self.industries = panel.industry_grid()
        self.cap = None
        self.pb = None
        self.a2e = None
        self.lta = None
        self.growth = None
        self.growth_cne5 = None
        self.eps_ttm = None
        self.mb_revenue = None
        self.cfo_to_or = None
        self.ebit_to_or = None
        self.ebit_to_interest = None
        self.total_share = None
        self.ebit_ev_cache = None
        self.rf = None
        self.rf_known = None
        self.exposure = None
        self.ind_mean = None
        self.factor = None
        self.factor_dummy = None
        self.resid_var = None
        self.residual = None
        self.r2 = None
        self.coverage = None
        self.factor_cov_path = None
        self.optimizer = None
        self.bias_cache = None
        self.financials_source = financials
        self.risk_free_source = risk_free
        self.use_financials = use_financials
        self.use_risk_free = use_risk_free
        self.n_industries = len(self.industries)
        # 市场因子 + 10 个风格 + K 个行业因子（CNE5 约束：行业收益市值加权零和）
        self.names = ["Market"] + STYLE + list(self.industries)
        # 协方差/风险投影用省略基准行业的满秩表示，避免零和约束导致奇异
        self.names_dummy = (["Market"] + STYLE
                            + list(self.industries[:-1]))

    def load(self) -> None:
        """装载价格、市值、换手、估值、PIT 财务与次日收益矩阵。"""
        panel = self.panel
        self.open_px = panel.grid("open")
        self.cap = panel.grid("cap")
        free_share = panel.grid("free_float_share")
        volume = panel.grid("volume")
        self.turnover = np.where(free_share > 0, volume / free_share / 100.0, np.nan)
        self.load_financials()

        pe = panel.grid("pe_ttm")
        pb = panel.grid("pb")
        self.pb = pb
        self.bp = np.where(pb != 0, 1.0 / pb, np.nan)
        # 亏损股 paid pe_ttm 常置空：用 fina_indicator 的 eps 做 PIT 回填。
        # cap 为万元、paid total_share 为万股，cap/total_share 即原始收盘价（元）。
        pe_bs = np.full(pe.shape, np.nan)
        if self.eps_ttm is not None and "total_share" in panel.frame.columns:
            self.total_share = panel.grid("total_share")
            raw_close = np.where(self.total_share > 0,
                                 self.cap / self.total_share, np.nan)
            # TTM EPS 可能为 0（盈亏相抵），先置空分母再除，避免 0 除告警
            safe_eps = np.where(np.isfinite(self.eps_ttm)
                                & (self.eps_ttm != 0),
                                self.eps_ttm, np.nan)
            pe_bs = np.where((self.total_share > 0) & np.isfinite(safe_eps),
                             raw_close / safe_eps, np.nan)
        missing = ~np.isfinite(pe) | (pe == 0)
        filled = missing & np.isfinite(pe_bs)
        pe = np.where(filled, pe_bs, pe)
        # CNE5 的 ETOP/BTOP 保留符号；pe/pb 为 0 时无定义
        self.ep = np.where(pe != 0, 1.0 / pe, np.nan)
        logger.info("ETOP: pe 缺失/为 0 的单元 %d 个，fina_indicator eps 回填 %d 个",
                    int(missing.sum()), int(filled.sum()))
        del pe, pb

        filled_px = ffill_column(self.open_px)
        ret = np.full_like(filled_px, np.nan)
        ret[:-1] = filled_px[1:] / filled_px[:-1] - 1.0
        self.forward = np.full_like(ret, np.nan)
        self.forward[:-1] = ret[1:]

        self.load_risk_free()

    @staticmethod
    def read_table(source, path: Path, label: str) -> pl.DataFrame | None:
        """DataFrame / 路径 → DataFrame；文件不存在返回 None。"""
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                logger.warning("%s %s 不存在", label, path)
                return None
            return pl.read_parquet(path)
        return source

    def load_financials(self) -> None:
        """读取财务 PIT 面板，保持 pub_date as-of 网格。"""
        source = self.financials_source
        if source is None and self.use_financials:
            source = Path(FINANCIAL_PIT) if Path(FINANCIAL_PIT).exists() else None
            if source is None:
                logger.warning("未找到财务 PIT 面板 %s，Growth 回退旧 ROE 代理，"
                               "Leverage 置空", FINANCIAL_PIT)
        source = self.read_table(source, Path(FINANCIAL_PIT), "财务 PIT 面板")
        if source is None or source.is_empty():
            return
        required = {"stock_code", "stat_date", "pub_date"}
        if not required.issubset(source.columns):
            raise ValueError(f"财务面板缺少列 {sorted(required - set(source.columns))}")
        self.a2e = self.asof_grid(source, "asset_to_equity")
        self.lta = self.asof_grid(source, "liability_to_asset")
        self.growth = self.asof_grid(source, "growth_5y")
        self.growth_cne5 = self.asof_grid(source, "growth_cne5")
        self.eps_ttm = self.asof_grid(source, "eps_ttm")
        self.mb_revenue = self.asof_grid(source, "mb_revenue")
        self.cfo_to_or = self.asof_grid(source, "cfo_to_or")
        self.ebit_to_or = self.asof_grid(source, "ebit_to_or")
        self.ebit_to_interest = self.asof_grid(source, "ebit_to_interest")
        for name, grid in (("assetToEquity", self.a2e),
                           ("liabilityToAsset", self.lta),
                           ("growth_5y", self.growth),
                           ("growth_cne5", self.growth_cne5),
                           ("eps_ttm", self.eps_ttm),
                           ("mb_revenue", self.mb_revenue),
                           ("cfo_to_or", self.cfo_to_or),
                           ("ebit_to_or", self.ebit_to_or)):
            cover = (float(np.isfinite(grid[self.rows]).mean())
                     if len(self.rows) else 0.0)
            logger.info("财务 PIT %s 覆盖率 %.1f%%", name, 100 * cover)

    def asof_grid(self, frame: pl.DataFrame, column: str) -> np.ndarray:
        """把 (stock, pub_date, value) 事件表铺成 (T, N) 的 as-of 前向网格。

        每条记录从 ``pub_date`` 起生效，同一 pub_date 以 stat_date 较晚者为准；
        后续记录缺该字段时不覆盖旧值，避免财报缺项凭空制造 NaN。
        """
        shape = (len(self.panel.dates), len(self.panel.codes))
        if column not in frame.columns:
            return np.full(shape, np.nan)
        clean = (frame.select(["stock_code", "pub_date", "stat_date", column])
                 .drop_nulls(["stock_code", "pub_date", "stat_date"])
                 .with_columns(pl.col("pub_date").cast(pl.Date),
                               pl.col("stat_date").cast(pl.Date))
                 # 公告日早于报告期的异常记录以报告期为最早可见时点
                 .with_columns(pl.max_horizontal(
                     pl.col("pub_date"), pl.col("stat_date")).alias("pub_date"))
                 .filter(pl.col(column).is_not_null()))
        if clean.is_empty():
            return np.full(shape, np.nan)
        code_map = {code: j for j, code in enumerate(self.panel.codes)}
        dates = np.array(self.panel.dates, dtype="datetime64[D]")
        buckets: dict[int, list[tuple[dt.date, dt.date, float]]] = {}
        for code, pub_date, stat_date, value in zip(
                clean["stock_code"], clean["pub_date"],
                clean["stat_date"], clean[column]):
            j = code_map.get(code)
            if j is not None:
                buckets.setdefault(j, []).append(
                    (pub_date, stat_date, float(value)))
        out = np.full(shape, np.nan)
        for j, records in buckets.items():
            records.sort(key=itemgetter(0, 1))
            arr = np.full(len(dates), np.nan)
            for pub_date, _, value in records:
                idx = int(np.searchsorted(dates, np.datetime64(pub_date, "D"),
                                          side="left"))
                if idx < len(arr):
                    arr[idx] = value
            mask = np.isfinite(arr)
            if not mask.any():
                continue
            pos = np.where(mask, np.arange(len(arr)), 0)
            np.maximum.accumulate(pos, out=pos)
            out[:, j] = arr[pos]
        return out

    def load_risk_free(self) -> None:
        """读取 PIT 风险利率并对齐交易日；缺失时退化为零利率。"""
        source = self.risk_free_source
        if source is None and self.use_risk_free:
            source = Path(RISK_FREE) if Path(RISK_FREE).exists() else None
            if source is None:
                logger.warning("未找到无风险利率 %s，Beta 使用零利率", RISK_FREE)
        source = self.read_table(source, Path(RISK_FREE), "无风险利率")
        n = len(self.panel.dates)
        if source is None or source.is_empty():
            self.rf = np.zeros(n)
            self.rf_known = np.zeros(n)
            return
        missing = {"date", "rf_daily"} - set(source.columns)
        if missing:
            raise ValueError(f"风险利率缺少列 {sorted(missing)}")
        mapping = dict(zip(source["date"].cast(pl.Date).to_list(),
                           source["rf_daily"].to_list()))
        values = np.array([mapping.get(d, np.nan) for d in self.panel.dates],
                          dtype=np.float64)
        pos = np.where(np.isfinite(values), np.arange(values.size), 0)
        np.maximum.accumulate(pos, out=pos)
        values = values[pos]
        finite = np.flatnonzero(np.isfinite(values))
        if finite.size:
            values[:finite[0]] = values[finite[0]]
        else:
            values[:] = 0.0
        self.rf = values
        # t 日返回区间是 t-1 -> t，使用区间开始时的利率，避免未来信息
        self.rf_known = np.zeros_like(values)
        self.rf_known[1:] = values[:-1]
        logger.info("风险利率 %d 日 | 年化均值 %.2f%%",
                    n, 100 * float(np.mean(values) * TRADING_DAYS))

    def build_exposures(self) -> dict[str, np.ndarray]:
        """构造 t 日收盘可得的 CNE5 原始描述符。"""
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

        rf = (self.rf_known if self.rf_known is not None
              else np.zeros(total, dtype=np.float64))
        rf_daily = (self.rf if self.rf is not None
                    else np.zeros(total, dtype=np.float64))
        excess = known - rf[:, None]
        market_excess = mkt_known - rf

        beta, hsigma = self.beta(excess, market_excess)
        momentum = self.momentum(ret, rf_daily)
        dastd = self.dastd(excess)
        log_excess = np.log1p(known) - np.log1p(rf)[:, None]
        cmra = self.cmra(log_excess)
        resvol = self.resvol(dastd, cmra, hsigma, beta)

        if (self.growth_cne5 is not None
                and np.isfinite(self.growth_cne5[self.rows]).any()):
            growth = self.growth_cne5
        elif self.growth is not None and np.isfinite(self.growth[self.rows]).any():
            growth = self.growth
        else:
            growth = self.legacy_growth()
            if self.growth is not None or self.growth_cne5 is not None:
                logger.warning("财务面板无有效 Growth 描述符，回退旧 ROE 代理")

        return {
            "Beta": beta,
            "Momentum": momentum,
            "Size": np.log(np.where(self.cap > 0, self.cap, np.nan)),
            "EarningsYield": self.earnings_yield(),
            "ResidualVol": resvol,
            "Growth": growth,
            "BookToPrice": self.bp,
            "Leverage": self.leverage(),
            "Liquidity": self.liquidity(),
        }

    def legacy_growth(self) -> np.ndarray:
        """旧口径：ROE（ep/bp）的 1 年同比；仅在财务面板不可用时兜底。"""
        roe = np.where((self.ep > 0) & (self.bp > 0), self.ep / self.bp, np.nan)
        growth = np.full(roe.shape, np.nan)
        growth[TRADING_DAYS:] = roe[TRADING_DAYS:] / roe[:-TRADING_DAYS] - 1.0
        return growth

    def cashflow_yield(self) -> np.ndarray | None:
        """CETOP 代理：CFOToOR × MBRevenue / 总市值（CFO 现金流收益率）。"""
        if self.cfo_to_or is None or self.mb_revenue is None:
            return None
        cap_yuan = self.cap * 1e4  # 万元 → 元
        cfo = self.cfo_to_or * self.mb_revenue  # 元
        return np.where(cap_yuan > 0, cfo / cap_yuan, np.nan)

    def earnings_yield(self) -> np.ndarray:
        """CNE5 EarningsYield 的可得成分：0.11 ETOP + 0.21 CETOP 代理。"""
        cetop = self.cashflow_yield()
        if cetop is not None and np.isfinite(cetop[self.rows]).any():
            return self.weighted_z((self.ep, cetop), (0.11, 0.21))
        return self.ep

    def ebit_ev(self, end: int | None = None) -> np.ndarray | None:
        """EBIT/EV 诊断。

        EBIT = ``ebit_to_or × MBRevenue``；EV = 总市值 + 总负债（无现金/
        带息债务拆分）。``ebitToInterest`` 是利息保障倍数，不是 EV。
        ``end`` 给定时只计算该日截面（返回 ``(N,)``），避免保存全网格。
        """
        if (self.ebit_to_or is None or self.mb_revenue is None
                or self.a2e is None or self.lta is None or self.pb is None):
            return None
        if end is not None:
            be = np.where(self.pb[end] > 0, self.cap[end] / self.pb[end], np.nan)
            ta = be * np.where(self.a2e[end] > 0, self.a2e[end], np.nan)
            lta = np.where((self.lta[end] >= 0) & (self.lta[end] < 1),
                           self.lta[end], np.nan)
            ev = self.cap[end] + lta * ta
            ebit = self.ebit_to_or[end] * self.mb_revenue[end]
            return np.where(ev > 0, (ebit * 1e-4) / ev, np.nan)
        if self.ebit_ev_cache is None:
            be = np.where(self.pb > 0, self.cap / self.pb, np.nan)
            ta = be * np.where(self.a2e > 0, self.a2e, np.nan)
            lta = np.where((self.lta >= 0) & (self.lta < 1), self.lta, np.nan)
            tl = lta * ta
            ev = self.cap + tl
            ebit = self.ebit_to_or * self.mb_revenue  # 元
            self.ebit_ev_cache = np.where(
                ev > 0, (ebit * 1e-4) / ev, np.nan)
        return self.ebit_ev_cache

    def interest_coverage(self) -> np.ndarray | None:
        """利息保障倍数（EBIT/利息费用）；仅作诊断，不属于 EV。"""
        return self.ebit_to_interest

    def cross_section_z(self, values: np.ndarray) -> np.ndarray:
        """逐日截面 z-score：市值加权均值、等权 std、±3 截尾。

        这是 CNE5 成分标准化的稳健近似；只在建模日 ``self.rows`` 上计算。
        """
        out = np.full(values.shape, np.nan, dtype=np.float64)
        for t in self.rows:
            v = values[t]
            cap = self.cap[t]
            ok = np.isfinite(v) & np.isfinite(cap) & (cap > 0)
            n = int(ok.sum())
            if n < MIN_STOCKS:
                continue
            vv = v[ok]
            ww = cap[ok]
            mean = float((vv * ww).sum() / ww.sum())
            std = float(np.sqrt(np.mean((vv - mean) ** 2)))
            if std <= 1e-12:
                continue
            z = np.clip((vv - mean) / std, -WINSOR, WINSOR)
            out[t, ok] = z
        return out

    def weighted_z(self, parts, weights) -> np.ndarray:
        """成分先逐日 z-score，再按 CNE5 权重合成；缺失成分按可用权重归一。"""
        z = np.stack([self.cross_section_z(part) for part in parts])
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        valid = np.isfinite(z)
        num = np.nansum(z * w[:, None, None], axis=0)
        den = np.sum(valid * w[:, None, None], axis=0)
        out = np.full(z.shape[1:], np.nan, dtype=np.float64)
        np.divide(num, den, out=out, where=den > 0)
        return out

    def orthogonalize(self, target: np.ndarray, regressor: np.ndarray) -> np.ndarray:
        """逐日市值加权回归 ``target ~ 1 + regressor``，返回残差。"""
        out = np.full(target.shape, np.nan, dtype=np.float64)
        for t in self.rows:
            y = target[t]
            x = regressor[t]
            cap = self.cap[t]
            ok = (np.isfinite(y) & np.isfinite(x)
                  & np.isfinite(cap) & (cap > 0))
            if int(ok.sum()) < MIN_STOCKS:
                continue
            ww = cap[ok]
            xv = x[ok]
            yv = y[ok]
            sw = ww.sum()
            mx = float((ww * xv).sum() / sw)
            my = float((ww * yv).sum() / sw)
            sxx = float((ww * (xv - mx) ** 2).sum())
            sxy = float((ww * (xv - mx) * (yv - my)).sum())
            if sxx <= 1e-16:
                continue
            b = sxy / sxx
            a = my - b * mx
            out[t, ok] = yv - a - b * xv
        return out

    def leverage(self) -> np.ndarray:
        """Leverage = 0.38 MLEV + 0.35 DTOA + 0.27 BLEV。

        ``BE = cap/pb``，``TA = BE·assetToEquity``，``TL = lta·TA``；用总负债
        代理带息债务，MLEV/BLEV 为近似（详见 README.md）。
        """
        nan = np.full(self.cap.shape, np.nan)
        if self.a2e is None or self.lta is None or self.pb is None:
            return nan
        a2e = np.where(self.a2e > 0, self.a2e, np.nan)
        lta = np.where((self.lta >= 0) & (self.lta < 1), self.lta, np.nan)
        be = np.where(self.pb > 0, self.cap / self.pb, np.nan)
        ta = be * a2e
        tl = lta * ta
        me = np.where(self.cap > 0, self.cap, np.nan)
        mlev = np.where(me > 0, (me + tl) / me, np.nan)
        blev = np.where(be > 0, (me + tl) / be, np.nan)
        return self.weighted_z((mlev, lta, blev), LEVERAGE_WEIGHTS)

    def beta(self, y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """252 日 EWMA 市场模型回归，返回 Beta 与 HSIGMA。"""
        beta = np.full(y.shape, np.nan, dtype=np.float64)
        hsigma = np.full(y.shape, np.nan, dtype=np.float64)
        beta_kernel(y, np.asarray(x, dtype=np.float64), beta, hsigma,
                     BETA_WINDOW, BETA_HALFLIFE, MIN_BETA_OBS)
        return beta, hsigma

    def dastd(self, excess: np.ndarray) -> np.ndarray:
        """252 日、半衰期 42 的日超额收益 EWMA 波动（DASTD）。"""
        out = np.full(excess.shape, np.nan, dtype=np.float64)
        ewma_std_kernel(excess, out, BETA_WINDOW, DASTD_HALFLIFE, MIN_BETA_OBS)
        return out

    def cmra(self, log_excess: np.ndarray) -> np.ndarray:
        """12 个 21 日月的累计超额对数收益极差（CMRA）。"""
        out = np.full(log_excess.shape, np.nan, dtype=np.float64)
        cmra_kernel(log_excess, out, CMRA_MONTHS, CMRA_MONTH_LEN, MIN_COVERAGE)
        return out

    def resvol(self, dastd: np.ndarray, cmra: np.ndarray,
                hsigma: np.ndarray, beta: np.ndarray) -> np.ndarray:
        """CNE5 ResidualVol 组合，并对 Beta 做截面正交。"""
        composite = self.weighted_z((dastd, cmra, hsigma), RESVOL_WEIGHTS)
        return self.orthogonalize(composite, beta)

    def momentum(self, ret: np.ndarray, rf: np.ndarray) -> np.ndarray:
        """504 日、滞后 21 日、半衰期 126 的 EWMA 超额对数收益（RSTR）。"""
        out = np.full(ret.shape, np.nan, dtype=np.float64)
        momentum_kernel(ret, np.asarray(rf, dtype=np.float64), out,
                         MOMENTUM_WINDOW, MOMENTUM_LAG, MOMENTUM_HALFLIFE,
                         MIN_COVERAGE)
        return out

    def liquidity(self) -> np.ndarray:
        """Liquidity = 0.35 STOM + 0.35 STOQ + 0.30 STOA。"""
        ok = np.isfinite(self.turnover)
        return self.weighted_z(
            (turnover_log_sum(self.turnover, ok, CMRA_MONTH_LEN),
             turnover_log_sum(self.turnover, ok, 3 * CMRA_MONTH_LEN),
             turnover_log_sum(self.turnover, ok, 12 * CMRA_MONTH_LEN)),
            LIQUIDITY_WEIGHTS)

    def standardize(self, raw: dict[str, np.ndarray]) -> None:
        """MAD 缩尾 → 行业(或全市场)市值加权去均值 → 等权标准化。

        NonlinearSize 先对标准化 Size 取三次方，再对 Size 做截面正交，最后
        标准化，避免与 Size 的共线性。
        """
        base = self.base_mask()
        out, means = {}, {}
        for name, values in raw.items():
            out[name], means[name] = self.standardize_one(
                values, name not in UNIVERSE_DEMEAN, base)
        size = out["Size"].astype(np.float64)
        cube = self.orthogonalize(size ** 3, size)
        out["NonlinearSize"], means["NonlinearSize"] = self.standardize_one(
            cube, False, base)
        self.standardized = out
        self.ind_mean = np.stack([means[name] for name in STYLE], axis=2)

    def base_mask(self) -> np.ndarray:
        """各期市值与行业均有效的股票 mask，供各因子复用。"""
        base = np.zeros((len(self.panel.dates), len(self.panel.codes)), dtype=bool)
        for t in self.rows:
            base[t] = (np.isfinite(self.cap[t]) & (self.cap[t] > 0)
                       & (self.ind[t] >= 0))
        return base

    def standardize_one(self, raw: np.ndarray, demean_industry: bool,
                         base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """标准化单个因子，返回标准化暴露与行业内加权均值。"""
        out = np.full(raw.shape, np.nan, dtype=np.float64)
        ind_mean = np.full((raw.shape[0], len(self.industries)), np.nan,
                           dtype=np.float64)
        standardize_rows(raw, self.ind, self.cap, base & np.isfinite(raw),
                          np.asarray(self.rows), out, ind_mean,
                          len(self.industries), WINSOR, MIN_STOCKS,
                          demean_industry)
        return out, ind_mean

    def build(self) -> None:
        """构造原始暴露、标准化、横截面回归并预计算因子协方差路径。"""
        self.standardize(self.build_exposures())
        self.fit()
        self.build_factor_covariance_path()

    def fit(self) -> None:
        """逐日 WLS 回归，得到因子收益、残差平方与截面 R²。"""
        self.exposure = np.stack(
            [self.standardized[name] for name in STYLE], axis=2).astype(np.float64)
        k_all = 1 + len(STYLE) + self.n_industries
        k_dummy = 1 + len(STYLE) + max(self.n_industries - 1, 0)
        factor = np.full((len(self.panel.dates), k_all), np.nan)
        factor_dummy = np.full((len(self.panel.dates), k_dummy), np.nan)
        resid_var = np.full(self.exposure.shape[:2], np.nan, dtype=np.float64)
        self.residual = np.full(self.exposure.shape[:2], np.nan, dtype=np.float64)
        r2 = np.full(len(self.panel.dates), np.nan)
        for t in self.rows:
            coef, coef_est, squares, value = self.fit_one(t)
            if coef is None:
                continue
            factor[t] = coef
            factor_dummy[t] = coef_est
            resid_var[t] = squares
            r2[t] = value
        self.factor = factor
        self.factor_dummy = factor_dummy
        self.resid_var = resid_var
        self.r2 = r2
        # 回归样本覆盖：有前瞻收益、有效市值与行业即可；缺失风格由 design 填充
        coverage = ((np.isfinite(self.forward) & np.isfinite(self.cap)
                     & (self.cap > 0) & (self.ind >= 0)).sum(axis=1))
        self.coverage = coverage
        logger.info("回归样本覆盖 中位 %d 只/日，因子收益有效 %d/%d 日",
                    int(np.median(coverage[self.rows])),
                    int(np.isfinite(factor[self.rows]).all(axis=1).sum()), len(self.rows))

    def fit_one(self, t: int):
        y = self.forward[t]
        # 缺失风格用行业内加权均值填充（见 design），不再要求“全部暴露完整”
        ok = (np.isfinite(y) & np.isfinite(self.cap[t]) & (self.cap[t] > 0)
              & (self.ind[t] >= 0))
        idx = np.flatnonzero(ok)
        if idx.size < MIN_STOCKS:
            return None, None, None, None
        design_est = self.design_est(t, idx)
        k_est = design_est.shape[1]

        # Barra 标准 WLS：先按市值归一，再取平方根作为回归权重
        w = self.cap[t, idx]
        w = np.sqrt(w / w.sum())
        xt = design_est * w[:, None]
        gram = design_est.T @ xt
        gram += np.eye(k_est) * 1e-8 * max(np.trace(gram) / k_est, 1e-12)
        coef_est = np.linalg.solve(gram, xt.T @ y[idx])
        residual = y[idx] - design_est @ coef_est
        coef = self.constrain_coef(t, idx, coef_est)
        if coef is None:
            return None, None, None, None
        if self.residual is not None:
            self.residual[t, idx] = residual
        # 观测权重是 w²（cap 归一后），R² 也按同一权重计算
        wt = w ** 2
        mean = float(wt @ y[idx])
        sse = float(wt @ residual ** 2)
        sst = float(wt @ (y[idx] - mean) ** 2)
        r2 = 1.0 - sse / sst if sst > 0 else np.nan
        sq = residual ** 2
        med = np.median(sq)
        mad = np.median(np.abs(sq - med)) * 1.4826
        if mad > 1e-16:
            sq = np.minimum(sq, med + WINSOR * mad)
        squares = np.full(self.exposure.shape[1], np.nan, dtype=np.float64)
        squares[idx] = sq
        return coef, coef_est, squares, r2

    def build_factor_covariance_path(self) -> None:
        """按日期路径预计算因子协方差，避免组合层逐日重算。

        使用 ``factor_dummy``（省略基准行业）而非零和约束的 ``factor``，
        避免行业约束造成协方差奇异、被 Eigenfactor/VRA 放大虚风险。
        """
        k = self.factor_dummy.shape[1]
        path = np.full((len(self.panel.dates), k, k), np.nan, dtype=np.float64)
        for t in self.rows:
            cov = ewma_cov(self.factor_dummy, t, self.halflife)
            if not np.isfinite(cov).all():
                continue
            cov = psd_project(cov)
            cov = psd_project(eigen_adjust(cov))
            path[t] = volatility_adjust(cov, self.factor_dummy, t)
        self.factor_cov_path = path
        logger.info("因子协方差路径完成：%d 日 × %d 因子（dummy 表示）",
                    len(self.rows), k)

    def factor_covariance(self, end: int | None = None) -> np.ndarray:
        """因子协方差（满秩的 dummy 表示）：优先读日期路径，否则现算。"""
        t = self.last_row if end is None else end
        if (self.factor_cov_path is not None
                and 0 <= t < self.factor_cov_path.shape[0]
                and np.isfinite(self.factor_cov_path[t]).all()):
            return self.factor_cov_path[t]
        cov = ewma_cov(self.factor_dummy, t, self.halflife)
        if not np.isfinite(cov).all():
            return cov
        cov = psd_project(cov)
        cov = psd_project(eigen_adjust(cov))
        return volatility_adjust(cov, self.factor_dummy, t)

    def specific_variance(self, end: int | None = None,
                          raw: np.ndarray | None = None) -> np.ndarray:
        """特异方差：残差平方 EWMA，再向同市值分组的中位数收缩。"""
        t = self.last_row if end is None else end
        if raw is None:
            raw = ewma_var(self.resid_var, t, self.halflife // 2)
        prior = self.group_prior(raw, t)
        span = self.resid_var[max(0, t - TRADING_DAYS + 1): t + 1]
        n_obs = np.isfinite(span).sum(axis=0).astype(np.float64)
        weight = n_obs / (n_obs + SHRINK_K)
        value = np.where(np.isfinite(raw), raw, prior)
        out = weight * value + (1.0 - weight) * prior
        return np.where(np.isfinite(out), out, np.nanmedian(out))

    def specific_covariance(self, end: int, cols: np.ndarray | None = None,
                            delta: np.ndarray | None = None) -> np.ndarray:
        """特异协方差：对角 delta。

        行业已作为回归因子进入因子协方差，特异项不再加行业共同成分，
        避免行业风险被重复计入。``cols`` 只在 ``delta`` 未给出时用于取子集；
        调用方若传入 ``delta``，应已经按 ``cols`` 取好子集。
        """
        if delta is None:
            delta = self.specific_variance(end)
            if cols is not None:
                delta = np.asarray(delta, dtype=np.float64)[np.asarray(cols)]
        return np.diag(np.maximum(np.asarray(delta, dtype=np.float64), 1e-12))

    def group_prior(self, raw: np.ndarray, t: int) -> np.ndarray:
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

    def filled_exposure(self, t: int) -> np.ndarray:
        """t 日风格暴露；缺失值按行业内加权均值补齐。"""
        code = self.ind[t]
        exposure = self.exposure[t]
        missing = ~np.isfinite(exposure)
        if missing.any():
            prior = np.where((code >= 0)[:, None],
                             self.ind_mean[t][np.clip(code, 0, None)], 0.0)
            exposure = np.where(missing, np.where(np.isfinite(prior), prior, 0.0),
                                exposure)
        return exposure

    def design(self, t: int) -> np.ndarray:
        """t 日完整设计矩阵：[1 | 10 风格 | K 个行业哑变量]。

        全 K 个行业哑变量 + 截距是共线的；配合 ``constrain_coef`` 的
        “行业收益市值加权零和”因子向量，风险投影 ``B F B'`` 与估计结果一致。
        行业缺失（``ind < 0``）的股票所有行业哑变量为 0，调用方应先过滤。
        """
        n = len(self.panel.codes)
        k_style = len(STYLE)
        block = np.zeros((n, 1 + k_style + self.n_industries), dtype=np.float64)
        block[:, 0] = 1.0
        block[:, 1:1 + k_style] = self.filled_exposure(t)
        code = self.ind[t]
        valid = code >= 0
        block[np.arange(n)[valid], 1 + k_style + code[valid]] = 1.0
        return block

    def design_dummy(self, t: int) -> np.ndarray:
        """满秩设计：[1 | 10 风格 | 前 K-1 个行业哑变量]。

        省略最后一个行业作为基准。该表示与完整 [1|风格|K 行业] 设计拟合值
        相同，但因子协方差满秩，供风险投影使用；报告/归因再用
        ``constrain_coef`` 的零和行业因子表示。
        """
        n = len(self.panel.codes)
        k_style = len(STYLE)
        k_dummy = max(self.n_industries - 1, 0)
        block = np.zeros((n, 1 + k_style + k_dummy), dtype=np.float64)
        block[:, 0] = 1.0
        block[:, 1:1 + k_style] = self.filled_exposure(t)
        if k_dummy:
            code = self.ind[t]
            valid = (code >= 0) & (code < k_dummy)
            block[np.arange(n)[valid], 1 + k_style + code[valid]] = 1.0
        return block

    def design_est(self, t: int, idx: np.ndarray) -> np.ndarray:
        """WLS 估计用满秩设计（见 ``design_dummy``）。"""
        return self.design_dummy(t)[idx]

    def constrain_coef(self, t: int, idx: np.ndarray,
                        coef_est: np.ndarray) -> np.ndarray | None:
        """把省略基准行业的估计系数转成 CNE5 零和行业因子。

        ``effect_k = a_0 + a_k``（基准行业 ``a_K = 0``），市场因子取
        ``f_c = Σ_k w_k effect_k``，行业因子 ``f_k = effect_k - f_c``，因此
        ``Σ_k w_k f_k = 0``。
        """
        k_style = len(STYLE)
        k = self.n_industries
        a = np.zeros(k, dtype=np.float64)
        if k > 1:
            a[:k - 1] = coef_est[1 + k_style:]
        effect = coef_est[0] + a
        codes = self.ind[t, idx]
        weights = np.bincount(codes, weights=self.cap[t, idx], minlength=k)
        if weights.sum() <= 0:
            return None
        weights = weights / weights.sum()
        market = float(weights @ effect)
        industry = effect - market
        return np.concatenate(([market], coef_est[1:1 + k_style], industry))

    def weight_grid(self, weights) -> np.ndarray:
        """把 (N,) / (T, N) 数组或权重长表对齐到 panel 网格。"""
        if self.exposure is None:
            raise ValueError("请先调用 build() 构造暴露")
        if hasattr(weights, "columns") and not isinstance(weights, np.ndarray):
            return self.long_weight_grid(weights)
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

    def long_weight_grid(self, frame) -> np.ndarray:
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
        ri = np.fromiter((date_map.get(to_date(d), -1) for d in dates),
                         dtype=np.int64, count=len(dates))
        ci = np.fromiter((code_map.get(c, -1) for c in codes),
                         dtype=np.int64, count=len(codes))
        ok = (ri >= 0) & (ci >= 0) & np.isfinite(values)
        grid = np.zeros(self.exposure.shape[:2])
        np.add.at(grid, (ri[ok], ci[ok]), values[ok])
        return grid

    def portfolio_exposure(self, weights) -> pl.DataFrame:
        """把组合权重投影到市场风险模型，返回逐日风格暴露长表。"""
        grid = self.weight_grid(weights)
        rows = []
        for t in self.rows:
            w = grid[t]
            held = (w > 0) & (self.ind[t] >= 0)
            if not held.any():
                continue
            date = self.panel.dates[t]
            # 与组合层一致：缺失风格使用行业内加权均值
            block = self.design(t)
            for j, name in enumerate(STYLE):
                value = block[:, 1 + j]
                rows.append((date, name,
                             float(np.average(value[held], weights=w[held]))))
        return pl.DataFrame(rows, schema=["trade_date", "style", "exposure"],
                            orient="row")

    def portfolio_attribution(self, weights, *, normalize: bool = False,
                              fill_missing: bool = True) -> pl.DataFrame:
        """把组合权重投影到市场风险模型，按日分解市场/风格/行业/特异收益。

        weights 为 (N,) 时作用于最后一个交易日，为 (T, N) 时逐日计算。
        贡献以组合权重为单位；normalize=True 时除以当日有效权重和。
        fill_missing=True 时用行业内加权均值补齐缺失的风格暴露。
        """
        grid = self.weight_grid(weights)
        k_style = len(STYLE)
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
            ee = exp[ok]
            design = self.design(t)[ok]
            market = float(factor[0] * ww.sum())
            style = float((ww @ ee) @ factor[1:1 + k_style])
            industry = float(ww @ factor[1 + k_style:][ind[ok]])
            specific = float(ww @ (fwd[ok] - design @ factor))
            total = market + style + industry + specific
            scale = invested if normalize else 1.0
            rows.append((self.panel.dates[t], market / scale, style / scale,
                         industry / scale, specific / scale, total / scale,
                         invested))
        return pl.DataFrame(
            rows, schema=["trade_date", "market", "style", "industry",
                          "specific", "total", "invested"], orient="row")

    def bias_test(self, step: int = 21, horizon: int = 21, n_port: int = 200,
                  size: int = 50, seed: int = 42) -> dict:
        """随机等权组合的实现方差与预测方差之比，统计量接近 1 表示无偏。"""
        rng = np.random.default_rng(seed)
        ratios, years = [], []
        samples = [t for t in self.rows[::step]
                   if t + horizon < self.forward.shape[0]]
        if not samples:
            return {}
        raw_all = ewma_var_at(self.resid_var, samples, self.halflife // 2)
        for i, t in enumerate(samples):
            ok = (np.isfinite(self.cap[t]) & (self.cap[t] > 0)
                  & (self.ind[t] >= 0))
            idx = np.flatnonzero(ok)
            if idx.size < MIN_STOCKS:
                continue
            cov_f = self.factor_covariance(t)
            if not np.isfinite(cov_f).all():
                continue
            delta = self.specific_variance(t, raw=raw_all[i])[idx]

            design = self.design_dummy(t)[idx]
            specific = self.specific_covariance(t, idx, delta)
            blocks = self.forward[t: t + horizon][:, idx]
            blocks = np.where(np.isfinite(blocks), blocks, 0.0)

            for _ in range(n_port):
                pick = rng.choice(idx.size, size=size, replace=False)
                weight = np.zeros(idx.size)
                weight[pick] = 1.0 / size
                projected = design.T @ weight
                predicted = float(projected @ cov_f @ projected
                                  + weight @ specific @ weight)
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
        """因子年化收益、波动、IR、普通 t 值、NW t 值与胜率。"""
        scale = np.sqrt(TRADING_DAYS)
        out = []
        for j, name in enumerate(self.names):
            series = self.factor[self.rows, j]
            series = series[np.isfinite(series)]
            if series.size < 20:
                out.append({"factor": name, "ann_return": float("nan"),
                            "ann_vol": float("nan"), "ir": float("nan"),
                            "t_stat": float("nan"), "t_stat_nw": float("nan"),
                            "win_rate": float("nan")})
                continue
            mean = series.mean() * TRADING_DAYS
            std = float(series.std(ddof=1))
            vol = std * scale
            out.append({
                "factor": name,
                "ann_return": float(mean),
                "ann_vol": float(vol),
                "ir": float(mean / vol) if vol > 0 else float("nan"),
                "t_stat": (float(series.mean() / (std / np.sqrt(series.size)))
                           if std > 1e-12 else float("nan")),
                "t_stat_nw": newey_west_t(series, lag=2),
                "win_rate": float((series > 0).mean()),
            })
        return out

    def summary(self) -> dict:
        """汇总因子统计、截面解释度、特异波动与偏差检验。"""
        report = self.factor_report()
        delta = self.specific_variance()
        if self.bias_cache is None:
            self.bias_cache = self.bias_test()
        ev_latest = self.ebit_ev(self.last_row)
        ev_latest = ev_latest if ev_latest is not None else np.array([])
        ic = self.interest_coverage()
        ic_latest = ic[self.last_row] if ic is not None else np.array([])
        return {
            "start": str(self.panel.dates[self.rows[0]]),
            "end": str(self.panel.dates[self.rows[-1]]),
            "dates": len(self.rows),
            "stocks": len(self.panel.codes),
            "factors": self.names,
            "market": report[0],
            "style": report[1:1 + len(STYLE)],
            "industry": report[1 + len(STYLE):],
            "coverage_median": (int(np.median(self.coverage[self.rows]))
                                if self.coverage is not None else None),
            "r2_mean": float(np.nanmean(self.r2[self.rows])),
            "specific_vol_median": float(np.sqrt(np.nanmedian(delta) * TRADING_DAYS)),
            "ebit_ev_median": (float(np.nanmedian(ev_latest))
                               if np.isfinite(ev_latest).any() else None),
            "interest_coverage_median": (float(np.nanmedian(ic_latest))
                                         if np.isfinite(ic_latest).any() else None),
            "bias": self.bias_cache,
            "optimizer": self.optimizer,
        }

    def optimize(self, top: int = 500, max_weight: float = 0.05) -> dict:
        """用 cvxpy 在最新截面求最小方差组合。"""
        import cvxpy as cp
        block = self.design_dummy(self.last_row)
        cap = self.cap[self.last_row]
        delta = self.specific_variance()
        ok = ((self.ind[self.last_row] >= 0) & np.isfinite(cap) & (cap > 0))
        idx = np.flatnonzero(ok)
        idx = idx[np.argsort(-cap[idx])[:top]]
        sub = block[idx]
        cov = (sub @ self.factor_covariance() @ sub.T
               + self.specific_covariance(self.last_row, idx, delta[idx]))

        weight = cp.Variable(idx.size, nonneg=True)
        problem = cp.Problem(cp.Minimize(cp.quad_form(weight, cp.psd_wrap(cov))),
                             [cp.sum(weight) == 1, weight <= max_weight])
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
        """写出因子收益、协方差、特异风险与汇总。

        ``factor_returns.parquet`` / ``summary`` 使用零和约束的 ``names``；
        ``model.npz`` 的 ``cov_f`` 使用 ``names_cov``（省略基准行业的满秩
        表示），两者对任意组合的风险投影一致。
        """
        path.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({
            "trade_date": [self.panel.dates[t] for t in self.rows for _ in self.names],
            "factor": self.names * len(self.rows),
            "return": self.factor[self.rows].reshape(-1),
        }).write_parquet(path / "factor_returns.parquet")
        ev = self.ebit_ev(self.last_row)
        ic = self.interest_coverage()
        np.savez_compressed(path / "model.npz",
                            dates=np.array([str(d) for d in self.panel.dates]),
                            codes=np.array(self.panel.codes),
                            names=np.array(self.names),
                            names_cov=np.array(self.names_dummy),
                            cov_f=self.factor_covariance(),
                            delta=self.specific_variance(),
                            exposure=self.exposure[self.last_row],
                            industry=self.ind[self.last_row],
                            ebit_ev_latest=(ev if ev is not None
                                            else np.array([])),
                            interest_coverage_latest=(ic[self.last_row]
                                                      if ic is not None
                                                      else np.array([])))
        (path / "summary.json").write_text(
            json.dumps(self.summary(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8")
