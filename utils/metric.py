"""
回测与训练指标的纯计算部分，供 ``utils.plots`` 取数。

不含任何绘图依赖，所有函数返回 pandas 对象：

* ``backtest_curves``      回测日收益 → 净值曲线
* ``industry_weights``     逐日持仓 → 分周期行业权重
* ``industry_table``       行业权重 → 宽表（尾部行业并入「其他」）
* ``load_industry_names``  tdx 行业代码 → 中文名
* ``ic_series``            日 IC → 分周期均值
* ``ic_rolling``           日 IC → 滚动均值与滚动 ICIR
* ``rolling_ir``           日主动收益 → 滚动信息比率
* ``daily_rank_ic``        预测值 → 日 Rank IC
* ``ic_decay_ci``          各前瞻期 IC 的均值与标准误
* ``prediction_decile_returns`` / ``score_autocorr``  非重叠区间预测分位收益与自相关
* ``market_regime`` / ``ic_by_regime``      日 IC 按市场状态切片
* ``portfolio_exposure`` / ``factor_attribution``  Barra 暴露与收益归因
* ``rolling_performance`` / ``monthly_returns``     滚动夏普与月度收益
* ``turnover_cost`` / ``cost_sensitivity``           换手成本与时序敏感性
* ``liquidity_percentile``  持仓成交额分位
* ``period_ic`` / ``gain_level``  训练期 IC 与特征 gain 总量
* ``load_factor_importance`` / ``factor_ranks``  模型特征重要性 → 每期排名
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

def to_frame(frame) -> pd.DataFrame:
    """pandas / polars / 可转换对象统一转成 pandas DataFrame。"""
    if isinstance(frame, pd.DataFrame):
        return frame
    if hasattr(frame, "to_pandas"):
        return frame.to_pandas()
    return pd.DataFrame(frame)


# ---------------------------------------------------------------------------
# 回测
# ---------------------------------------------------------------------------

def backtest_curves(frame, benchmark: bool = True) -> pd.DataFrame:
    """把 ``Backtester.run()`` 的日简单收益转成净值曲线。

    Args:
        frame: 含 ``trade_date`` / ``gross`` / ``net`` / ``net_excess`` 的日收益表；
            含 ``benchmark`` 列时优先使用该列（满仓等权市场），否则由
            ``net - net_excess`` 还原同仓位市场基准
        benchmark: 是否绘制等权市场基准

    Returns:
        含 ``trade_date`` 与各序列净值的表；``benchmark`` 列仅在可还原时出现
    """
    df = to_frame(frame).sort_values("trade_date").reset_index(drop=True)
    out = pd.DataFrame({"trade_date": df["trade_date"]})
    for col in ("gross", "net"):
        if col in df.columns:
            out[col] = (1.0 + df[col].fillna(0.0)).cumprod().to_numpy()
    if benchmark:
        if "benchmark" in df.columns:
            out["benchmark"] = ((1.0 + df["benchmark"].fillna(0.0))
                                .cumprod().to_numpy())
        elif {"net", "net_excess"} <= set(df.columns):
            benchmark_ret = (df["net"] - df["net_excess"]).fillna(0.0)
            out["benchmark"] = (1.0 + benchmark_ret).cumprod().to_numpy()
    return out


# ---------------------------------------------------------------------------
# 行业构成
# ---------------------------------------------------------------------------


def industry_weights(holdings, *, freq: str = "Q", weight_col: str | None = None,
                     date_col: str = "trade_date", industry_col: str = "industry"):
    """把逐日持仓汇总为分周期的行业权重。

    Args:
        holdings: 每行一只持仓股，至少含日期与行业两列
        freq: ``Q`` 按季度、``M`` 按月、``Y`` 按年
        weight_col: 持仓权重列；为空表示等权，按同一周期计数归一
        date_col / industry_col: 列名

    Returns:
        含 ``label`` / ``industry`` / ``weight`` 的长表，每个 label 权重和为 1
    """
    src = to_frame(holdings)
    df = src[[date_col, industry_col]].copy()
    df["label"] = pd.to_datetime(df[date_col]).dt.to_period(freq).astype(str)
    df["w"] = src[weight_col].to_numpy() if weight_col else 1.0
    df = df[df[industry_col].notna()]
    out = df.groupby(["label", industry_col], as_index=False)["w"].sum()
    out["weight"] = out["w"] / out.groupby("label")["w"].transform("sum")
    return out[["label", industry_col, "weight"]].rename(
        columns={industry_col: "industry"}).reset_index(drop=True)


def industry_table(weights, max_nodes: int = 10,
                   others: bool = True) -> pd.DataFrame:
    """行业权重转宽表，按平均权重排序保留前 ``max_nodes`` 个行业。

    Args:
        weights: ``industry_weights`` 的输出
        max_nodes: 保留的行业数
        others: 是否把其余行业汇总为「其他」一列；``False`` 时直接丢弃

    Returns:
        index 为周期标签、columns 为行业的权重宽表
    """
    df = weights.copy()
    keep = (df.groupby("industry")["weight"].mean()
              .sort_values(ascending=False).head(max_nodes).index)
    if not others:
        return df[df["industry"].isin(keep)].pivot_table(
            index="label", columns="industry", values="weight",
            aggfunc="sum").fillna(0.0)[keep]
    df["industry"] = np.where(df["industry"].isin(keep), df["industry"], "其他")
    table = df.pivot_table(index="label", columns="industry", values="weight",
                           aggfunc="sum").fillna(0.0)
    return table[table.mean().sort_values(ascending=False).index]


def load_industry_names(path: str | Path | None = None) -> dict[str, str]:
    """读取 tdx 行业映射表，返回 ``{lvl2 代码: 中文名}``。

    Args:
        path: 映射表路径，默认 ``data/tdx_industry_map.parquet``
    """
    import polars as pl

    if path is None:
        path = Path(__file__).resolve().parent.parent / "data" / "tdx_industry_map.parquet"
    df = pl.read_parquet(path).select(["lvl2", "lvl2_name"]).unique()
    return dict(zip(df["lvl2"].to_list(), df["lvl2_name"].to_list()))


# ---------------------------------------------------------------------------
# IC / ICIR / IR
# ---------------------------------------------------------------------------


def ic_frame(ic) -> pd.DataFrame:
    """日 IC 序列统一成含 ``trade_date`` / ``ic`` 的表。"""
    if isinstance(ic, pd.Series):
        idx = ic.index if not isinstance(ic.index, pd.RangeIndex) else np.arange(len(ic))
        df = pd.DataFrame({"trade_date": pd.to_datetime(idx), "ic": ic.to_numpy()})
    else:
        df = to_frame(ic).copy()
        if "ic" not in df.columns:
            df.columns = ["trade_date", "ic"]
        df = df[["trade_date", "ic"]]
        df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df.sort_values("trade_date").reset_index(drop=True)


def ic_series(ic, period: str = "D") -> pd.DataFrame:
    """按周期聚合日 IC。

    Args:
        ic: 日 IC 序列；以日期为索引的 Series，或含 ``trade_date`` / ``ic`` 两列的表
        period: ``D`` / ``W`` / ``M`` / ``Q`` / ``Y``

    Returns:
        含 ``label``（周期末交易日）/ ``ic``（周期内均值）/ ``n`` 的表
    """
    period = period.upper()
    df = ic_frame(ic)
    if period == "D":
        return pd.DataFrame({"label": df["trade_date"], "ic": df["ic"], "n": 1})
    bucket = df["trade_date"].dt.to_period(period)
    out = df.groupby(bucket).agg(label=("trade_date", "max"), ic=("ic", "mean"),
                                 n=("ic", "size"))
    return out.reset_index(drop=True).sort_values("label").reset_index(drop=True)


def ic_rolling(ic, window: int = 20) -> pd.DataFrame:
    """由日 IC 序列计算滚动均值与滚动 ICIR。

    Args:
        ic: 日 IC 序列
        window: 滚动窗口（交易日）

    Returns:
        含 ``trade_date`` / ``ic`` / ``mean`` / ``icir`` 的表
    """
    df = ic_frame(ic)
    roll = df["ic"].rolling(window, min_periods=max(5, window // 2))
    df["mean"] = roll.mean()
    df["icir"] = roll.mean() / roll.std(ddof=1)
    return df


def rolling_ir(excess, window: int = 20, periods_per_year: int = 252) -> pd.Series:
    """滚动信息比率：年化主动收益 / 年化跟踪误差。

    Args:
        excess: 日主动收益序列
        window: 滚动窗口（交易日）
        periods_per_year: 年化系数

    Returns:
        与输入同索引的滚动 IR
    """
    if isinstance(excess, pd.Series):
        s = excess.astype(float)
    else:
        s = pd.Series(np.asarray(to_frame(excess).iloc[:, -1], dtype=float))
    roll = s.rolling(window, min_periods=max(5, window // 2))
    return roll.mean() / roll.std(ddof=1) * np.sqrt(periods_per_year)


def align_series(values, index) -> pd.Series:
    """把日期序列或等长数组对齐到给定的交易日期。

    Args:
        values: 以日期为索引的 Series，或与 index 等长的数组
        index: 目标交易日期（``DatetimeIndex`` 或可转换序列）

    Returns:
        以 index 为索引的 Series；日期缺失处为 NaN

    Raises:
        ValueError: 传入数组长度与 index 不一致
    """
    index = pd.DatetimeIndex(index)
    if isinstance(values, pd.Series):
        if not isinstance(values.index, pd.DatetimeIndex):
            values = pd.Series(values.to_numpy(), index=index)
        return values.astype(float).reindex(index)
    arr = np.asarray(values, dtype=float)
    if len(arr) != len(index):
        raise ValueError(f"数组长度 {len(arr)} 与交易日数 {len(index)} 不一致，"
                         "请改传以交易日期为索引的 Series")
    return pd.Series(arr, index=index)


def daily_rank_ic(frame: pd.DataFrame, *, date_col: str = "trade_date",
                  score_col: str = "score", target_col: str = "target") -> pd.Series:
    """按日计算 Spearman 秩相关（在秩上做 Pearson，无需逐日回调）。"""
    g = frame.groupby(date_col)
    a = g[score_col].rank()
    b = g[target_col].rank()
    da = a - a.groupby(frame[date_col]).transform("mean")
    db = b - b.groupby(frame[date_col]).transform("mean")
    tmp = pd.DataFrame({date_col: frame[date_col],
                        "num": da * db, "va": da ** 2, "vb": db ** 2})
    agg = tmp.groupby(date_col)[["num", "va", "vb"]].sum()
    ic = agg["num"] / np.sqrt(agg["va"] * agg["vb"])
    ic.index = pd.to_datetime(ic.index)
    return ic.replace([np.inf, -np.inf], np.nan).dropna()


def ic_decay_ci(predictions, targets, horizons, *, score_col: str = "score",
                date_col: str = "trade_date", code_col: str = "stock_code",
                target_fmt: str = "ret_{}"):
    """计算不同前瞻期下日 IC 的均值与标准误。

    Args:
        predictions: 含日期、代码、预测值的表
        targets: 含日期、代码及各前瞻期收益列的表
        horizons: 前瞻期（交易日）列表
        score_col / date_col / code_col: 键与预测列名
        target_fmt: 收益列名模板，``ret_5`` 写作 ``ret_{}``

    Returns:
        含 ``horizon`` / ``ic`` / ``se`` / ``n`` 的表
    """
    pred = to_frame(predictions)[[date_col, code_col, score_col]]
    tgt = to_frame(targets)
    cols = [target_fmt.format(h) for h in horizons if target_fmt.format(h) in tgt.columns]
    merged = pred.merge(tgt[[date_col, code_col] + cols], on=[date_col, code_col],
                        how="inner")
    rows = []
    for h in horizons:
        col = target_fmt.format(h)
        if col not in merged.columns:
            continue
        sub = merged[[date_col, score_col, col]].dropna()
        ic = daily_rank_ic(sub, date_col=date_col, score_col=score_col, target_col=col)
        rows.append({"horizon": h, "ic": float(ic.mean()),
                     "se": float(ic.std(ddof=1) / np.sqrt(max(len(ic), 1))),
                     "n": int(len(ic))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 因子重要性
# ---------------------------------------------------------------------------


def load_factor_importance(models_dir, *, pattern: str = "*.pt") -> pd.DataFrame:
    """汇总滚动训练保存的各期模型的特征重要性（gain）。

    周期名取自文件名下划线前的部分，如 ``2019Q1_seed42.pt`` → ``2019Q1``。

    Args:
        models_dir: 模型目录，通常是 ``runs/<run>/models``
        pattern: 模型文件匹配模式

    Returns:
        含 ``period`` / ``feature`` / ``gain`` 的长表
    """
    import lightgbm as lgb

    recs = []
    for path in sorted(Path(models_dir).glob(pattern)):
        booster = lgb.Booster(model_file=str(path))
        gains = booster.feature_importance(importance_type="gain")
        for name, gain in zip(booster.feature_name(), gains):
            recs.append((path.stem.split("_")[0], str(name), float(gain)))
    return pd.DataFrame(recs, columns=["period", "feature", "gain"])


def factor_ranks(importance, *, top: int = 20, period_col: str = "period",
                 feature_col: str = "feature", gain_col: str = "gain") -> pd.DataFrame:
    """按周期对因子重要性排名，只保留每期前 ``top`` 名。

    Args:
        importance: 含周期、因子、重要性三列的长表
        top: 每期保留的名次上限
        period_col / feature_col / gain_col: 列名

    Returns:
        含 ``period`` / ``feature`` / ``rank`` 的长表
    """
    df = to_frame(importance)[[period_col, feature_col, gain_col]].dropna()
    df = df.assign(rank=df.groupby(period_col)[gain_col].rank(
        ascending=False, method="first"))
    df = df[df["rank"] <= top].rename(
        columns={period_col: "period", feature_col: "feature"})
    return df[["period", "feature", "rank"]]


# ---------------------------------------------------------------------------
# 选股质量
# ---------------------------------------------------------------------------


def decile_stats(deciles, *, n: int = 10):
    """分组收益的截面均值与每日多空收益（最高组 − 最低组）。"""
    df = to_frame(deciles)
    bar = df.groupby("decile")["ret"].mean()
    pivot = df.pivot(index="trade_date", columns="decile", values="ret")
    spread = (pivot[n] - pivot[1]).dropna()
    return bar, spread


def prediction_decile_returns(predictions, target, *, n: int = 10,
                              days: int = 10, score_col: str = "score",
                              target_col: str = "ret_10",
                              date_col: str = "trade_date",
                              code_col: str = "stock_code") -> pd.DataFrame:
    """按非重叠的 D 日区间统计 score 分位对应的目标收益均值。

    直接使用模型预测值与标签面板，不经过回测行情或持仓策略。每个采样日
    按当日 score 截面 rank 分组，取 ``target_col`` 的组内均值；相邻采样日
    间隔 ``days`` 个交易日，避免 D 日收益重叠。

    Args:
        predictions: 含日期、代码与 score 的预测表
        target: 含日期、代码与目标收益列的标签表
        n: 分位组数
        days: 标签持有期（交易日）
        score_col / target_col / date_col / code_col: 列名

    Returns:
        含 ``trade_date`` / ``decile`` / ``ret`` / ``n`` 的长表，
        ``decile`` 从 1 到 n
    """
    pred = to_frame(predictions)[[date_col, code_col, score_col]]
    tgt = to_frame(target)[[date_col, code_col, target_col]]
    df = pred.merge(tgt, on=[date_col, code_col], how="inner")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=[score_col, target_col])
    dates = sorted(df[date_col].unique())
    step = max(int(days), 1)
    rows = []
    for day in dates[::step]:
        cross = df[df[date_col] == day]
        if len(cross) < n:
            continue
        rank = cross[score_col].rank(pct=True, method="average")
        group = np.minimum((rank.to_numpy() * n).astype(int), n - 1) + 1
        agg = (cross.assign(decile=group)
                    .groupby("decile")[target_col]
                    .agg(["mean", "size"]))
        for decile, row in agg.iterrows():
            rows.append((day, int(decile), float(row["mean"]), int(row["size"])))
    return pd.DataFrame(rows, columns=["trade_date", "decile", "ret", "n"])


def score_autocorr(predictions, *, lags=(1, 5, 10, 20), min_stocks: int = 100,
                   score_col: str = "score", date_col: str = "trade_date",
                   code_col: str = "stock_code") -> pd.DataFrame:
    """逐日截面 rank 的自相关，按滞后交易日取均值。

    Returns:
        含 ``lag`` / ``corr`` / ``n`` 的表
    """
    wide = (to_frame(predictions)[[date_col, code_col, score_col]]
            .pivot(index=date_col, columns=code_col, values=score_col)
            .sort_index())
    arr = wide.rank(axis=1).to_numpy(dtype=float)
    rows = []
    for lag in lags:
        a, b = arr[lag:], arr[:-lag]
        ok = np.isfinite(a) & np.isfinite(b)
        n = ok.sum(axis=1)
        av, bv = np.where(ok, a, 0.0), np.where(ok, b, 0.0)
        sa, sb = av.sum(axis=1), bv.sum(axis=1)
        va = (av * av).sum(axis=1) - sa * sa / np.maximum(n, 1)
        vb = (bv * bv).sum(axis=1) - sb * sb / np.maximum(n, 1)
        cov = (av * bv).sum(axis=1) - sa * sb / np.maximum(n, 1)
        corr = np.where((va > 0) & (vb > 0) & (n >= min_stocks),
                        cov / np.sqrt(va * vb), np.nan)
        rows.append({"lag": lag, "corr": float(np.nanmean(corr)),
                     "n": int(np.isfinite(corr).sum())})
    return pd.DataFrame(rows)


def market_regime(frame, *, window: int = 20, up: float = 0.02,
                  down: float = -0.02) -> pd.DataFrame:
    """由满仓等权市场日收益的滚动累计值划分上涨/下跌/震荡。

    ``frame`` 含 ``benchmark`` 列时直接使用；否则退回
    ``net - net_excess``（同仓位市场，会受策略仓位影响）。
    """
    df = to_frame(frame).sort_values("trade_date").reset_index(drop=True)
    bench = (df["benchmark"] if "benchmark" in df.columns
             else df["net"] - df["net_excess"])
    cum = ((1.0 + bench).rolling(window, min_periods=window)
           .apply(np.prod, raw=True) - 1.0)
    state = pd.Series(np.where(cum >= up, "上涨",
                               np.where(cum <= down, "下跌", "震荡")),
                      index=df.index)
    state[cum.isna()] = np.nan
    return (pd.DataFrame({"trade_date": df["trade_date"], "state": state})
            .dropna().reset_index(drop=True))


def ic_by_regime(ic, regime) -> pd.DataFrame:
    """按市场状态汇总日 IC 的均值、胜率与样本数。"""
    df = ic_frame(ic)
    reg = to_frame(regime)[["trade_date", "state"]].copy()
    reg["trade_date"] = pd.to_datetime(reg["trade_date"])
    df = df.merge(reg, on="trade_date", how="inner").dropna()
    return (df.groupby("state")["ic"]
              .agg(ic="mean", win_rate=lambda s: float((s > 0).mean()), n="size")
              .reset_index())


# ---------------------------------------------------------------------------
# 风险与归因
# ---------------------------------------------------------------------------


def portfolio_exposure(model, holdings) -> pd.DataFrame:
    """按持仓权重汇总 Barra 风格暴露，返回逐日长表。"""
    date_map = {d: i for i, d in enumerate(model.panel.dates)}
    code_map = {c: j for j, c in enumerate(model.panel.codes)}
    styles = model.names[len(model.industries):]
    df = to_frame(holdings)
    rows = []
    for date, sub in df.groupby("trade_date"):
        t = date_map.get(pd.Timestamp(date).date())
        if t is None:
            continue
        cols = np.array([code_map.get(c, -1) for c in sub["stock_code"]])
        w = (sub["weight"].to_numpy(float) if "weight" in sub.columns
             else np.ones(len(sub)))
        ok = cols >= 0
        if not ok.any():
            continue
        cols, w = cols[ok], w[ok]
        w = w / w.sum()
        exp = model.exposure[t, cols]
        for k, name in enumerate(styles):
            e = exp[:, k]
            good = np.isfinite(e)
            value = (float(np.average(e[good], weights=w[good]))
                     if good.any() else np.nan)
            rows.append((pd.Timestamp(date), name, value))
    return pd.DataFrame(rows, columns=["trade_date", "style", "exposure"])


def factor_attribution(model, holdings) -> pd.DataFrame:
    """按 Barra 行业、风格与特异三项拆解组合的前瞻收益。"""
    date_map = {d: i for i, d in enumerate(model.panel.dates)}
    code_map = {c: j for j, c in enumerate(model.panel.codes)}
    n_ind = len(model.industries)
    k_all = len(model.names)
    df = to_frame(holdings)
    rows = []
    for date, sub in df.groupby("trade_date"):
        t = date_map.get(pd.Timestamp(date).date())
        if t is None or not np.isfinite(model.factor[t]).all():
            continue
        cols = np.array([code_map.get(c, -1) for c in sub["stock_code"]])
        w = (sub["weight"].to_numpy(float) if "weight" in sub.columns
             else np.ones(len(sub)))
        ok = cols >= 0
        if not ok.any():
            continue
        cols, w = cols[ok], w[ok]
        ind = model.ind[t, cols]
        exp = model.exposure[t, cols]
        fwd = model.forward[t, cols]
        sel = (ind >= 0) & np.isfinite(fwd) & np.isfinite(exp).all(axis=1)
        if not sel.any():
            continue
        ind, exp, fwd, w = ind[sel], exp[sel], fwd[sel], w[sel]
        w = w / w.sum()
        factor = model.factor[t]
        industry = float(np.bincount(ind, weights=w, minlength=n_ind)
                         @ factor[:n_ind])
        style = float((w @ exp) @ factor[n_ind:])
        design = np.zeros((int(sel.sum()), k_all))
        design[np.arange(int(sel.sum())), ind] = 1.0
        design[:, n_ind:] = exp
        specific = float(w @ (fwd - design @ factor))
        rows.append((pd.Timestamp(date), industry, style, specific,
                     industry + style + specific))
    return pd.DataFrame(rows, columns=["trade_date", "industry", "style",
                                       "specific", "total"])


def rolling_performance(frame, *, window: int = 60) -> pd.DataFrame:
    """日主动收益的累计净值与滚动夏普。"""
    df = to_frame(frame).sort_values("trade_date").reset_index(drop=True)
    excess = df["net_excess"].astype(float).fillna(0.0)
    nav = (1.0 + excess).cumprod() - 1.0
    roll = excess.rolling(window, min_periods=max(10, window // 2))
    sharpe = roll.mean() / roll.std(ddof=1) * np.sqrt(252.0)
    return pd.DataFrame({"trade_date": df["trade_date"], "excess_nav": nav,
                         "sharpe": sharpe})


def monthly_returns(frame) -> pd.DataFrame:
    """日净收益按年月复利，返回 year × month 的收益宽表。"""
    df = to_frame(frame)[["trade_date", "net"]].copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date")
    df["growth"] = 1.0 + df["net"].astype(float)
    grouped = df.groupby([df["trade_date"].dt.year,
                          df["trade_date"].dt.month])["growth"].prod() - 1.0
    table = grouped.unstack().reindex(columns=range(1, 13))
    table.index.name = "year"
    table.columns.name = "month"
    annual = df.groupby(df["trade_date"].dt.year)["growth"].prod() - 1.0
    table["全年"] = annual
    return table


# ---------------------------------------------------------------------------
# 交易与成本
# ---------------------------------------------------------------------------


def turnover_cost(frame) -> pd.DataFrame:
    """逐日换手率与累计成本。"""
    df = to_frame(frame).sort_values("trade_date").reset_index(drop=True)
    return pd.DataFrame({"trade_date": df["trade_date"],
                         "turnover": df["turnover"],
                         "cost": df["cost"].cumsum()})


def cost_sensitivity(frame, fees=(0.0, 0.0005, 0.001, 0.0015, 0.002,
                                  0.0025, 0.003)) -> pd.DataFrame:
    """扫描单边费率，计算对应的净年化收益。"""
    df = to_frame(frame).sort_values("trade_date")
    gross = df["gross"].to_numpy(float)
    turnover = df["turnover"].to_numpy(float)
    n = max(len(df), 1)
    rows = []
    for fee in fees:
        net = gross - turnover * fee * 2.0
        rows.append({"fee_bp": float(fee) * 1e4,
                     "net_ann": float(np.prod(1.0 + net) ** (252.0 / n) - 1.0)})
    return pd.DataFrame(rows)


def liquidity_percentile(holdings, amount) -> pd.DataFrame:
    """持仓成交额在全市场横截面中的分位。"""
    hold = to_frame(holdings).copy()
    amt = to_frame(amount)[["trade_date", "stock_code", "amount"]].dropna()
    hold["trade_date"] = pd.to_datetime(hold["trade_date"])
    amt["trade_date"] = pd.to_datetime(amt["trade_date"])
    amt["pct"] = amt.groupby("trade_date")["amount"].rank(pct=True)
    merged = hold.merge(amt[["trade_date", "stock_code", "pct"]],
                        on=["trade_date", "stock_code"], how="left")
    merged["w"] = (merged["weight"].to_numpy(float)
                   if "weight" in merged.columns else 1.0)
    merged["wp"] = merged["pct"] * merged["w"]
    grouped = merged.dropna(subset=["pct"]).groupby("trade_date")
    mean = grouped["wp"].sum() / grouped["w"].sum()
    quant = grouped["pct"].quantile([0.1, 0.9]).unstack()
    out = pd.DataFrame({"mean": mean, "p10": quant[0.1], "p90": quant[0.9]})
    return (out.reset_index().sort_values("trade_date")
            .reset_index(drop=True))


# ---------------------------------------------------------------------------
# 训练健康度
# ---------------------------------------------------------------------------


def period_ic(path) -> pd.DataFrame:
    """读取 results.json 的各期样本外 IC 与 ICIR。"""
    import json

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = [{"period": r.get("label"), "ic": r.get("IC mean"),
             "icir": r.get("ICIR"), "days": r.get("days")}
            for r in data.get("by_period", [])]
    return pd.DataFrame(rows)


def gain_level(importance) -> pd.DataFrame:
    """每期特征 gain 的总量。"""
    df = to_frame(importance)
    return (df.groupby("period", as_index=False)["gain"].sum()
              .sort_values("period").reset_index(drop=True))
