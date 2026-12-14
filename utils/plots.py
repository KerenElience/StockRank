"""
绘制滚动训练指标以及回测结果

1. 绘制回测持仓收益（毛收益、净收益）日曲线（同时需要绘制基线--等权市场收益均值）
2. 绘制回测持仓行业构成条形比例图（按季度统计）
3. 绘制模型IC, IR, ICIR曲线，按年份添加轮换色块
4. 绘制模型因子top20漂移图，按季度添加轮换色块
5. 绘制决策半仓和全仓曲线图，同画板绘制20日市场累计收益值
6. 绘制IC衰减曲线

计算全部在 ``utils.metric``，配色与样式在 ``utils.theme``，本模块只负责画：

    1  plot_returns        ← metric.backtest_curves
    2  plot_industry_bars  ← metric.industry_weights / industry_table / load_industry_names
    3  plot_ic             ← metric.ic_series / ic_rolling / rolling_ir
    4  plot_factor_drift   ← metric.load_factor_importance / factor_ranks
    5  plot_position
    6  plot_ic_decay       ← metric.ic_decay_ci
    7  plot_period_returns ← 分周期收益与累计复利收益
    8  plot_decile_returns ← metric.prediction_decile_returns
    9  plot_decile_heatmap
    10 plot_decile_spread ← metric.decile_stats
    11 plot_ic_regime       ← metric.market_regime / ic_by_regime
    12 plot_score_autocorr  ← metric.score_autocorr
    13 plot_style_exposure  ← metric.portfolio_exposure
    14 plot_attribution     ← metric.factor_attribution
    15 plot_rolling         ← metric.rolling_performance
    16 plot_monthly_heatmap ← metric.monthly_returns
    17 plot_turnover_cost   ← metric.turnover_cost
    18 plot_cost_sensitivity ← metric.cost_sensitivity
    19 plot_liquidity       ← metric.liquidity_percentile
    20 plot_period_ic       ← metric.period_ic
    21 plot_gain_level      ← metric.gain_level

``plot_ic`` / ``plot_ic_decay`` 接受 ``ax`` 便于拼版；其余函数各自建画布。
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from utils import metric
from utils.theme import DEFAULT, Theme

THEME: Theme = DEFAULT

BAR_WIDTH = {"D": 1.2, "W": 5.0, "M": 20.0, "Q": 60.0, "Y": 240.0}

def use_theme(theme: Theme | None = None) -> Theme:
    """切换 plots 使用的主题并立即写入 rcParams。

    Args:
        theme: 主题实例；为空表示恢复默认主题

    Returns:
        生效的主题
    """
    global THEME
    THEME = theme or DEFAULT
    return THEME.apply()


def _ready() -> Theme:
    if not THEME.applied:
        THEME.apply()
    return THEME


def _clean(ax, theme: Theme) -> None:
    """隐藏上/右框线，只保留水平网格。"""
    sns.despine(ax=ax, top=True, right=True, left=False, bottom=False)
    ax.spines["left"].set_color(theme.axis)
    ax.spines["bottom"].set_color(theme.axis)
    ax.grid(axis="y", color=theme.grid, linewidth=theme.grid_width)
    ax.tick_params(length=0)


def _stack(nrows: int, figsize, right: float = 0.9):
    fig, axes = plt.subplots(nrows, 1, sharex=True, figsize=figsize)
    fig.subplots_adjust(right=right)
    return fig, np.atleast_1d(axes)


def _label_end(ax, x, y, text, color):
    """在曲线末端直接标注序列名。"""
    ax.annotate(text, xy=(x, y), xytext=(6, 0), textcoords="offset points",
                va="center", ha="left", fontsize=9, color=color)


def _date_bands(ax, dates, theme: Theme, period: str = "year") -> None:
    """按年/季度给时间轴铺交替浅色底纹。dates 为有序日期序列。"""
    dates = list(dates)
    if len(dates) < 2:
        return
    if period == "year":
        key = lambda d: d.year  # noqa: E731
    else:
        key = lambda d: (d.year, (d.month - 1) // 3)  # noqa: E731
    edges, prev = [dates[0]], key(dates[0])
    for d in dates[1:]:
        if key(d) != prev:
            edges.append(d)
            prev = key(d)
    edges.append(dates[-1])
    for i in range(len(edges) - 1):
        if i % 2 == 0:
            ax.axvspan(edges[i], edges[i + 1], color=theme.band, linewidth=0,
                       zorder=0)


def _index_bands(ax, labels, theme: Theme, period: int = 1) -> None:
    """按索引给分类轴铺交替浅色底纹，每 period 个标签一组。"""
    for i in range(0, len(labels), period * 2):
        ax.axvspan(i - 0.5, min(i + period - 0.5, len(labels) - 0.5),
                   color=theme.index_band, linewidth=0, zorder=0)


# ---------------------------------------------------------------------------
# 1. 回测收益曲线
# ---------------------------------------------------------------------------


def _attach_return_axis(ax, theme: Theme) -> None:
    """在净值主轴右侧挂一条与左轴严格对齐的累计复利收益刻度。"""
    right = ax.twinx()
    lo, hi = ax.get_ylim()
    right.set_ylim(lo, hi)
    ticks = [v for v in ax.get_yticks() if lo <= v <= hi]
    right.set_yticks(ticks)
    right.set_yticklabels([f"{(v - 1) * 100:.0f}%" for v in ticks])
    right.set_ylabel("累计复利收益")
    for side in ("top", "right"):
        right.spines[side].set_visible(False)
    right.grid(False)
    right.tick_params(length=0, colors=theme.muted)
    right.yaxis.label.set_color(theme.ink_2)


def plot_returns(frame, *, benchmark: bool = True, with_drawdown: bool = True,
                 bars: str | None = "net", title: str = "回测净值",
                 figsize=None, dd_ymax: float = 3.0):
    """绘制净值曲线、日收益柱与回撤三个面板，共用一条居中的日期轴。

    自上而下：净值（左轴净值 + 右轴累计复利收益）、日收益柱（正负分色）、
    回撤（负值）。日期刻度留在第一栏底部作为分割线，其余各栏不重复标注。

    Args:
        frame: ``Backtester.run()`` 的输出
        benchmark: 是否绘制等权市场基准
        with_drawdown: 是否加回撤面板
        bars: 日收益柱使用的列；``None`` 表示不画该栏
        title: 图标题
        figsize: 画布尺寸，默认按面板数推算
        dd_ymax: 回撤面板纵轴上限
    """
    t = _ready()
    data = metric.to_frame(frame)
    nav = metric.backtest_curves(data, benchmark)
    x = nav["trade_date"]

    show_bars = bool(bars) and bars in data.columns
    ratios = [1.0] + ([0.7] if show_bars else []) + ([0.8] if with_drawdown else [])
    slots = len(ratios)
    figsize = figsize or (12, 2.2 + 1.8 * slots)

    fig, axes = plt.subplots(slots, 1, figsize=figsize, sharex=True, sharey=False,
                             gridspec_kw={"height_ratios": ratios, "hspace": 0.0})
    fig.subplots_adjust(right=0.88)
    axes = np.atleast_1d(axes)
    ax_up = axes[0]
    idx = 1
    ax_bar = axes[idx] if show_bars else None
    if show_bars:
        idx += 1
    ax_dn = axes[idx] if with_drawdown else None

    # ---------- 第一栏：净值 / 累计复利收益 ----------
    ax_up.set_facecolor("none")
    ax_up.plot(x, nav["gross"], color=t.color(0), label="毛收益", zorder=3)
    ax_up.plot(x, nav["net"], color=t.color(1), label="净收益", zorder=3)
    if "benchmark" in nav:
        ax_up.plot(x, nav["benchmark"], color=t.muted, linewidth=1.6,
                   linestyle=(0, (5, 3)), label="等权市场（满仓）", zorder=2)
    ax_up.set_ylabel("净值")
    ax_up.set_title(title, loc="left", pad=12)
    ax_up.legend(loc="upper left", ncol=3)
    _clean(ax_up, t)
    _attach_return_axis(ax_up, t)
    for col, color, name in (("gross", t.color(0), "毛收益"),
                             ("net", t.color(1), "净收益")):
        if col in nav:
            _label_end(ax_up, x.iloc[-1], nav[col].iloc[-1], name, color)

    # ---------- 第二栏：日收
    # 益柱 ----------
    if ax_bar is not None:
        r = data[bars].fillna(0.0).to_numpy() * 100
        ax_bar.set_facecolor("none")
        ax_bar.bar(x, r, width=1.0, linewidth=0,
                   color=np.where(r >= 0, t.positive, t.negative), zorder=2)
        ax_bar.axhline(0, color=t.axis, linewidth=1.0, zorder=3)
        edge = max(float(np.percentile(np.abs(r), 99.5)), 1.5) * 1.35
        ax_bar.set_ylim(-edge, edge)
        ax_bar.set_ylabel("日收益（%）")
        ax_bar.text(0.01, 0.05,
                    f"均值 {r.mean():.3f}%   波动 {r.std(ddof=1):.2f}%   "
                    f"极值 {r.min():.1f}% / {r.max():.1f}%",
                    transform=ax_bar.transAxes, ha="left", va="bottom",
                    fontsize=8.5, color=t.ink_2)
        _clean(ax_bar, t)

    # ---------- 第三栏：回撤 ----------
    if ax_dn is not None:
        floor = 0.0
        for col, color, name, width in (("net", t.color(1), "净收益", 1.3),
                                        ("benchmark", t.muted, "等权市场（满仓）", 1.0)):
            if col not in nav:
                continue
            curve = nav[col]
            dd = (curve / curve.cummax() - 1.0) * 100
            floor = min(floor, float(np.nanmin(dd)))
            ax_dn.plot(x, dd, color=color, linewidth=width,
                       label=f"{name}回撤", zorder=3)
            ax_dn.fill_between(x, dd, 0, color=color, alpha=0.10, zorder=1)
        ax_dn.set_ylim(floor * 1.12, dd_ymax)
        ax_dn.set_ylabel("回撤（%）")
        _clean(ax_dn, t)
        ax_dn.legend(loc="lower left", ncol=2)

    # ---------- 日期刻度居中：只保留第一栏底部的 x 轴 ----------
    below = [a for a in (ax_bar, ax_dn) if a is not None]
    for a in below:
        a.set_facecolor("none")
        a.patch.set_alpha(0.0)
        a.spines["top"].set_visible(False)
        a.spines["bottom"].set_visible(False)
        a.tick_params(axis="x", which="both", labelbottom=False, bottom=False,
                      top=False)
        sns.despine(ax=a, top=True, right=True, bottom=True, left=False)

    ax_up.spines["bottom"].set_linewidth(1.2)
    sns.despine(ax=ax_up, top=True, right=True, bottom=False, left=False)
    ax_up.tick_params(axis="x", which="both", labelbottom=True, bottom=True,
                      top=False)
    if len(ax_up.get_xticks()) == 0:
        n = len(x)
        marks = list(range(0, n, max(1, n // 6)))
        if marks[-1] != n - 1:
            marks.append(n - 1)
        ax_up.set_xticks([x.iloc[i] for i in marks])
    return fig


# ---------------------------------------------------------------------------
# 2. 行业构成条形比例图
# ---------------------------------------------------------------------------


def plot_industry_bars(weights, *, max_nodes: int | None = None,
                       names: dict | None = None, min_label: float = 0.08,
                       title: str = "行业配置构成（按季度）",
                       figsize=(13, 6.0)):
    """绘制分周期行业占比的堆叠条形图，只保留持仓权重最高的前若干个行业。

    不设「其他」段，因此柱子未铺满 100%，留白即前 N 大行业之外的权重。
    每个行业固定一种分类色，行业数超过主题配色数量时直接报错，不做回绕。

    Args:
        weights: ``metric.industry_weights`` 的输出
        max_nodes: 保留的行业数，默认取主题分类色数量（10）
        names: ``{行业代码: 中文名}``，通常由 ``metric.load_industry_names`` 提供
        min_label: 低于该占比的段不标注数字
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    max_nodes = max_nodes or len(t.series)
    if max_nodes > len(t.series):
        raise ValueError(f"最多支持 {len(t.series)} 个行业，当前请求 {max_nodes}；"
                         "需要更多请扩充主题的分类色")
    table = metric.industry_table(weights, max_nodes, others=False)
    order = list(table.columns)[::-1]
    names = names or {}
    palette = {ind: t.series[i] for i, ind in enumerate(table.columns)}
    label_of = {ind: (f"{ind} {names[ind]}" if ind in names else ind) for ind in order}

    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.3)

    bottom = np.zeros(len(table))
    for ind in order:
        w = table[ind].to_numpy()
        ax.bar(x, w, bottom=bottom, width=0.72, color=palette[ind],
               edgecolor=t.surface, linewidth=1.4, label=label_of[ind], zorder=3)
        for xi, wi, bi in zip(x, w, bottom):
            if wi >= min_label:
                ax.text(xi, bi + wi / 2, f"{wi * 100:.0f}%", ha="center",
                        va="center", fontsize=7.5, color="#ffffff", zorder=4)
        bottom += w

    ax.set_xlim(-0.6, len(table) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(table.index, rotation=45, ha="right")
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("权重")
    ax.set_title(title, loc="left", pad=12)
    _clean(ax, t)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=palette[i]) for i in order]
    ax.legend(handles, [label_of[i] for i in order], loc="upper left",
              bbox_to_anchor=(0.0, -0.16), ncol=len(order), frameon=False,
              fontsize=8, handlelength=1.3, columnspacing=1.0)
    return fig


# ---------------------------------------------------------------------------
# 3. IC / ICIR / IR
# ---------------------------------------------------------------------------


def plot_ic(ic, excess=None, *, period: str = "D", window: int = 20,
            ir_window: int = 250, year_bands: bool = True,
            title: str = "IC / ICIR / IR", figsize=None):
    """绘制分周期 IC、滚动 ICIR；给出主动收益时追加滚动 IR 面板。

    ICIR 与 IR 都是二阶量，滚动估计的噪声很大：理论标准误分别为 ``1/√window``
    与 ``√(252/ir_window)``，每栏用浅色带画出该噪声区间，落带内的读数与 0 无差别。
    IR 的窗口默认取一年，不宜与 IC 的短窗口共用。

    Args:
        ic: 日 IC 序列
        excess: 日主动收益（如 ``Backtester.run()`` 的 ``net_excess``）；为空时只画两栏
        period: IC 的聚合周期 ``D`` / ``W`` / ``M`` / ``Q`` / ``Y``，对应日周月季年
        window: IC 滚动均值与滚动 ICIR 的窗口（交易日）
        ir_window: 滚动 IR 的窗口（交易日），默认 250
        year_bands: 是否按年份铺交替底纹
        title: 图标题
        figsize: 画布尺寸，默认按面板数推算
    """
    t = _ready()
    period = period.upper()
    bars = metric.ic_series(ic, period)
    daily = metric.ic_rolling(ic, window)

    series = [("icir", "滚动 ICIR", window, 1.0 / np.sqrt(window))]
    if excess is not None:
        aligned = metric.align_series(excess, daily["trade_date"])
        daily["ir"] = metric.rolling_ir(aligned, ir_window).to_numpy()
        series.append(("ir", "滚动 IR", ir_window,
                       float(np.sqrt(252.0 / ir_window))))

    panels = 1 + len(series)
    fig, axes = _stack(panels, figsize or (12, 3.1 * panels + 1.0))
    fig.subplots_adjust(hspace=0.16)
    axes[0].set_title(title, loc="left", pad=12)

    ax = axes[0]
    if year_bands:
        _date_bands(ax, pd.to_datetime(bars["label"]).dt.date, t)
    ax.bar(bars["label"], bars["ic"], color=np.where(bars["ic"] >= 0, t.positive,
                                                     t.negative),
           width=BAR_WIDTH[period], alpha=0.4, linewidth=0, zorder=2)
    if period == "D":
        ax.plot(daily["trade_date"], daily["mean"], color=t.ink, linewidth=1.8,
                label=f"{window} 日滚动均值", zorder=3)
        ax.legend(loc="upper left")
    ax.axhline(0, color=t.axis, linewidth=1.0)
    ax.set_ylabel("IC")
    _clean(ax, t)

    for ax, (col, ylabel, span, se) in zip(axes[1:], series):
        if year_bands:
            _date_bands(ax, daily["trade_date"].dt.date, t)
        ax.axhspan(-se, se, color=t.neutral, alpha=0.18, linewidth=0, zorder=1)
        ax.plot(daily["trade_date"], daily[col], color=t.color(0), linewidth=1.8,
                zorder=3)
        ax.axhline(0, color=t.axis, linewidth=1.0)
        ax.set_ylabel(ylabel)
        ax.text(0.01, 0.95, f"{span} 日窗口 · 标准误 ≈ {se:.2f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
                color=t.ink_2)
        _clean(ax, t)
        last = daily[col].iloc[-1]
        if np.isfinite(last):
            _label_end(ax, daily["trade_date"].iloc[-1], last, f"{last:.2f}",
                       t.color(0))
    return fig


# ---------------------------------------------------------------------------
# 4. 因子 top-N 漂移
# ---------------------------------------------------------------------------


def plot_factor_drift(ranks, *, top: int = 20, highlight: int = 5,
                      title: str = "因子重要性前 20 名漂移", figsize=(13, 6.8)):
    """绘制因子排名漂移图：全部因子用灰色细线，出现最频繁的若干因子高亮。

    Args:
        ranks: ``metric.factor_ranks`` 的输出
        top: y 轴名次上限
        highlight: 用固定色高亮的因子数量
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    df = metric.to_frame(ranks).copy()
    periods = sorted(df["period"].unique())
    df["x"] = df["period"].map({p: i for i, p in enumerate(periods)})

    freq = (df.groupby("feature")
              .agg(n=("period", "nunique"), mean_rank=("rank", "mean"))
              .sort_values(["n", "mean_rank"], ascending=[False, True]))
    picked = freq.head(highlight).index.tolist()
    colors = {f: t.color(i) for i, f in enumerate(picked)}

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.07, right=0.82, top=0.9, bottom=0.16)
    _index_bands(ax, periods, t, period=1)

    for feature, sub in df.groupby("feature"):
        if feature in colors:
            continue
        sub = sub.sort_values("x")
        ax.plot(sub["x"], sub["rank"], color=t.neutral, linewidth=1.0,
                alpha=0.28, zorder=2)
    for feature in picked:
        sub = df[df["feature"] == feature].sort_values("x")
        ax.plot(sub["x"], sub["rank"], color=colors[feature], linewidth=2.0,
                marker="o", markersize=4.5, markeredgecolor=t.surface,
                markeredgewidth=1.5, label=feature, zorder=4)
        ax.annotate(feature, xy=(sub["x"].iloc[-1], sub["rank"].iloc[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9, color=colors[feature])

    ax.set_ylim(top + 0.6, 0.4)
    ax.set_yticks([1, 5, 10, 15, top])
    ax.set_ylabel("重要性名次")
    ax.set_xticks(range(len(periods)))
    ax.set_xticklabels(periods, rotation=45, ha="right")
    ax.set_title(title, loc="left", pad=34)
    _clean(ax, t)
    if picked:
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=len(picked),
                  handlelength=1.6, columnspacing=1.4, fontsize=8.5)
    return fig


# ---------------------------------------------------------------------------
# 5. 仓位与市场状态
# ---------------------------------------------------------------------------


def plot_position(frame, *, window: int = 20, trend_exit: float | None = -0.02,
                  title: str = "仓位决策与市场累计收益", figsize=(12, 6.2)):
    """上下面板绘制仓位曲线与同期市场累计收益，时间刻度置于两栏之间。

    Args:
        frame: ``Backtester.run()`` 的输出，需含 ``position``；优先使用
            ``benchmark`` 列（满仓等权市场），缺失时退回同仓位市场基准
        window: 市场累计收益的回看天数
        trend_exit: 趋势退出阈值，用于画参考线；``None`` 时不画
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    df = metric.to_frame(frame).sort_values("trade_date").reset_index(drop=True)
    bench = (df["benchmark"] if "benchmark" in df.columns
             else df["net"] - df["net_excess"])
    cum = ((1.0 + bench).rolling(window, min_periods=window)
           .apply(np.prod, raw=True) - 1.0) * 100

    fig, (ax, ax2) = _stack(2, figsize)
    fig.subplots_adjust(hspace=0.1)

    ax.step(df["trade_date"], df["position"], where="post", color=t.color(0),
            linewidth=1.8, zorder=3)
    ax.fill_between(df["trade_date"], 0, df["position"], step="post",
                    color=t.color(0), alpha=0.12, linewidth=0, zorder=2)
    ax.set_ylim(-0.04, 1.12)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_ylabel("仓位")
    ax.set_title(title, loc="left", pad=12)
    _clean(ax, t)
    ax.tick_params(labelbottom=True)

    ax2.plot(df["trade_date"], cum, color=t.ink, linewidth=1.6, zorder=3)
    ax2.axhline(0, color=t.axis, linewidth=1.0)
    if trend_exit is not None:
        ax2.axhline(trend_exit * 100, color=t.negative, linewidth=1.2,
                    linestyle=(0, (5, 3)), zorder=2)
        ax2.text(0.01, 0.95, f"虚线 = 退出阈值 {trend_exit * 100:.1f}%",
                 transform=ax2.transAxes, ha="left", va="top", fontsize=8.5,
                 color=t.negative)
    values = cum.to_numpy()
    ax2.fill_between(df["trade_date"], 0, values, where=values >= 0,
                     color=t.positive, alpha=0.10, linewidth=0)
    ax2.fill_between(df["trade_date"], 0, values, where=values < 0,
                     color=t.negative, alpha=0.10, linewidth=0)
    ax2.set_ylabel(f"{window} 日累计收益（%）")
    _clean(ax2, t)
    ax2.tick_params(labelbottom=False)
    return fig


# ---------------------------------------------------------------------------
# 6. 分周期收益与累计复利收益
# ---------------------------------------------------------------------------


def plot_period_returns(periods, *, bars: str = "gross", curves=("gross", "net"),
                        labels: dict | None = None, colors: dict | None = None,
                        title: str = "分周期收益与累计复利收益",
                        xlabel_fmt: str = "%Y-%m", figsize=(13, 7.0)):
    """上栏画每期收益柱、下栏画各列累计复利收益曲线。

    Args:
        periods: 含 ``date`` 与各收益列（对数收益）的表，每行一个周期
        bars: 上栏画柱的列名
        curves: 下栏画累计曲线的列名
        labels: ``{列名: 图例文字}``
        colors: ``{列名: 颜色}``，缺省按主题分类色顺序
        title: 图标题
        xlabel_fmt: 横轴日期格式
        figsize: 画布尺寸
    """
    t = _ready()
    df = metric.to_frame(periods).sort_values("date").reset_index(drop=True)
    labels, colors = labels or {}, colors or {}
    x = np.arange(len(df))

    fig, (ax, ax2) = _stack(2, figsize)
    fig.subplots_adjust(hspace=0.1)

    v = df[bars].to_numpy()
    ax.bar(x, v * 100, color=np.where(v >= 0, t.positive, t.negative),
           width=0.7, alpha=0.55, linewidth=0, zorder=2)
    ax.axhline(0, color=t.axis, linewidth=1.0)
    ax.set_ylabel("每期收益（%）")
    ax.set_title(title, loc="left", pad=12)
    _clean(ax, t)

    for i, col in enumerate(curves):
        if col not in df.columns:
            continue
        nav = ((1.0 + df[col].to_numpy()).cumprod() - 1.0) * 100
        color = colors.get(col, t.color(i))
        ax2.plot(x, nav, color=color, linewidth=1.9, label=labels.get(col, col),
                 zorder=3)
        _label_end(ax2, x[-1], nav[-1], f"{nav[-1]:.0f}%", color)
    ax2.axhline(0, color=t.axis, linewidth=1.0)
    ax2.set_ylabel("累计复利收益（%）")
    _clean(ax2, t)
    if curves:
        ax2.legend(loc="upper left", ncol=len(curves))

    step = max(1, len(x) // 20)
    ax2.set_xticks(x[::step])
    ax2.set_xticklabels([pd.Timestamp(d).strftime(xlabel_fmt)
                         for d in df["date"].iloc[::step]], rotation=45, ha="right")
    return fig


# ---------------------------------------------------------------------------
# 7. IC 衰减
# ---------------------------------------------------------------------------

def plot_ic_decay(decay, *, title: str = "IC 期限结构", figsize=(8.6, 4.8), ax=None):
    """绘制 IC 均值随前瞻期的变化曲线，带一倍标准误带。

    Args:
        decay: ``metric.ic_decay_ci`` 的输出
        title: 图标题
        figsize: 画布尺寸
        ax: 已有坐标轴，为空则新建画布
    """
    t = _ready()
    df = metric.to_frame(decay).sort_values("horizon")
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        fig.subplots_adjust(left=0.1, right=0.94, top=0.88, bottom=0.14)
    else:
        fig = ax.figure

    x, y = df["horizon"].to_numpy(), df["ic"].to_numpy()
    if "se" in df:
        se = df["se"].to_numpy()
        ax.fill_between(x, y - se, y + se, color=t.color(0), alpha=0.15, linewidth=0)
    ax.plot(x, y, color=t.color(0), marker="o", markersize=6,
            markeredgecolor=t.surface, markeredgewidth=1.5, zorder=3)
    ax.axhline(0, color=t.axis, linewidth=1.0)
    ax.set_xlabel("前瞻期（交易日）")
    ax.set_ylabel("IC 均值")
    ax.set_title(title, loc="left", pad=12)
    ax.set_xticks(x)
    _clean(ax, t)
    peak = df.loc[df["ic"].idxmax()]
    ax.annotate(f"峰值 {peak['ic']:.3f} @ {int(peak['horizon'])} 日",
                xy=(peak["horizon"], peak["ic"]), xytext=(8, 6),
                textcoords="offset points", fontsize=9, color=t.ink_2)
    return fig


# ---------------------------------------------------------------------------
# 8. 十分组收益
# ---------------------------------------------------------------------------


def plot_decile_returns(deciles, *, n: int = 10, target_label: str = "10 日",
                        window: int = 4, title: str | None = None,
                        figsize=(12, 7.2)):
    """上栏画各分位组平均收益，下栏画各分位组滚动平均收益漂移。

    Args:
        deciles: ``metric.prediction_decile_returns`` 的输出
        n: 分组数
        target_label: 标题中使用的收益期文字
        window: 漂移曲线的滚动期数
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    df = metric.to_frame(deciles)
    bar = (df.groupby("decile")["ret"].mean()
             .reindex(range(1, n + 1)))
    pivot = (df.pivot(index="trade_date", columns="decile", values="ret")
               .sort_index().reindex(columns=range(1, n + 1)))
    x = np.arange(1, n + 1)

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=figsize,
                                  gridspec_kw={"height_ratios": [1.0, 1.35]})
    fig.subplots_adjust(left=0.08, right=0.93, top=0.9, bottom=0.09, hspace=0.30)

    values = bar.to_numpy(float) * 100
    ax.bar(x, values, width=0.62, linewidth=0,
           color=np.where(values >= 0, t.positive, t.negative), zorder=2)
    ax.axhline(0, color=t.axis, linewidth=1.0)
    for xi, yi in zip(x, values):
        if np.isfinite(yi):
            ax.text(xi, yi, f"{yi:.1f}", ha="center", fontsize=8,
                    va="bottom" if yi >= 0 else "top", color=t.ink_2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in x])
    ax.set_xlabel("分位组（1 最低，10 最高）")
    ax.set_ylabel(f"{target_label}平均收益（%）")
    ax.set_title(title or f"模型预测十分组收益与漂移（{target_label}）",
                 loc="left", pad=12)
    _clean(ax, t)

    drift = pivot.rolling(window, min_periods=1).mean() * 100
    dates = pd.to_datetime(drift.index)
    base = plt.cm.Blues(np.linspace(0.3, 0.9, n))
    cmap = LinearSegmentedColormap.from_list("decile_drift", list(base))
    for j, decile in enumerate(range(1, n + 1)):
        ax2.plot(dates, drift[decile].to_numpy(float), color=base[j],
                 linewidth=1.35, zorder=3)
    ax2.axhline(0, color=t.axis, linewidth=1.0)
    ax2.set_ylabel(f"{window} 期滚动平均收益（%）")
    ax2.text(0.01, 0.95, f"n={len(pivot)} 期（非重叠）· 颜色浅→深为 1→{n} 分位",
             transform=ax2.transAxes, ha="left", va="top", fontsize=8.5,
             color=t.ink_2)
    _clean(ax2, t)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(1, n))
    cb = fig.colorbar(sm, ax=ax2, pad=0.012, fraction=0.025)
    cb.set_label("分位组")
    cb.set_ticks(sorted({1, (n + 1) // 2, n}))
    return fig


# ---------------------------------------------------------------------------
# 9. 分组收益时序热力图
# ---------------------------------------------------------------------------


def plot_decile_heatmap(deciles, *, n: int = 10, freq: str = "Q",
                        title: str = "分组收益时序", figsize=(13, 5.2)):
    """按分位组与周期画平均收益热力图，红负蓝正。

    Args:
        deciles: ``metric.prediction_decile_returns`` 的输出
        n: 分组数
        freq: 聚合周期，``M`` / ``Q`` / ``Y``
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    df = metric.to_frame(deciles).copy()
    df["label"] = (pd.to_datetime(df["trade_date"]).dt.to_period(freq)
                   .astype(str))
    table = (df.groupby(["label", "decile"])["ret"].mean()
               .unstack("decile").sort_index().reindex(columns=range(1, n + 1)))
    values = table.to_numpy(float).T * 100
    limit = np.nanpercentile(np.abs(values), 98) if np.isfinite(values).any() else 1.0
    limit = max(float(limit), 1e-6)
    cmap = LinearSegmentedColormap.from_list(
        "pnl", [t.negative, t.surface, t.positive])
    cmap.set_bad(t.surface)

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.06, right=0.93, top=0.88, bottom=0.24)
    image = ax.imshow(values, aspect="auto", interpolation="nearest", cmap=cmap,
                      vmin=-limit, vmax=limit)
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels([str(i) for i in range(1, n + 1)])
    ax.set_ylabel("分位组")
    step = max(1, len(table.index) // 16)
    ticks = np.arange(0, len(table.index), step)
    ax.set_xticks(ticks)
    ax.set_xticklabels([table.index[i] for i in ticks], rotation=45, ha="right")
    ax.grid(False)
    ax.set_title(title, loc="left", pad=12)
    _clean(ax, t)
    ax.grid(False)
    bar = fig.colorbar(image, ax=ax, pad=0.01, fraction=0.025)
    bar.set_label("平均收益（%）")
    return fig


# ---------------------------------------------------------------------------
# 10. Score 分布漂移
# ---------------------------------------------------------------------------


def plot_decile_spread(deciles, *, n: int = 10, window: int = 4,
                       target_label: str = "10 日",
                       title: str | None = None, figsize=(12, 4.6)):
    """按非重叠持有期画十分位多空价差及其滚动均值。

    Args:
        deciles: ``metric.prediction_decile_returns`` 的输出
        n: 分位组数
        window: 滚动均值窗口（期数）
        target_label: 持有期文字
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    _, spread = metric.decile_stats(deciles, n=n)
    x = pd.to_datetime(spread.index)
    values = spread.to_numpy(float) * 100

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.08, right=0.95, top=0.86, bottom=0.16)
    width = (x[1] - x[0]).days * 0.7 if len(x) > 1 else 3.0
    ax.bar(x, values, width=max(width, 1.0), linewidth=0,
           color=np.where(values >= 0, t.positive, t.negative), alpha=0.55,
           zorder=2)
    mean = spread.rolling(window, min_periods=1).mean() * 100
    ax.plot(x, mean, color=t.ink, linewidth=1.8, zorder=3)
    ax.axhline(0, color=t.axis, linewidth=1.0)
    ax.set_ylabel("多空收益（%）")
    ax.set_title(title or f"十分位多空价差（{target_label}，非重叠）",
                 loc="left", pad=12)
    ax.text(0.01, 0.95,
            f"均值 {spread.mean() * 100:.2f}%  "
            f"胜率 {(spread > 0).mean():.0%}  n={len(spread)}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
            color=t.ink_2)
    _clean(ax, t)
    return fig


# ---------------------------------------------------------------------------
# 11. IC × 市场状态
# ---------------------------------------------------------------------------


def plot_ic_regime(summary, *, title: str = "IC × 市场状态",
                   figsize=(8.4, 4.4)):
    """按上涨/震荡/下跌三档画平均 IC，并标注 IC 胜率。

    Args:
        summary: ``metric.ic_by_regime`` 的输出
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    order = ["上涨", "震荡", "下跌"]
    df = metric.to_frame(summary).set_index("state").reindex(order).dropna(
        how="all").reset_index()
    colors = {"上涨": t.positive, "震荡": t.muted, "下跌": t.negative}

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.86, bottom=0.14)
    x = np.arange(len(df))
    values = df["ic"].to_numpy(float)
    ax.bar(x, values, width=0.55, linewidth=0,
           color=[colors.get(s, t.muted) for s in df["state"]], zorder=2)
    ax.axhline(0, color=t.axis, linewidth=1.0)
    for xi, yi, row in zip(x, values, df.itertuples()):
        ax.text(xi, yi, f"IC {yi:.3f}\n胜率 {row.win_rate:.0%} (n={int(row.n)})",
                ha="center", va="bottom" if yi >= 0 else "top",
                fontsize=8.5, color=t.ink_2)
    ax.set_xticks(x)
    ax.set_xticklabels(df["state"])
    ax.set_ylabel("平均 IC")
    ax.set_title(title, loc="left", pad=12)
    _clean(ax, t)
    return fig


# ---------------------------------------------------------------------------
# 12. Score 自相关衰减
# ---------------------------------------------------------------------------


def plot_score_autocorr(autocorr, *, title: str = "Score 自相关衰减",
                        figsize=(7.6, 4.2)):
    """画 score 截面 rank 相关随滞后交易日的变化。

    Args:
        autocorr: ``metric.score_autocorr`` 的输出
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    df = metric.to_frame(autocorr).sort_values("lag")
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.11, right=0.95, top=0.86, bottom=0.16)
    ax.plot(df["lag"], df["corr"], color=t.color(0), marker="o", markersize=6,
            markeredgecolor=t.surface, markeredgewidth=1.5, zorder=3)
    for lag, corr in zip(df["lag"], df["corr"]):
        if np.isfinite(corr):
            ax.annotate(f"{corr:.2f}", xy=(lag, corr), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=8.5,
                        color=t.ink_2)
    ax.set_xticks(df["lag"])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("滞后（交易日）")
    ax.set_ylabel("截面 rank 相关")
    ax.set_title(title, loc="left", pad=12)
    _clean(ax, t)
    return fig


# ---------------------------------------------------------------------------
# 13. Barra 风格暴露
# ---------------------------------------------------------------------------


def plot_style_exposure(exposure, *, window: int = 60,
                        title: str = "Barra 风格暴露",
                        figsize=(13, 8.6)):
    """按风格分面画组合暴露，细线为日度、粗线为滚动均值、带为滚动标准差。

    Args:
        exposure: ``metric.portfolio_exposure`` 的输出
        window: 滚动窗口（交易日）
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    df = metric.to_frame(exposure).sort_values("trade_date")
    wide = df.pivot(index="trade_date", columns="style", values="exposure")
    styles = list(wide.columns)
    x = pd.to_datetime(wide.index)
    cols, rows = 3, int(np.ceil(len(styles) / 3))

    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharex=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.1,
                        hspace=0.42, wspace=0.18)
    axes = np.atleast_2d(axes)
    for i, name in enumerate(styles):
        r, c = divmod(i, cols)
        ax = axes[r, c]
        series = wide[name]
        mean = series.rolling(window, min_periods=window // 2).mean()
        std = series.rolling(window, min_periods=window // 2).std(ddof=1)
        ax.plot(x, series, color=t.neutral, linewidth=0.8, alpha=0.35, zorder=2)
        ax.fill_between(x, mean - std, mean + std, color=t.color(0), alpha=0.12,
                        linewidth=0, zorder=1)
        ax.plot(x, mean, color=t.color(0), linewidth=1.6, zorder=3)
        ax.axhline(0, color=t.axis, linewidth=1.0)
        ax.set_title(name, loc="left", fontsize=9, pad=3)
        _clean(ax, t)
        ax.tick_params(labelsize=8)
        if r < rows - 1:
            ax.tick_params(labelbottom=False)
    for j in range(len(styles), rows * cols):
        axes.flat[j].set_visible(False)

    last = [ax for ax in axes[-1] if ax.get_visible()]
    marks = np.linspace(0, len(x) - 1, 5).astype(int)
    for ax in last:
        ax.set_xticks([x[i] for i in marks])
        ax.set_xticklabels([pd.Timestamp(x[i]).strftime("%Y-%m") for i in marks],
                           rotation=45, ha="right", fontsize=7)
    fig.suptitle(title, x=0.01, ha="left", fontsize=t.title_size,
                 fontweight="semibold")
    return fig


# ---------------------------------------------------------------------------
# 14. 收益归因
# ---------------------------------------------------------------------------


def plot_attribution(attribution, *, title: str = "Barra 收益归因",
                     figsize=(12, 5.2)):
    """把市场、风格、行业、特异四项累计贡献画成堆叠面积。

    Args:
        attribution: ``metric.factor_attribution`` 的输出
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    df = metric.to_frame(attribution).sort_values("trade_date")
    x = pd.to_datetime(df["trade_date"])
    parts = df[["market", "style", "industry", "specific"]].cumsum() * 100
    total = parts.sum(axis=1)

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.08, right=0.93, top=0.88, bottom=0.14)
    ax.stackplot(x, parts["market"], parts["style"], parts["industry"],
                 parts["specific"],
                 colors=[t.color(0), t.color(1), t.color(2), t.color(3)],
                 alpha=0.75, labels=["市场", "风格", "行业", "特异"],
                 linewidth=0)
    ax.plot(x, total, color=t.ink, linewidth=1.4, label="合计", zorder=4)
    ax.axhline(0, color=t.axis, linewidth=1.0)
    ax.set_ylabel("累计贡献（%）")
    ax.set_title(title, loc="left", pad=12)
    ax.legend(loc="upper left", ncol=5)
    _clean(ax, t)
    _label_end(ax, x.iloc[-1], total.iloc[-1], f"{total.iloc[-1]:.0f}%", t.ink)
    return fig


# ---------------------------------------------------------------------------
# 15. 滚动夏普与超额净值
# ---------------------------------------------------------------------------


def plot_rolling(frame, *, window: int = 60,
                 title: str = "滚动夏普与超额净值", figsize=(12, 6.0)):
    """上栏累计超额净值，下栏滚动夏普。

    Args:
        frame: ``Backtester.run()`` 的输出
        window: 滚动夏普窗口（交易日）
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    data = metric.rolling_performance(frame, window=window)
    x = pd.to_datetime(data["trade_date"])

    fig, axes = _stack(2, figsize)
    fig.subplots_adjust(hspace=0.12)
    ax = axes[0]
    nav = data["excess_nav"].to_numpy() * 100
    ax.plot(x, nav, color=t.color(0), linewidth=1.8, zorder=3)
    ax.fill_between(x, 0, nav, where=nav >= 0, color=t.positive, alpha=0.10,
                    linewidth=0)
    ax.fill_between(x, 0, nav, where=nav < 0, color=t.negative, alpha=0.10,
                    linewidth=0)
    ax.axhline(0, color=t.axis, linewidth=1.0)
    ax.set_ylabel("累计超额（%）")
    ax.set_title(title, loc="left", pad=12)
    ax.tick_params(labelbottom=False)
    _clean(ax, t)

    ax2 = axes[1]
    ax2.plot(x, data["sharpe"], color=t.color(1), linewidth=1.8, zorder=3)
    ax2.axhline(0, color=t.axis, linewidth=1.0)
    ax2.set_ylabel(f"{window} 日滚动夏普")
    _clean(ax2, t)
    return fig


# ---------------------------------------------------------------------------
# 16. 月度收益热力图
# ---------------------------------------------------------------------------


def plot_monthly_heatmap(table, *, title: str = "月度收益热力图",
                         figsize=(11, 4.8)):
    """按年 × 月画净收益热力图，红负蓝正，末列为全年。

    Args:
        table: ``metric.monthly_returns`` 的输出
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    df = metric.to_frame(table)
    df = df.loc[sorted(df.index, reverse=True)]
    values = df.to_numpy(float) * 100
    limit = np.nanpercentile(np.abs(values), 95) if np.isfinite(values).any() else 1.0
    limit = max(float(limit), 1e-6)
    cmap = LinearSegmentedColormap.from_list(
        "pnl", [t.negative, t.surface, t.positive])
    cmap.set_bad(t.surface)

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.08, right=0.92, top=0.86, bottom=0.16)
    image = ax.imshow(values, aspect="auto", interpolation="nearest", cmap=cmap,
                      vmin=-limit, vmax=limit)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels([str(y) for y in df.index])
    ax.set_xticks(np.arange(df.shape[1]))
    labels = [f"{m}月" for m in range(1, 13)] + ["全年"]
    ax.set_xticklabels(labels[:df.shape[1]])
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            value = values[i, j]
            if not np.isfinite(value):
                continue
            color = "#ffffff" if abs(value) > limit * 0.6 else t.ink
            ax.text(j, i, f"{value:.1f}", ha="center", va="center",
                    fontsize=7.5, color=color)
    ax.axvline(11.5, color=t.surface, linewidth=2.0)
    ax.grid(False)
    ax.set_title(title, loc="left", pad=12)
    _clean(ax, t)
    ax.grid(False)
    bar = fig.colorbar(image, ax=ax, pad=0.01, fraction=0.025)
    bar.set_label("月收益（%）")
    return fig


# ---------------------------------------------------------------------------
# 17. 换手与成本侵蚀
# ---------------------------------------------------------------------------


def plot_turnover_cost(frame, *, title: str = "换手与成本侵蚀",
                       figsize=(12, 5.8)):
    """上栏逐日换手率，下栏累计交易成本。

    Args:
        frame: ``Backtester.run()`` 的输出
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    data = metric.turnover_cost(frame)
    x = pd.to_datetime(data["trade_date"])

    fig, axes = _stack(2, figsize)
    fig.subplots_adjust(hspace=0.12)
    ax = axes[0]
    ax.bar(x, data["turnover"].to_numpy() * 100, width=1.0, linewidth=0,
           color=t.color(0), alpha=0.55, zorder=2)
    ax.set_ylabel("日换手（%）")
    ax.set_title(title, loc="left", pad=12)
    ax.text(0.01, 0.95, f"日均 {data['turnover'].mean() * 100:.2f}%",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
            color=t.ink_2)
    ax.tick_params(labelbottom=False)
    _clean(ax, t)

    ax2 = axes[1]
    cost = data["cost"].to_numpy() * 100
    ax2.plot(x, cost, color=t.color(1), linewidth=1.8, zorder=3)
    ax2.fill_between(x, 0, cost, color=t.color(1), alpha=0.12, linewidth=0)
    ax2.axhline(0, color=t.axis, linewidth=1.0)
    ax2.set_ylabel("累计成本（%）")
    _label_end(ax2, x.iloc[-1], cost[-1], f"{cost[-1]:.1f}%", t.color(1))
    _clean(ax2, t)
    return fig


# ---------------------------------------------------------------------------
# 18. 成本敏感度
# ---------------------------------------------------------------------------


def plot_cost_sensitivity(curve, *, current_bp: float = 15.0,
                          title: str = "成本敏感度", figsize=(8.6, 4.4)):
    """扫描单边费率对净年化收益的影响，标出当前费率。

    Args:
        curve: ``metric.cost_sensitivity`` 的输出
        current_bp: 当前单边费率（bp）
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    df = metric.to_frame(curve).sort_values("fee_bp")
    x = df["fee_bp"].to_numpy(float)
    y = df["net_ann"].to_numpy(float) * 100

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.1, right=0.95, top=0.86, bottom=0.16)
    ax.plot(x, y, color=t.color(0), marker="o", markersize=4.5,
            markeredgecolor=t.surface, markeredgewidth=1.2, zorder=3)
    ax.axvline(current_bp, color=t.muted, linewidth=1.2,
               linestyle=(0, (5, 3)), zorder=2)
    current = float(np.interp(current_bp, x, y))
    ax.scatter([current_bp], [current], color=t.color(1), s=45, zorder=4)
    ax.annotate(f"{current:.1f}% @ {current_bp:.0f}bp",
                xy=(current_bp, current), xytext=(8, -12),
                textcoords="offset points", fontsize=8.5, color=t.ink_2)
    ax.axhline(0, color=t.axis, linewidth=1.0)
    ax.set_xlabel("单边费率（bp）")
    ax.set_ylabel("净年化收益（%）")
    ax.set_title(title, loc="left", pad=12)
    _clean(ax, t)
    return fig


# ---------------------------------------------------------------------------
# 19. 持仓流动性分位
# ---------------------------------------------------------------------------


def plot_liquidity(data, *, title: str = "持仓流动性分位",
                   figsize=(12, 4.4)):
    """画持仓成交额的全市场分位均值与 p10–p90 带。

    Args:
        data: ``metric.liquidity_percentile`` 的输出
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    df = metric.to_frame(data).sort_values("trade_date")
    x = pd.to_datetime(df["trade_date"])

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.08, right=0.93, top=0.86, bottom=0.14)
    ax.fill_between(x, df["p10"], df["p90"], color=t.color(0), alpha=0.14,
                    linewidth=0, label="p10–p90")
    ax.plot(x, df["mean"], color=t.color(0), linewidth=1.8, label="均值", zorder=3)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("成交额分位")
    ax.set_title(title, loc="left", pad=12)
    ax.legend(loc="upper left", ncol=2)
    _clean(ax, t)
    _label_end(ax, x.iloc[-1], df["mean"].iloc[-1],
               f"{df['mean'].iloc[-1]:.0%}", t.color(0))
    return fig


# ---------------------------------------------------------------------------
# 20. 各期样本外 IC
# ---------------------------------------------------------------------------


def plot_period_ic(data, *, title: str = "各期样本外 IC",
                   figsize=(12, 5.6)):
    """上栏各期 IC 均值，下栏 ICIR。

    Args:
        data: ``metric.period_ic`` 的输出
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    df = metric.to_frame(data).sort_values("period")
    x = np.arange(len(df))

    fig, axes = _stack(2, figsize)
    fig.subplots_adjust(hspace=0.16)
    ax = axes[0]
    _index_bands(ax, df["period"].tolist(), t, period=4)
    ax.plot(x, df["ic"], color=t.color(0), marker="o", markersize=4,
            markeredgecolor=t.surface, markeredgewidth=1.2, zorder=3)
    ax.axhline(0, color=t.axis, linewidth=1.0)
    ax.set_ylabel("IC 均值")
    ax.set_title(title, loc="left", pad=12)
    ax.tick_params(labelbottom=False)
    _clean(ax, t)

    ax2 = axes[1]
    _index_bands(ax2, df["period"].tolist(), t, period=4)
    ax2.plot(x, df["icir"], color=t.color(1), marker="o", markersize=4,
             markeredgecolor=t.surface, markeredgewidth=1.2, zorder=3)
    ax2.axhline(0, color=t.axis, linewidth=1.0)
    ax2.set_ylabel("ICIR")
    ax2.set_xticks(x)
    ax2.set_xticklabels(df["period"], rotation=45, ha="right")
    _clean(ax2, t)
    return fig


# ---------------------------------------------------------------------------
# 21. 特征 gain 总量
# ---------------------------------------------------------------------------


def plot_gain_level(data, *, title: str = "特征 gain 总量",
                    figsize=(12, 4.6)):
    """按训练期画特征 gain 总和。

    Args:
        data: ``metric.gain_level`` 的输出
        title: 图标题
        figsize: 画布尺寸
    """
    t = _ready()
    df = metric.to_frame(data).sort_values("period")
    x = np.arange(len(df))
    values = df["gain"].to_numpy(float) / 1e8

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.2)
    _index_bands(ax, df["period"].tolist(), t, period=4)
    ax.bar(x, values, width=0.7, linewidth=0, color=t.color(0), alpha=0.75,
           zorder=2)
    ax.set_ylabel("gain 总量（×1e8）")
    ax.set_xticks(x)
    ax.set_xticklabels(df["period"], rotation=45, ha="right")
    ax.set_title(title, loc="left", pad=12)
    _clean(ax, t)
    return fig
