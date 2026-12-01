"""
绘图主题：一套调色板与 matplotlib 全局样式。

    from utils.theme import Theme
    from utils import plots

    plots.use_theme(Theme())                       # 默认
    plots.use_theme(Theme(series=("#2a78d6",)))    # 自备配色

分类色的取用顺序是固定的，``Theme.color(i)`` 超出长度时按 ``i % len(series)``
回绕；正负发散色与「其他」分组色单独命名，不会被分类色占用。
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns

SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
          "#008300", "#6250d6", "#e34948", "#17becf", "#a05a2c")
POSITIVE = "#2a78d6"
NEGATIVE = "#e34948"


class Theme:
    """配色与字号设置，``apply()`` 后写入 matplotlib rcParams。

    Args:
        surface: 画布底色
        ink / ink_2 / muted: 主文字、次文字、轴标签
        grid / axis: 网格线与坐标轴
        band / index_band: 时间轴与分类轴的交替底纹
        series: 分类色，按固定顺序取用
        positive / negative: 正负方向的发散色，默认取蓝/红一对
        neutral: 弱化线条（如漂移图的背景轨迹）
        other: 「其他」分组
        font: 中文字体候选，按顺序回退
        grid_width / dpi / title_size / label_size / tick_size: 字号与线宽
    """

    def __init__(self, *, surface: str = "#fcfcfb", ink: str = "#0b0b0b",
                 ink_2: str = "#52514e", muted: str = "#898781",
                 grid: str = "#e1e0d9", axis: str = "#c3c2b7",
                 band: str = "#f2f1ec", index_band: str = "#f7f6f2",
                 series: tuple[str, ...] = SERIES,
                 positive: str | None = None, negative: str | None = None,
                 neutral: str = "#a8a69e", other: str = "#b9b7ae",
                 font: tuple[str, ...] = ("Microsoft YaHei", "SimHei", "DejaVu Sans"),
                 grid_width: float = 0.8, dpi: int = 120,
                 title_size: float = 12, label_size: float = 10,
                 tick_size: float = 9):
        self.surface = surface
        self.ink = ink
        self.ink_2 = ink_2
        self.muted = muted
        self.grid = grid
        self.axis = axis
        self.band = band
        self.index_band = index_band
        self.series = tuple(series)
        self.positive = positive or POSITIVE
        self.negative = negative or NEGATIVE
        self.neutral = neutral
        self.other = other
        self.font = tuple(font)
        self.grid_width = grid_width
        self.dpi = dpi
        self.title_size = title_size
        self.label_size = label_size
        self.tick_size = tick_size
        self.applied = False

    def color(self, index: int) -> str:
        """第 index 个分类色；超出长度按 ``index % len(series)`` 回绕。

        需要每个系列颜色唯一的图（如行业构成）请直接取 ``series[index]``，
        并在 ``index >= len(series)`` 时报错，避免回绕后撞色。
        """
        return self.series[index % len(self.series)]

    def rc(self) -> dict:
        """对应的 matplotlib rcParams。"""
        return {
            "figure.facecolor": self.surface,
            "axes.facecolor": self.surface,
            "savefig.facecolor": self.surface,
            "font.sans-serif": list(self.font),
            "font.family": "sans-serif",
            "axes.unicode_minus": False,
            "axes.edgecolor": self.axis,
            "axes.labelcolor": self.ink_2,
            "axes.titlecolor": self.ink,
            "axes.titlesize": self.title_size,
            "axes.titleweight": "semibold",
            "axes.labelsize": self.label_size,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": self.grid,
            "grid.linewidth": self.grid_width,
            "xtick.color": self.muted,
            "ytick.color": self.muted,
            "xtick.labelsize": self.tick_size,
            "ytick.labelsize": self.tick_size,
            "legend.frameon": False,
            "legend.fontsize": self.tick_size,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "figure.dpi": self.dpi,
        }

    def apply(self) -> "Theme":
        """以 seaborn 的 white 样式为基底写入 rcParams，返回自身以便链式调用。"""
        rc = self.rc()
        sns.set_theme(style="white", context="notebook", rc=rc)
        plt.rcParams.update(rc)
        self.applied = True
        return self


DEFAULT = Theme()
