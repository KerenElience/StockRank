"""质量 / 盈利能力基本面因子（financial_pit PIT as-of）。

本模块在导入时把注册表注册到 ``FUND79_REGISTRY``，随主 raw panel 一起
构建。所有质量/盈利因子在**构造层先做行业内 rank** 再进入 clean panel：
财务比率的行业差异（毛利率、资产周转率、现金流质量）是主要变异来源，
远大于行业均值差可以描述的范围，rankz 的行业哑变量线性投影只能去均值，
无法消除行业内部的分布形状差异。

``fund_cfo_to_np`` 用 ``cfo / |net_profit|`` 定义（等价于 ``cfo_to_np ×
sign(net_profit)``）：亏损样本不再被剔除，而是用绝对分母修正符号，避免
"只取盈利样本"带来的选择偏差；所有净利润非零样本进入同一行业内排序。

面板约束：调用方需按 ``pub_date`` 做 PIT as-of join，并提供
``REQUIRED_COLUMNS`` 中的列；``build_feature_panel.MarketLoader`` 已从
``financial_pit.parquet`` 的 profit source 注入这些字段。
"""
from __future__ import annotations

import polars as pl

from src.factors.registry import FactorEntry, register_fund79

from ._ops import CS_PART, cs_rank

REQUIRED_COLUMNS = (
    "net_profit", "np_margin", "gp_margin", "ebit_to_or",
    "cfo_to_np", "cfo_to_or", "dupont_asset_turn",
    "tangible_asset_to_asset", "industry",
)


def _ind_rank(panel: pl.DataFrame, value: pl.Expr, name: str) -> pl.Series:
    """行业内截面 rank（0–1），空值不参与排序。"""
    return panel.select(
        cs_rank(value, [CS_PART, "industry"]).alias(name)
    ).to_series()


# ---------------------------------------------------------------------------
# 质量 / 盈利能力
# ---------------------------------------------------------------------------

def fund_np_margin(panel: pl.DataFrame) -> pl.Series:
    """净利率行业内分位：净利润 / 营业收入。"""
    return _ind_rank(panel, pl.col("np_margin"), "fund_np_margin")


def fund_gp_margin(panel: pl.DataFrame) -> pl.Series:
    """毛利率行业内分位。"""
    return _ind_rank(panel, pl.col("gp_margin"), "fund_gp_margin")


def fund_ebit_margin(panel: pl.DataFrame) -> pl.Series:
    """EBIT / 营业收入 行业内分位。"""
    return _ind_rank(panel, pl.col("ebit_to_or"), "fund_ebit_margin")


def fund_cfo_to_np(panel: pl.DataFrame) -> pl.Series:
    """经营现金流 / |净利润| 行业内分位（亏损样本按绝对分母修正符号）。"""
    value = (pl.when(pl.col("net_profit") != 0)
             .then(pl.col("cfo_to_np") * pl.col("net_profit").sign())
             .otherwise(None))
    return _ind_rank(panel, value, "fund_cfo_to_np")


def fund_cfo_to_or(panel: pl.DataFrame) -> pl.Series:
    """经营现金流 / 营业收入 行业内分位。"""
    return _ind_rank(panel, pl.col("cfo_to_or"), "fund_cfo_to_or")


def fund_asset_turn(panel: pl.DataFrame) -> pl.Series:
    """杜邦资产周转率行业内分位。"""
    return _ind_rank(panel, pl.col("dupont_asset_turn"), "fund_asset_turn")


def fund_tangible_asset_ratio(panel: pl.DataFrame) -> pl.Series:
    """有形资产 / 总资产 行业内分位。"""
    return _ind_rank(panel, pl.col("tangible_asset_to_asset"),
                     "fund_tangible_asset_ratio")


_ENTRIES = (
    # 质量 / 盈利（行业内 rank）
    ("fund_np_margin", fund_np_margin, "normal", "fundamental_quality",
     "净利率行业内分位"),
    ("fund_gp_margin", fund_gp_margin, "normal", "fundamental_quality",
     "毛利率行业内分位"),
    ("fund_ebit_margin", fund_ebit_margin, "normal", "fundamental_quality",
     "EBIT/营业收入行业内分位"),
    ("fund_cfo_to_np", fund_cfo_to_np, "normal", "fundamental_quality",
     "经营现金流/|净利润|行业内分位（亏损按绝对分母修正）"),
    ("fund_cfo_to_or", fund_cfo_to_or, "normal", "fundamental_quality",
     "经营现金流/营业收入行业内分位"),
    ("fund_asset_turn", fund_asset_turn, "normal", "fundamental_quality",
     "杜邦资产周转率行业内分位"),
    ("fund_tangible_asset_ratio", fund_tangible_asset_ratio, "normal",
     "fundamental_quality", "有形资产/总资产行业内分位"),
)

for _fid, _impl, _direction, _category, _description in _ENTRIES:
    register_fund79(FactorEntry(id=_fid, impl=_impl, direction=_direction,
                                category=_category, description=_description))
