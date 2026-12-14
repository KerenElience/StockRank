# -*- coding: utf-8 -*-
"""Tushare fina_indicator 财务指标 PIT 面板：公告日 as-of，服务 CNE5 的 ETOP/CETOP/SGRO/EGRO。

原始数据源 ``data/fina_indicator`` 按报告期（``end_date``）年份分区，全市场
全季度，主键 ``(ts_code, end_date, ann_date)``。本脚本取全部季度、按主板代码
过滤，并把一行源数据拆成 5 个 ``source``，字段映射到旧 SCHEMA（下游
``risk_model_barra`` 读列名不变）：

* ``balance``：``assets_to_eqt``（权益乘数）、``debt_to_assets`` 等；
* ``growth``：``basic_eps_yoy`` 等同比增速；
* ``profit``：``eps``、``roe_avg``、``revenue_ps`` 等；
* ``cashflow``：``ocf_to_or``、``ebit_to_interest`` 等；
* ``dupont``：``ebit_of_gr`` 等杜邦指标。

源字段单位不统一：``assets_to_eqt`` / ``current_ratio`` / ``ebit_to_interest``
是倍数或小数，``ocf_to_or`` 是小数，``debt_to_assets`` / ``ebit_of_gr`` 等是
百分数。映射按旧 SCHEMA 口径逐字段换算：资产负债率、同比增速、``ebit_to_or``
等转为小数，``roe_avg`` / ``np_margin`` / ``gp_margin`` 与杜邦字段沿用百分数。
源不提供营收绝对值，``mb_revenue`` 用 ``revenue_ps × 报告期总股本`` 还原，总
股本取 ``stock_daily`` 在报告期当天（或之前最近交易日）的值（万股 → 股），
避免用未来送转后的股本；``net_profit`` 用 ``profit_to_gr × 营业总收入`` 还原。

每股/营收/利润为累计口径（Q1..Q4），统一滚动为 TTM：Q4 取全年，其余取
``本期累计 + 上年全年 - 上年同期``；资金流/EBIT 等比率用 TTM 分子分母重算，
任意交易日取到的是最近一期季报的滚动年度值。``roe_ttm = eps_ttm / bps × 100``
（BPS 为报告期每股净资产）。

PIT：每个 ``(stock_code, stat_date)`` 只有一条当前快照，``ann_date`` 为公告日；
下游按 ``pub_date <= trade_date`` 做 as-of join，不能用 ``stat_date`` 回填。
与旧数据源类似，无法还原重述前的原始值。

派生字段（只对年报行计算，季度行前向沿用最近年报值）：
* ``growth_5y``：``basic_eps_yoy`` 连乘 5 年的 EPS 端点增长（旧口径）；
* ``sgro``：5 年每股营业收入（``mb_revenue / total_share``）对时间回归的斜率 /
  平均营业收入，CNE5 SGRO 口径；
* ``egro``：5 年 EPS（``eps``）对时间回归的斜率 / 平均 EPS，CNE5 EGRO 口径；
* ``growth_cne5``：``0.47*sgro + 0.24*egro``，仅用可得的两个描述符（按可用权重
  归一）；CNE5 的 EGIBS/EGIBS_s 分析师预期不可得。

数据落盘：
  ``data/financial_pit.parquet``  最终面板（长表，一行一个 stock/stat/source）

staging 使用内存 DuckDB，不落盘：源是完整季频快照，全量重建只需数秒，
派生字段用 SQL 原地重算后直接 ``COPY`` 成 parquet，避免多维护一个与输出
等价的 `.duckdb` 文件。

用法：
  e:/code/venv/Scripts/python.exe scripts/data/financial_pit.py
  e:/code/venv/Scripts/python.exe scripts/data/financial_pit.py --codes 600519.SH
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common.paths import FINA_INDICATOR, FINANCIAL_PIT, ORIGIN_DB
from scripts.common.universe import MAINBOARD_PREFIX

logger = logging.getLogger("financial_pit")

TABLE = "financial_quarterly"
SOURCE_BALANCE = "balance"
SOURCE_GROWTH = "growth"
SOURCE_PROFIT = "profit"
SOURCE_CASHFLOW = "cashflow"
SOURCE_DUPONT = "dupont"
ALL_SOURCES = (SOURCE_BALANCE, SOURCE_GROWTH, SOURCE_PROFIT,
               SOURCE_CASHFLOW, SOURCE_DUPONT)

# 最终 Parquet 的列与顺序；内存 staging 表与之一致
SCHEMA: dict[str, pl.DataType] = {
    "stock_code": pl.Utf8, "stat_date": pl.Date, "pub_date": pl.Date, "source": pl.Utf8, 
    # balance
    "asset_to_equity": pl.Float64, "liability_to_asset": pl.Float64, "current_ratio": pl.Float64, "quick_ratio": pl.Float64, "cash_ratio": pl.Float64,
    # growth
    "yoy_equity": pl.Float64, "yoy_asset": pl.Float64, "yoy_ni": pl.Float64, "yoy_eps_basic": pl.Float64, "yoy_pni": pl.Float64, "growth_5y": pl.Float64, "growth_years": pl.Int8,
    # profit
    "eps_ttm": pl.Float64, "net_profit": pl.Float64, "roe_avg": pl.Float64, "np_margin": pl.Float64, "gp_margin": pl.Float64, "mb_revenue": pl.Float64, "total_share": pl.Float64, "liqa_share": pl.Float64, "bps": pl.Float64,
    # cashflow
    "cfo_to_or": pl.Float64, "ebit_to_interest": pl.Float64, "cfo_to_np": pl.Float64, "cfo_to_gr": pl.Float64, "ca_to_asset": pl.Float64, "nca_to_asset": pl.Float64, "tangible_asset_to_asset": pl.Float64,
    # dupont
    "dupont_roe": pl.Float64, "dupont_asset_to_equity": pl.Float64, "dupont_asset_turn": pl.Float64, "dupont_pnitoni": pl.Float64, "dupont_nitogr": pl.Float64, "dupont_tax_burden": pl.Float64, "dupont_int_burden": pl.Float64, "ebit_to_or": pl.Float64,
    # derived
    "roe_ttm": pl.Float64, "sgro": pl.Float64, "egro": pl.Float64, "growth_cne5": pl.Float64,
}
COLUMNS = list(SCHEMA)

# 从源 parquet 读取的列：映射、还原营收/净利润与派生字段所需
SOURCE_COLUMNS = [
    "ts_code", "end_date", "ann_date",
    # balance
    "assets_to_eqt", "debt_to_assets", "current_ratio", "quick_ratio",
    "cash_ratio",
    # growth
    "eqt_yoy", "assets_yoy", "netprofit_yoy", "basic_eps_yoy",
    "dt_netprofit_yoy",
    # profit
    "eps", "roe", "roe_avg", "netprofit_margin", "grossprofit_margin",
    "revenue_ps", "total_revenue_ps", "profit_to_gr", "bps",
    # cashflow
    "ocf_to_or", "ebit_to_interest", "ocf_to_profit", "ca_to_assets",
    "nca_to_assets", "tbassets_to_totalassets",
    # dupont
    "dp_assets_to_eqt", "assets_turn", "tax_to_ebt", "ebit_of_gr",
]


def _duck_type(dtype: pl.DataType) -> str:
    if dtype == pl.Utf8:
        return "VARCHAR"
    if dtype == pl.Date:
        return "DATE"
    if dtype == pl.Float64:
        return "DOUBLE"
    if dtype == pl.Int8:
        return "TINYINT"
    raise TypeError(f"未支持的 Polars 类型: {dtype}")


def _source_files(path: Path, start_year: int, end_year: int | None) -> list[str]:
    """按 ``year=YYYY`` 子目录剪枝，兼容 year / year-month-day 混合布局。

    源的历史年份是 ``year=YYYY/YYYY.parquet``，增量年份可能是
    ``year=YYYY/month=MM/day=DD/*.parquet``，分区层级不一致，不能直接
    开 ``hive_partitioning``。非分区目录回退到全量 glob。
    """
    path = Path(path)
    if path.is_file():
        return [str(path)]
    year_dirs = [d for d in path.glob("year=*") if d.is_dir()]
    if not year_dirs:
        return [str(path / "**" / "*.parquet")]
    files: list[str] = []
    for child in sorted(year_dirs):
        try:
            year = int(child.name.split("=", 1)[1])
        except ValueError:
            continue
        if year < start_year or (end_year is not None and year > end_year):
            continue
        files.extend(str(p) for p in sorted(child.rglob("*.parquet")))
    if not files:
        # 年份区间内没有文件（例如 --start-year 写错）：退回全量 glob，
        # 让 end_date 过滤得到空表，由 build() 走原来的友好报错路径。
        return [str(path / "**" / "*.parquet")]
    return files


def load_source(path: Path = FINA_INDICATOR, start_year: int = 1990,
                end_year: int | None = None,
                codes: set[str] | None = None) -> pl.DataFrame:
    """读取 fina_indicator 季报行（主板，全部报告期）。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"财务指标数据源不存在: {path}")
    scan = pl.scan_parquet(_source_files(path, start_year, end_year),
                           low_memory=True)
    scan = scan.select(SOURCE_COLUMNS)
    scan = scan.filter(
        pl.col("end_date").str.len_chars() == 8,
        pl.col("ann_date").str.len_chars() == 8,
        pl.col("ts_code").str.slice(0, 3).is_in(MAINBOARD_PREFIX),
    )
    year = pl.col("end_date").str.slice(0, 4).cast(pl.Int32, strict=False)
    scan = scan.filter(year >= start_year)
    if end_year is not None:
        scan = scan.filter(year <= end_year)
    if codes:
        scan = scan.filter(pl.col("ts_code").is_in(sorted(codes)))
    frame = scan.collect().with_columns(
        pl.col("end_date").str.to_date("%Y%m%d", strict=False).alias("stat_date"),
        pl.col("ann_date").str.to_date("%Y%m%d", strict=False).alias("pub_date"),
    ).drop_nulls(["stat_date", "pub_date"])
    if frame.is_empty():
        return frame
    # 公告日不可能早于报告期；异常时以报告期为最早可见时点，避免前视
    return frame.with_columns(
        pl.max_horizontal(pl.col("pub_date"), pl.col("stat_date")).alias("pub_date"))


def load_period_share(periods: pl.DataFrame,
                      db: Path = ORIGIN_DB) -> pl.DataFrame:
    """每个报告期所在月的最后一个交易日总股本（万股）。

    报告期都是季末，当月最后交易日一定不晚于报告期，因此既避免用未来
    送转/增发后的股本还原营收（前视），又比逐日 ASOF 快一个量级。
    """
    prefixes = ", ".join(f"'{p}'" for p in MAINBOARD_PREFIX)
    con = duckdb.connect(str(db), read_only=True)
    try:
        con.register("periods", periods.with_columns(
            pl.col("stat_date").dt.truncate("1mo").alias("stat_month")
        ).to_arrow())
        frame = con.execute(
            "SELECT p.ts_code, p.stat_date, s.period_share"
            " FROM periods p"
            " LEFT JOIN ("
            "   SELECT stock_code, CAST(date_trunc('month', date) AS DATE) AS ym,"
            "          arg_max(total_share, date) AS period_share"
            "   FROM stock_daily"
            f"  WHERE substr(stock_code, 1, 3) IN ({prefixes})"
            "    AND total_share > 0"
            "   GROUP BY stock_code, ym) s"
            " ON s.stock_code = p.ts_code AND s.ym = p.stat_month").pl()
    finally:
        con.unregister("periods")
        con.close()
    return frame


def _source_frame(base: pl.DataFrame, source: str,
                  mapping: dict[str, pl.Expr]) -> pl.DataFrame:
    """以全字段空值骨架 + source 映射构造一个 source 的长表分片。"""
    cols: dict[str, pl.Expr] = {
        c: pl.lit(None, dtype=SCHEMA[c])
        for c in COLUMNS
        if c not in ("stock_code", "stat_date", "pub_date", "source")
    }
    cols.update(mapping)
    return base.select(
        pl.col("ts_code").alias("stock_code"),
        pl.col("stat_date"),
        pl.col("pub_date"),
        pl.lit(source).alias("source"),
        *[expr.alias(name) for name, expr in cols.items()],
    )


TTM_COLS = ("eps", "revenue_ps", "total_revenue_ps", "rev_cum", "trev_cum",
            "cfo_cum", "ebit_cum", "profit_cum")


def add_ttm(frame: pl.DataFrame) -> pl.DataFrame:
    """累计口径列 → TTM：Q4 取全年，其余 = 本累计 + 上年全年 - 上年同期。

    上年全年按 Q4 行对齐；上年同期用 shift(4) 并校验月份/年份连续，缺季时
    置空，避免错位差分。
    """
    frame = frame.sort(["ts_code", "stat_date"]).with_columns(
        pl.col("stat_date").dt.year().alias("_year"),
        pl.col("stat_date").dt.month().alias("_month"),
    )
    fy = (frame.filter(pl.col("_month") == 12)
          .select("ts_code", (pl.col("_year") + 1).alias("_year"),
                  *[pl.col(c).alias(f"_fy_{c}") for c in TTM_COLS]))
    frame = frame.join(fy, on=["ts_code", "_year"], how="left")
    frame = frame.with_columns(
        pl.col("stat_date").shift(4).over("ts_code").alias("_prev_date"),
        *[pl.col(c).shift(4).over("ts_code").alias(f"_prev_{c}")
          for c in TTM_COLS])
    same_quarter = (
        (pl.col("_prev_date").dt.month() == pl.col("_month"))
        & (pl.col("_prev_date").dt.year() == pl.col("_year") - 1))
    exprs = [
        pl.when(pl.col("_month") == 12)
        .then(pl.col(c))
        .otherwise(
            pl.when(same_quarter
                    & pl.col(f"_fy_{c}").is_not_null()
                    & pl.col(f"_prev_{c}").is_not_null())
            .then(pl.col(c) + pl.col(f"_fy_{c}") - pl.col(f"_prev_{c}"))
            .otherwise(None))
        .alias(f"{c}_ttm")
        for c in TTM_COLS
    ]
    return (frame.with_columns(exprs)
            .drop(["_year", "_month", "_prev_date"]
                  + [f"_fy_{c}" for c in TTM_COLS]
                  + [f"_prev_{c}" for c in TTM_COLS]))


def map_rows(frame: pl.DataFrame, share: pl.DataFrame) -> pl.DataFrame:
    """源季报行 → 5 个 source 的长表（一行源数据展开为 5 行）。

    每股/营收/利润按 TTM 滚动；比率用 TTM 分子分母重算，避免累计值口径的
    季度错配；资产负债类比率直接取当期值。
    """
    base = (frame.join(share, on=["ts_code", "stat_date"], how="left")
            .with_columns(
                # 万股 → 股
                (pl.col("period_share") * 1e4).alias("share"),
                # 累计口径绝对值（元）
                (pl.col("revenue_ps") * pl.col("period_share") * 1e4)
                .alias("rev_cum"),
                (pl.col("total_revenue_ps") * pl.col("period_share") * 1e4)
                .alias("trev_cum"),
            )
            .with_columns(
                (pl.col("ocf_to_or") * pl.col("rev_cum")).alias("cfo_cum"),
                (pl.col("ebit_of_gr") / 100.0 * pl.col("trev_cum"))
                .alias("ebit_cum"),
                (pl.col("profit_to_gr") / 100.0 * pl.col("trev_cum"))
                .alias("profit_cum"),
            ))
    base = add_ttm(base)

    def ratio(num: str, den: str) -> pl.Expr:
        return (pl.when(pl.col(den) != 0).then(pl.col(num) / pl.col(den))
                .otherwise(None))

    # 源字段单位不统一：assets_to_eqt / current_ratio 等是倍数，ocf_to_or 是
    # 小数；debt_to_assets / ebit_of_gr 等是百分数。逐一按实测口径换算。
    balance = _source_frame(base, SOURCE_BALANCE, {
        "asset_to_equity": pl.col("assets_to_eqt"),
        "liability_to_asset": pl.col("debt_to_assets") / 100.0,
        "current_ratio": pl.col("current_ratio"),
        "quick_ratio": pl.col("quick_ratio"),
        "cash_ratio": pl.col("cash_ratio"),
    })
    growth = _source_frame(base, SOURCE_GROWTH, {
        "yoy_equity": pl.col("eqt_yoy") / 100.0,
        "yoy_asset": pl.col("assets_yoy") / 100.0,
        "yoy_ni": pl.col("netprofit_yoy") / 100.0,
        "yoy_eps_basic": pl.col("basic_eps_yoy") / 100.0,
        "yoy_pni": pl.col("dt_netprofit_yoy") / 100.0,
    })
    # roe_avg / np_margin / gp_margin 保持百分数；roe_ttm 用 TTM EPS / BPS
    profit = _source_frame(base, SOURCE_PROFIT, {
        "eps_ttm": pl.col("eps_ttm"),
        "net_profit": pl.col("profit_cum_ttm"),
        "roe_avg": pl.col("roe_avg"),
        "np_margin": pl.col("netprofit_margin"),
        "gp_margin": pl.col("grossprofit_margin"),
        "mb_revenue": pl.col("rev_cum_ttm"),
        "total_share": pl.col("share"),
        "bps": pl.col("bps"),
        "roe_ttm": (pl.when(pl.col("bps") > 0)
                    .then(pl.col("eps_ttm") / pl.col("bps") * 100.0)
                    .otherwise(None)),
    })
    # 现金流/EBIT 比率用 TTM 分子分母；ebit_to_interest 本身是倍数
    cashflow = _source_frame(base, SOURCE_CASHFLOW, {
        "cfo_to_or": ratio("cfo_cum_ttm", "rev_cum_ttm"),
        "ebit_to_interest": pl.col("ebit_to_interest"),
        "cfo_to_np": ratio("cfo_cum_ttm", "profit_cum_ttm"),
        "ca_to_asset": pl.col("ca_to_assets") / 100.0,
        "nca_to_asset": pl.col("nca_to_assets") / 100.0,
        "tangible_asset_to_asset": pl.col("tbassets_to_totalassets") / 100.0,
    })
    # dupont 多数字段沿用百分数；ebit_to_or 必须是小数（barra 用它乘营收）
    dupont = _source_frame(base, SOURCE_DUPONT, {
        "dupont_roe": pl.col("roe"),
        "dupont_asset_to_equity": pl.col("dp_assets_to_eqt"),
        "dupont_asset_turn": pl.col("assets_turn"),
        "dupont_pnitoni": pl.col("profit_to_gr"),
        "dupont_tax_burden": pl.col("tax_to_ebt"),
        "ebit_to_or": ratio("ebit_cum_ttm", "trev_cum_ttm"),
    })
    return pl.concat([balance, growth, profit, cashflow, dupont])


class FinancialPitBuilder:
    """内存 staging：全量插入后原地重算派生字段，不落盘。

    源是完整季频快照，旧流程每次也都会 drop 后全量重建，持久化 DuckDB
    没有收益，反而多一份与 parquet 等价的派生产物。这里用内存库保留
    SQL 的原地 UPDATE，最后直接 COPY 成 parquet。
    """

    def __init__(self):
        self.con = duckdb.connect()
        self._create_table()

    def _create_table(self) -> None:
        defs = []
        for name, dtype in SCHEMA.items():
            typ = _duck_type(dtype)
            if name in ("stock_code", "stat_date", "source"):
                typ += " NOT NULL"
            defs.append(f"{name} {typ}")
        self.con.execute(f"CREATE TABLE {TABLE} ({', '.join(defs)})")

    def insert(self, frame: pl.DataFrame) -> int:
        if frame is None or frame.is_empty():
            return 0
        frame = frame.select(COLUMNS)
        cols = ", ".join(COLUMNS)
        self.con.register("tmp_fin", frame.to_arrow())
        try:
            self.con.execute(
                f"INSERT INTO {TABLE} ({cols}) SELECT {cols} FROM tmp_fin")
        finally:
            self.con.unregister("tmp_fin")
        return frame.height

    def recompute_growth(self) -> int:
        """按年度 YOYEPSBasic 连乘 5 年，写回 growth_5y/growth_years。

        只对年报行计算；季度行前向沿用最近一个年报的值，保证 as-of join
        在季报公告后到年报披露前仍能取到最近年度 Growth。
        """
        frame = self.con.execute(
            f"SELECT stock_code, stat_date, yoy_eps_basic FROM {TABLE} "
            f"WHERE source = '{SOURCE_GROWTH}'").pl()
        if frame.is_empty():
            return 0
        frame = frame.sort(["stock_code", "stat_date"]).with_columns(
            pl.col("stat_date").dt.year().alias("year"),
            pl.col("stat_date").dt.month().alias("month"),
            pl.col("yoy_eps_basic").cast(pl.Float64))
        rows: list[tuple[str, dt.date, float | None, int | None]] = []
        for (code,), group in frame.group_by(["stock_code"], maintain_order=True):
            by_year = {
                int(y): v for y, m, v in zip(
                    group["year"], group["month"], group["yoy_eps_basic"])
                if int(m) == 12
            }
            for stat_date, year, month in zip(
                    group["stat_date"], group["year"], group["month"]):
                if int(month) != 12:
                    rows.append((code, stat_date, None, None))
                    continue
                year = int(year)
                values = [by_year.get(year - offset) for offset in range(5)]
                usable = [v for v in values if v is not None and np.isfinite(v)]
                if len(usable) == 5 and all(1.0 + v > 0 for v in usable):
                    growth = float(np.prod([1.0 + v for v in usable]) - 1.0)
                    years = 5
                else:
                    growth = None
                    years = len(usable)
                rows.append((code, stat_date, growth, years))
        calc = pl.DataFrame(
            rows,
            schema={"stock_code": pl.Utf8, "stat_date": pl.Date,
                    "growth_5y": pl.Float64, "growth_years": pl.Int8},
            orient="row").sort(["stock_code", "stat_date"])
        calc = calc.with_columns(
            pl.col("growth_5y").forward_fill().over("stock_code"),
            pl.col("growth_years").forward_fill().over("stock_code"))
        self.con.register("growth_calc", calc.to_arrow())
        try:
            self.con.execute(f"""
                UPDATE {TABLE} AS f
                SET growth_5y = g.growth_5y,
                    growth_years = g.growth_years
                FROM growth_calc AS g
                WHERE f.stock_code = g.stock_code
                  AND f.stat_date = g.stat_date
                  AND f.source = '{SOURCE_GROWTH}'
            """)
        finally:
            self.con.unregister("growth_calc")
        return calc.height

    def recompute_profit_metrics(self) -> int:
        """用 profit 的 MBRevenue/epsTTM 计算 CNE5 SGRO、EGRO 与组合。

        SGRO：每股营业收入（MBRevenue/totalShare）对 5 个年度回归的斜率/均值；
        EGRO：EPS TTM 对 5 个年度回归的斜率/均值；``growth_cne5`` 用可得描述符
        0.47/0.24 的相对权重并按可用权重归一。回归只用年报行，季度行前向沿用
        最近年报的派生值。
        """
        frame = self.con.execute(
            f"SELECT stock_code, stat_date, mb_revenue, eps_ttm, total_share "
            f"FROM {TABLE} WHERE source = '{SOURCE_PROFIT}'").pl()
        if frame.is_empty():
            return 0
        frame = frame.sort(["stock_code", "stat_date"]).with_columns(
            pl.col("stat_date").dt.year().alias("year"),
            pl.col("stat_date").dt.month().alias("month"))
        rows: list[tuple[str, dt.date, float | None, float | None, float | None]] = []
        for (code,), group in frame.group_by(["stock_code"], maintain_order=True):
            by_year = {
                int(y): (rev, eps, shares)
                for y, m, rev, eps, shares in zip(
                    group["year"], group["month"], group["mb_revenue"],
                    group["eps_ttm"], group["total_share"])
                if int(m) == 12
            }
            for stat_date, year, month in zip(
                    group["stat_date"], group["year"], group["month"]):
                if int(month) != 12:
                    rows.append((code, stat_date, None, None, None))
                    continue
                year = int(year)
                # 回归要求时间升序：Y-4 .. Y，而不是 Y .. Y-4
                window = [by_year.get(year - offset) for offset in range(4, -1, -1)]
                sgro = egro = growth = None
                if all(item is not None for item in window):
                    sales = []
                    eps = []
                    sales_ok = True
                    for rev, eps_t, shares in window:
                        if (rev is None or shares is None or shares <= 0
                                or eps_t is None):
                            sales_ok = False
                        else:
                            sales.append(rev / shares)
                        eps.append(eps_t)
                    if sales_ok:
                        sgro = _regression_growth(sales, positive=True)
                    if all(v is not None for v in eps):
                        egro = _regression_growth(eps, positive=False)
                    parts = []
                    if sgro is not None:
                        parts.append((0.47, sgro))
                    if egro is not None:
                        parts.append((0.24, egro))
                    if parts:
                        total_w = sum(w for w, _ in parts)
                        growth = sum(w * v for w, v in parts) / total_w
                rows.append((code, stat_date, sgro, egro, growth))
        calc = pl.DataFrame(
            rows,
            schema={"stock_code": pl.Utf8, "stat_date": pl.Date,
                    "sgro": pl.Float64, "egro": pl.Float64,
                    "growth_cne5": pl.Float64},
            orient="row").sort(["stock_code", "stat_date"])
        calc = calc.with_columns(
            pl.col("sgro").forward_fill().over("stock_code"),
            pl.col("egro").forward_fill().over("stock_code"),
            pl.col("growth_cne5").forward_fill().over("stock_code"))
        self.con.register("profit_calc", calc.to_arrow())
        try:
            self.con.execute(f"""
                UPDATE {TABLE} AS f
                SET sgro = g.sgro,
                    egro = g.egro,
                    growth_cne5 = g.growth_cne5
                FROM profit_calc AS g
                WHERE f.stock_code = g.stock_code
                  AND f.stat_date = g.stat_date
                  AND f.source = '{SOURCE_PROFIT}'
            """)
        finally:
            self.con.unregister("profit_calc")
        return calc.height

    def export(self, out: Path) -> None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        cols = ", ".join(COLUMNS)
        path = out.as_posix().replace("'", "''")
        self.con.execute(
            f"COPY (SELECT {cols} FROM {TABLE} "
            f"ORDER BY stock_code, stat_date, source) "
            f"TO '{path}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        logger.info("已写出 %s", out)

    def close(self) -> None:
        self.con.close()


def _regression_growth(values: list[float], positive: bool) -> float | None:
    """5 个年度值对时间（-2..2）回归的斜率 / 均值。"""
    v = np.asarray(values, dtype=np.float64)
    if v.size != 5 or not np.isfinite(v).all():
        return None
    if positive and (v <= 0).any():
        return None
    mean = float(v.mean())
    if abs(mean) <= 1e-9:
        return None
    x = np.arange(5, dtype=np.float64) - 2.0
    slope = float((x * (v - mean)).sum() / 10.0)
    return slope / mean


def _parse_codes(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {c.strip().upper() for c in value.split(",") if c.strip()}


def build(args: argparse.Namespace) -> int:
    # 源是完整季频快照，全量重建只需数秒；不做增量，避免 TTM 差分窗口
    # 缺上年同期、边缘行覆盖旧值之类的边界问题
    frame = load_source(args.source, args.start_year, args.end_year,
                        codes=_parse_codes(args.codes))
    if frame.is_empty():
        logger.error("数据源没有匹配的季报行（检查 --start-year/--end-year/--codes）")
        return 1
    if args.limit > 0:
        keep = frame["ts_code"].unique().sort().head(args.limit)
        frame = frame.filter(pl.col("ts_code").is_in(keep))
    logger.info("季报行 %d | 股票 %d 只 | %s ~ %s | 来源 %s",
                frame.height, frame["ts_code"].n_unique(),
                frame["stat_date"].min(), frame["stat_date"].max(),
                args.source)

    periods = frame.select("ts_code", "stat_date").unique()
    share = load_period_share(periods)
    long = map_rows(frame, share)
    n_rows = long.height
    logger.info("长表 %d 行（%d 个 source）", n_rows, len(ALL_SOURCES))
    del frame, periods, share

    # 内存表用普通 INSERT，不再靠 ON CONFLICT 去重；这里显式校验
    # (stock_code, stat_date, source) 唯一，否则会产生重复行。
    dup = (long.group_by(["stock_code", "stat_date", "source"]).len()
           .filter(pl.col("len") > 1))
    if dup.height:
        raise ValueError(f"长表重复键 {dup.height} 组，例如 {dup.head(3).to_dicts()}")

    t0 = dt.datetime.now()
    store = FinancialPitBuilder()
    for i in range(0, n_rows, 100_000):
        store.insert(long[i: i + 100_000])
    del long
    n_growth = store.recompute_growth()
    n_profit = store.recompute_profit_metrics()
    store.export(args.out)
    store.close()
    logger.info("完成: 导入 %d 行 / growth %d 条 / profit %d 条 / 用时 %.1f 秒",
                n_rows, n_growth, n_profit,
                (dt.datetime.now() - t0).total_seconds())
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="fina_indicator 财务指标 PIT 面板（公告日 as-of；ETOP/CETOP/SGRO/EGRO）")
    ap.add_argument("--source", default=FINA_INDICATOR, type=Path,
                    help="fina_indicator 源目录（默认 conf.json 的 fina_indicator_source）")
    ap.add_argument("--out", default=FINANCIAL_PIT, type=Path,
                    help="输出 parquet（默认 conf.json 的 financial_pit_panel）")
    ap.add_argument("--start-year", default=1990, type=int,
                    help="报告期起始年（2014 可覆盖 2019 起的 5 年 Growth）")
    ap.add_argument("--end-year", default=None, type=int,
                    help="报告期结束年（默认今天所在年份）")
    ap.add_argument("--codes", default=None,
                    help="只处理指定代码，逗号分隔，如 600519.SH,000001.SZ")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 只（试跑）")
    args = ap.parse_args(argv)
    if args.end_year is None:
        args.end_year = dt.date.today().year
    return args


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        force=True)
    return build(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
