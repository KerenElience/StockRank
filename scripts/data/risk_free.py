# -*- coding: utf-8 -*-
"""PIT 无风险利率：优先 3M SHIBOR，回退 1 年期定存基准利率。

CNE5 Beta 用超额收益回归：``r_i - rf`` 对 ``r_m - rf``。常数 rf 不改变
Beta，但 A 股利率在样本期内多次切换，时变 rf 会让 Beta 与市场因子更接近
CNE5 口径。这里只取“当日已知”的利率：

* 3M SHIBOR（akshare ``rate_interbank``）为当日定盘利率，日频，2006-10 起；
* 1 年期定存基准利率（baostock ``query_deposit_rate_data``）按生效日
  ``pubDate`` 阶梯变化，用 as-of 前向填充。

输出 ``data/risk_free.parquet``：``date, rf_annual, rf_daily, source``。
``rf_daily = (1 + rf_annual) ** (1/252) - 1``；下游按交易日 forward-fill。
注意本文件不把利率向前平移，模型在 ``_beta`` 中使用 ``rf[t-1]`` 对应
``t-1 → t`` 的收益区间，避免用未来利率。

用法：
  e:/code/venv/Scripts/python.exe scripts/data/risk_free.py
  e:/code/venv/Scripts/python.exe scripts/data/risk_free.py --source deposit
  e:/code/venv/Scripts/python.exe scripts/data/risk_free.py --start 2010-01-01
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common.dates import to_date
from scripts.common.paths import RISK_FREE
from scripts.common.windows import TRADING_DAYS

logger = logging.getLogger("risk_free")

SHIBOR_START = dt.date(2006, 10, 8)


def fetch_shibor(end: dt.date) -> pl.DataFrame:
    """3M SHIBOR：akshare rate_interbank，返回 date/rf_annual。"""
    import akshare as ak

    frame = ak.rate_interbank(market="上海银行同业拆借市场",
                              symbol="Shibor人民币", indicator="3月")
    if frame is None or frame.empty:
        raise RuntimeError("3M SHIBOR 返回空表")
    # 列顺序固定为 报告日, 利率, 涨跌；按位置取避免中文列名编码问题
    frame = frame.iloc[:, :2].copy()
    frame.columns = ["date", "rate"]
    frame["date"] = [d.date() if hasattr(d, "date") else to_date(d)
                     for d in frame["date"]]
    frame["rate"] = np.asarray(frame["rate"], dtype=np.float64)
    frame = frame.dropna(subset=["date", "rate"])
    out = pl.DataFrame({
        "date": [d for d in frame["date"]],
        "rf_annual": frame["rate"].to_numpy() / 100.0,
    }).unique(subset=["date"], keep="last").sort("date")
    logger.info("3M SHIBOR: %d 条，%s ~ %s", out.height,
                out["date"].min(), out["date"].max())
    return out


def fetch_deposit(end: dt.date) -> pl.DataFrame:
    """1 年期定存基准利率：baostock 按生效日 pubDate 阶梯发布。"""
    import baostock as bs

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock login 失败: {lg.error_code} {lg.error_msg}")
    try:
        rs = bs.query_deposit_rate_data(start_date="1990-01-01",
                                        end_date=end.isoformat())
        if rs.error_code != "0":
            raise RuntimeError(f"baostock 返回错误 {rs.error_code}: {rs.error_msg}")
        fields = list(rs.fields)
        rows = []
        while rs.next():
            raw = dict(zip(fields, rs.get_row_data()))
            date = to_date(raw.get("pubDate"))
            rate = raw.get("fixedDepositRate1Year")
            if date is None or rate in (None, ""):
                continue
            rows.append((date, float(rate) / 100.0))
    finally:
        bs.logout()
    if not rows:
        raise RuntimeError("1 年期定存利率返回空表")
    out = pl.DataFrame(rows, schema={"date": pl.Date, "rf_annual": pl.Float64},
                       orient="row").unique(subset=["date"], keep="last").sort("date")
    logger.info("1Y 定存基准: %d 条，%s ~ %s", out.height,
                out["date"].min(), out["date"].max())
    return out


def build(start: dt.date, end: dt.date, source: str) -> pl.DataFrame:
    """拉取并规范化；auto 先 SHIBOR，失败回退定存。"""
    selected = source
    if source in ("auto", "shibor"):
        try:
            out = fetch_shibor(end)
            selected = "shibor_3m"
        except Exception as exc:  # noqa: BLE001
            if source == "shibor":
                raise
            logger.warning("3M SHIBOR 拉取失败（%s），回退 1Y 定存", exc)
            out = fetch_deposit(end)
            selected = "deposit_1y"
    else:
        out = fetch_deposit(end)
        selected = "deposit_1y"

    out = (out.filter(pl.col("date").is_between(start, end))
           .filter(pl.col("rf_annual").is_finite())
           .filter(pl.col("rf_annual").is_between(0.0, 0.2))
           .sort("date"))
    if out.is_empty():
        raise RuntimeError(f"{selected} 在 {start} ~ {end} 无有效记录")
    out = out.with_columns(
        ((1.0 + pl.col("rf_annual")) ** (1.0 / TRADING_DAYS) - 1.0).alias("rf_daily"),
        pl.lit(selected).alias("source"),
    ).select(["date", "rf_annual", "rf_daily", "source"])
    logger.info("无风险利率: %d 条 | %s | 年化 %.2f%% ~ %.2f%% | 日均 %.4f%%",
                out.height, selected,
                100 * float(out["rf_annual"].min()),
                100 * float(out["rf_annual"].max()),
                100 * float(out["rf_daily"].mean()))
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="PIT 无风险利率（3M SHIBOR / 1Y 定存）")
    ap.add_argument("--out", default=RISK_FREE, type=Path,
                    help="输出 parquet（默认 conf.json 的 risk_free_panel）")
    ap.add_argument("--source", choices=("auto", "shibor", "deposit"),
                    default="auto", help="auto=SHIBOR 失败回退定存")
    ap.add_argument("--start", default=SHIBOR_START.isoformat(),
                    help="起始日期（默认 2006-10-08，SHIBOR 起点）")
    ap.add_argument("--end", default=dt.date.today().isoformat(), help="结束日期")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        force=True)
    args = parse_args(argv)
    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)
    out = build(start, end, args.source)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(out_path, compression="zstd", compression_level=5)
    logger.info("已写出 %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
