#!/usr/bin/env python3
"""申万 PIT 行业面板构建。

从申万官方下载中心获取 2021 版行业代码表与个股行业变动历史，结合申万
2014 版分类名称，构建逐日有效的申万一级/二级/三级行业面板。行业归属
只使用当日已生效的 ``计入日期``，不做当前分类回填。

2014 之前的个股归属也来自同一份变动历史（最早 1990）。旧版代码（2003/2011
版体系）的官方代码表已下架，名称用 2014-02-21 成批切换的旧代码 → 新代码
映射做多数投票推断；少数无法推断的代码保留代码、名称留空。``taxonomy``
按日期标注 ``sw2003`` / ``sw2011`` / ``sw2014`` / ``sw2021``。

子命令：
  sw-pit         构建 PIT 日频行业面板（默认 data/sw_industry.parquet）

用法：
  e:/code/venv/Scripts/python.exe scripts/data/industry.py sw-pit
  e:/code/venv/Scripts/python.exe scripts/data/industry.py sw-pit --incremental
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from dataclasses import dataclass
from datetime import date as Date
from datetime import datetime
from pathlib import Path

import duckdb
import polars as pl
import requests

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common.dates import to_date  # noqa: E402
from scripts.common.paths import ORIGIN_DB, SW_INDUSTRY  # noqa: E402

DEFAULT_DB = ORIGIN_DB

# 申万官方下载中心。2021 版代码表与个股分类变动历史在同一目录。
SW2021_URL = ("https://www.swsresearch.com/swindex/pdf/SwClass2021/"
              "SwClassCode_2021.xls")
SW_STOCK_URL = ("https://www.swsresearch.com/swindex/pdf/SwClass2021/"
                "StockClassifyUse_stock.xls")
# 申万 2014 版分类的公开镜像（官方下载中心已不直接提供 2014 代码表）。
SW2014_URL = ("https://raw.githubusercontent.com/ramwin/china-public-data/"
              "master/%E7%94%B3%E9%93%B6%E4%B8%87%E5%9B%BD%E8%A1%8C%E4%B8%9A"
              "%E5%88%86%E7%B1%BB%E6%A0%87%E5%87%86.json")
SW_SWITCH = Date(2021, 7, 30)   # 申万 2021 版开始生效
SW2014_START = Date(2014, 2, 21)  # 申万 2014 版生效，也是旧版代码切换点
SW2011_START = Date(2011, 1, 1)   # 申万 2011 版开始生效
SW_PIT_START = Date(1990, 1, 1)   # 个股归属事件最早从 1990 起
SW_COLUMNS = (
    "date", "stock_code",
    "sw_lvl1_code", "sw_lvl1", "sw_lvl2_code", "sw_lvl2",
    "sw_lvl3_code", "sw_lvl3", "taxonomy",
)

logger = logging.getLogger("industry")


@dataclass(frozen=True)
class SwTaxonomy:
    """申万某一版分类的代码 → 名称映射。"""

    name: str
    level1: dict[str, str]
    level2: dict[str, str]
    level3: dict[str, str]

    def lookup(self, code: str) -> tuple[str | None, str | None, str | None]:
        """返回 6 位三级行业代码对应的一级/二级/三级名称。"""
        code = code.strip().zfill(6)
        c1 = code[:2] + "0000"
        c2 = code[:4] + "00"
        return self.level1.get(c1), self.level2.get(c2), self.level3.get(code)


def _cell(value) -> str | None:
    """把 Excel 单元格转成去空白字符串；空值返回 None。"""
    if value is None:
        return None
    try:
        import pandas as pd

        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text or None


def _code6(value) -> str | None:
    """统一股票/行业代码为 6 位数字字符串。"""
    text = _cell(value)
    if text is None:
        return None
    text = text.split(".")[0].strip()
    return text.zfill(6) if text.isdigit() else None


def _download(url: str, dest: Path, *, refresh: bool = False,
              timeout: float = 60.0) -> Path:
    """下载到本地缓存；申万站点证书链不完整时退回不校验 TLS。"""
    dest = Path(dest)
    if dest.exists() and not refresh and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                       "AppleWebKit/537.36"),
        "Referer": ("https://www.swsresearch.com/institute_sw/allIndex/"
                    "downloadCenter/industryType"),
    }
    logger.info("下载 %s", url)
    try:
        resp = requests.get(url, headers=headers, timeout=timeout,
                            verify=True)
    except requests.exceptions.SSLError:
        logger.warning("TLS 校验失败，改用不校验证书下载（仅公开数据）")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            resp = requests.get(url, headers=headers, timeout=timeout,
                                verify=False)
    resp.raise_for_status()
    if not resp.content:
        raise RuntimeError(f"下载内容为空: {url}")
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(resp.content)
    os.replace(tmp, dest)
    logger.info("已缓存 %s（%.1f KB）", dest, dest.stat().st_size / 1024)
    return dest


def read_sw2021(path: Path) -> SwTaxonomy:
    """读取申万官方 2021 版行业代码表（SwClassCode_2021.xls）。"""
    import pandas as pd

    frame = pd.read_excel(path, dtype=str)
    frame.columns = [str(c).strip() for c in frame.columns]
    required = {"行业代码", "一级行业名称", "二级行业名称", "三级行业名称"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} 缺少列: {sorted(missing)}")
    level1: dict[str, str] = {}
    level2: dict[str, str] = {}
    level3: dict[str, str] = {}
    for record in frame.to_dict("records"):
        code = _code6(record.get("行业代码"))
        if code is None:
            continue
        # 官方表每行把一、二、三级名称都带出来；按代码层级只归档一次。
        if code[2:] == "0000":
            name = _cell(record.get("一级行业名称"))
            if name is not None:
                level1[code] = name
        elif code[4:] == "00":
            name = _cell(record.get("二级行业名称"))
            if name is not None:
                level2[code] = name
        else:
            name = _cell(record.get("三级行业名称"))
            if name is not None:
                level3[code] = name
    if not (level1 and level2 and level3):
        raise ValueError(f"{path} 未解析出完整的申万 2021 分类")
    logger.info("申万 2021 分类: 一级 %d / 二级 %d / 三级 %d",
                len(level1), len(level2), len(level3))
    return SwTaxonomy("sw2021", level1, level2, level3)


def read_sw2014(path: Path) -> SwTaxonomy:
    """读取申万 2014 版三级分类 JSON（嵌套 children 结构）。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    level1: dict[str, str] = {}
    level2: dict[str, str] = {}
    level3: dict[str, str] = {}

    def walk(nodes: list, level: int) -> None:
        for node in nodes:
            code = _code6(node.get("code"))
            name = _cell(node.get("name"))
            if code is not None and name is not None:
                {1: level1, 2: level2, 3: level3}[level][code] = name
            walk(node.get("children") or [], level + 1)

    walk(data, 1)
    if not (level1 and level2 and level3):
        raise ValueError(f"{path} 未解析出完整的申万 2014 分类")
    logger.info("申万 2014 分类: 一级 %d / 二级 %d / 三级 %d",
                len(level1), len(level2), len(level3))
    return SwTaxonomy("sw2014", level1, level2, level3)


class SwPitBuilder:
    """用申万官方分类与个股变动历史构建 PIT 日频行业面板。

    数据来源：
      - ``SwClassCode_2021.xls``：2021 版一至三级行业代码与名称；
      - ``StockClassifyUse_stock.xls``：个股行业代码的生效日期（PIT），
        计入日期可回溯到 1990；
      - 申万 2014 版分类 JSON：2014-02-21 至 2021-07-29 的代码名称。

    面板只使用 ``时间 <= t`` 已生效的行业代码（``ASOF JOIN``），并按日期
    选择分类版本：2021-07-30 起优先 2021 版，2014-02-21 至 2021-07-29 优先
    2014 版，更早使用旧版代码名称（2014 版直接命中的沿用其名称，否则用
    2014-02-21 切换映射推断）。输出为
    ``date, stock_code, sw_lvl1_code, sw_lvl1, sw_lvl2_code, sw_lvl2,
    sw_lvl3_code, sw_lvl3, taxonomy``。
    """

    def __init__(self, out: Path = SW_INDUSTRY, db_path: Path = DEFAULT_DB,
                 start: Date = SW_PIT_START, end: Date | None = None,
                 raw_dir: Path | None = None, refresh: bool = False,
                 sw2021_path: Path | None = None,
                 stock_path: Path | None = None,
                 sw2014_path: Path | None = None,
                 incremental: bool = False, timeout: float = 60.0):
        self.out = Path(out)
        self.db_path = Path(db_path)
        self.start = start
        self.end = end
        self.raw_dir = Path(raw_dir) if raw_dir else self.out.parent / "sw_raw"
        self.refresh = refresh
        self.incremental = incremental
        self.timeout = timeout
        self.sw2021_path = Path(sw2021_path) if sw2021_path else None
        self.stock_path = Path(stock_path) if stock_path else None
        self.sw2014_path = Path(sw2014_path) if sw2014_path else None

    def _ensure_inputs(self) -> tuple[Path, Path, Path]:
        """返回 (2021 代码表, 个股变动历史, 2014 分类 JSON) 的本地路径。"""
        if self.sw2021_path is not None:
            sw2021 = self.sw2021_path
        else:
            sw2021 = _download(SW2021_URL, self.raw_dir / "SwClassCode_2021.xls",
                               refresh=self.refresh, timeout=self.timeout)
        if self.stock_path is not None:
            stock = self.stock_path
        else:
            stock = _download(SW_STOCK_URL,
                              self.raw_dir / "StockClassifyUse_stock.xls",
                              refresh=self.refresh, timeout=self.timeout)
        if self.sw2014_path is not None:
            sw2014 = self.sw2014_path
        else:
            sw2014 = _download(SW2014_URL, self.raw_dir / "sw2014.json",
                               refresh=self.refresh, timeout=self.timeout)
        for path in (sw2021, stock, sw2014):
            if not Path(path).exists():
                raise FileNotFoundError(path)
        return Path(sw2021), Path(stock), Path(sw2014)

    @staticmethod
    def _legacy_names(frame, taxonomy14: SwTaxonomy) -> dict[str, tuple]:
        """为旧版（2014 前）代码推断名称：代码级映射 + 层级前缀投票。

        代码级：2014-02-21 成批切换的旧代码 → 新代码映射，多数投票取新代码
        的 2014 名称；2014 版直接命中的旧代码沿用其名称。剩余代码再按旧版
        一级/二级前缀（前 2/4 位）对已知样本的一级/二级名称投票，三级留空。
        名称仅作展示，市场中性化与回测用的是代码本身。
        """
        from collections import Counter

        known: dict[str, tuple] = {}
        for code in frame["industry_code"].unique():
            name = taxonomy14.lookup(code)
            if name[2] is not None:
                known[code] = name

        cut = SW2014_START
        before = (frame[frame["start_date"] < cut]
                  .sort_values(["code6", "start_date"])
                  .groupby("code6").tail(1))
        on = frame[frame["start_date"] == cut]
        pairs = before[["code6", "industry_code"]].merge(
            on[["code6", "industry_code"]], on="code6",
            suffixes=("_old", "_new"))
        votes: dict[str, Counter] = {}
        for old, new in zip(pairs["industry_code_old"],
                            pairs["industry_code_new"]):
            name = taxonomy14.lookup(new)
            if name[2] is not None:
                votes.setdefault(old, Counter())[name] += 1
        for old, counter in votes.items():
            known.setdefault(old, counter.most_common(1)[0][0])

        l1_votes: dict[str, Counter] = {}
        l2_votes: dict[str, Counter] = {}
        for code, (l1, l2, _) in known.items():
            if l1 is not None:
                l1_votes.setdefault(code[:2], Counter())[l1] += 1
            if l2 is not None:
                l2_votes.setdefault(code[:4], Counter())[l2] += 1
        l1_top = {p: c.most_common(1)[0][0] for p, c in l1_votes.items()}
        l2_top = {p: c.most_common(1)[0][0] for p, c in l2_votes.items()}

        result = dict(known)
        for code in frame["industry_code"].unique():
            if code in result:
                continue
            v1, v2 = l1_top.get(code[:2]), l2_top.get(code[:4])
            if v1 is not None or v2 is not None:
                result[code] = (v1, v2, None)
        logger.info("旧版代码名称: 代码级 %d / 前缀级 %d / 切换对 %d",
                    len(known), len(result) - len(known), len(pairs))
        return result

    def _load_events(self, taxonomy21: SwTaxonomy,
                     taxonomy14: SwTaxonomy) -> pl.DataFrame:
        """把个股行业变动历史展开成 ASOF JOIN 用的事件表。"""
        import pandas as pd

        frame = pd.read_excel(self.stock_path, dtype=str)
        frame.columns = [str(c).strip() for c in frame.columns]
        required = {"股票代码", "计入日期", "行业代码", "更新日期"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{self.stock_path} 缺少列: {sorted(missing)}")

        frame["code6"] = frame["股票代码"].map(_code6)
        frame["start_date"] = pd.to_datetime(frame["计入日期"],
                                             errors="coerce").dt.date
        frame["industry_code"] = frame["行业代码"].map(_code6)
        frame["updated_at"] = pd.to_datetime(frame["更新日期"],
                                             errors="coerce")
        frame = frame.dropna(subset=["code6", "start_date", "industry_code"])
        frame = frame.sort_values(["code6", "start_date", "updated_at"],
                                  na_position="first")
        frame = frame.drop_duplicates(["code6", "start_date"], keep="last")
        # 用完整事件表算旧版名称映射（2014 切换事件可能晚于试算的 end）
        legacy = self._legacy_names(frame, taxonomy14)
        if self.end is not None:
            frame = frame[frame["start_date"] <= self.end]

        rows: list[dict] = []
        for record in frame.to_dict("records"):
            code3 = record["industry_code"]
            code1 = code3[:2] + "0000"
            code2 = code3[:4] + "00"
            n14 = taxonomy14.lookup(code3)
            n21 = taxonomy21.lookup(code3)
            # 2014 前的旧版代码：2014 版直接命中的沿用其名称，否则用
            # 2014-02-21 切换映射推断；仍无名称的保留代码、名称留空
            n_old = n14 if n14[2] is not None else legacy.get(code3)
            if n14[2] is None and n21[2] is None and n_old is None:
                continue
            rows.append({
                "code6": record["code6"],
                "start_date": record["start_date"],
                "sw_lvl1_code": code1,
                "sw_lvl2_code": code2,
                "sw_lvl3_code": code3,
                "sw_lvl1_old": n_old[0] if n_old else None,
                "sw_lvl2_old": n_old[1] if n_old else None,
                "sw_lvl3_old": n_old[2] if n_old else None,
                "sw_lvl1_14": n14[0], "sw_lvl2_14": n14[1],
                "sw_lvl3_14": n14[2],
                "sw_lvl1_21": n21[0], "sw_lvl2_21": n21[1],
                "sw_lvl3_21": n21[2],
            })
        if not rows:
            raise RuntimeError("个股行业变动历史为空，无法构建 PIT 面板")
        events = pl.DataFrame(rows).sort(["code6", "start_date"])
        logger.info("行业事件 %d 条 / 股票 %d 只 / 日期 %s ~ %s",
                    events.height, events["code6"].n_unique(),
                    events["start_date"].min(), events["start_date"].max())
        return events

    def _copy_sql(self, start: Date, end: Date, dest: Path) -> str:
        """生成 DuckDB COPY SQL：stock_daily × ASOF 行业事件。"""
        switch = SW_SWITCH.isoformat()
        switch14 = SW2014_START.isoformat()
        switch11 = SW2011_START.isoformat()
        use21 = (
            f"(s.date >= DATE '{switch}' AND e.sw_lvl3_21 IS NOT NULL) "
            f"OR (s.date < DATE '{switch}' AND e.sw_lvl3_14 IS NULL "
            "AND e.sw_lvl3_21 IS NOT NULL)"
        )
        use_old = f"(s.date < DATE '{switch14}' AND e.sw_lvl1_old IS NOT NULL)"
        columns = ", ".join(SW_COLUMNS)
        path = str(dest).replace("'", "''")
        return f"""
        COPY (
            WITH s AS (
                SELECT stock_code, CAST(date AS DATE) AS date,
                       substr(stock_code, 1, 6) AS code6
                FROM stock_daily
                WHERE date BETWEEN DATE '{start.isoformat()}'
                              AND DATE '{end.isoformat()}'
            ), j AS (
                SELECT
                    s.stock_code, s.date,
                    e.sw_lvl1_code, e.sw_lvl2_code, e.sw_lvl3_code,
                    CASE WHEN ({use21}) THEN e.sw_lvl1_21
                         WHEN ({use_old}) THEN e.sw_lvl1_old
                         ELSE e.sw_lvl1_14 END AS sw_lvl1,
                    CASE WHEN ({use21}) THEN e.sw_lvl2_21
                         WHEN ({use_old}) THEN e.sw_lvl2_old
                         ELSE e.sw_lvl2_14 END AS sw_lvl2,
                    CASE WHEN ({use21}) THEN e.sw_lvl3_21
                         WHEN ({use_old}) THEN e.sw_lvl3_old
                         ELSE e.sw_lvl3_14 END AS sw_lvl3,
                    CASE WHEN e.sw_lvl3_code IS NULL THEN NULL
                         WHEN s.date < DATE '{switch11}' THEN 'sw2003'
                         WHEN s.date < DATE '{switch14}' THEN 'sw2011'
                         WHEN ({use21}) THEN 'sw2021'
                         ELSE 'sw2014' END AS taxonomy
                FROM s
                ASOF LEFT JOIN sw_events e
                  ON s.code6 = e.code6 AND s.date >= e.start_date
            )
            SELECT {columns}
            FROM j
            ORDER BY date, stock_code
        ) TO '{path}' (FORMAT PARQUET, COMPRESSION ZSTD,
                       ROW_GROUP_SIZE 1000000)
        """

    def _build_range(self, con: duckdb.DuckDBPyConnection, start: Date,
                     end: Date, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        if tmp.exists():
            tmp.unlink()
        con.execute(self._copy_sql(start, end, tmp))
        os.replace(tmp, dest)

    def _merge_incremental(self, old: Path, new: Path,
                           new_start: Date) -> Path:
        """把新日期段追加到旧面板；重写一整个 parquet 以保证行组顺序。"""
        tmp = self.out.with_name(self.out.name + ".merge.tmp")
        if tmp.exists():
            tmp.unlink()
        cols = ", ".join(SW_COLUMNS)
        old_q = str(old).replace("'", "''")
        new_q = str(new).replace("'", "''")
        tmp_q = str(tmp).replace("'", "''")
        con = duckdb.connect()
        try:
            con.execute(f"""
                COPY (
                    SELECT {cols} FROM read_parquet('{old_q}')
                    WHERE date < DATE '{new_start.isoformat()}'
                    UNION ALL
                    SELECT {cols} FROM read_parquet('{new_q}')
                ) TO '{tmp_q}' (FORMAT PARQUET, COMPRESSION ZSTD,
                                ROW_GROUP_SIZE 1000000)
            """)
        finally:
            con.close()
        return tmp

    def _validate(self, path: Path) -> None:
        con = duckdb.connect()
        try:
            total, covered, stocks, days, dmin, dmax = con.execute(
                "SELECT COUNT(*), COUNT(sw_lvl2_code), COUNT(DISTINCT stock_code), "
                "COUNT(DISTINCT date), MIN(date), MAX(date) "
                "FROM read_parquet(?)", [str(path)]).fetchone()
            stale, recent_null = con.execute(
                "SELECT COUNT(*) FILTER (WHERE taxonomy = 'sw2014'), "
                "COUNT(*) FILTER (WHERE sw_lvl2_code IS NULL) "
                f"FROM read_parquet(?) WHERE date >= DATE '{SW_SWITCH.isoformat()}'",
                [str(path)]).fetchone()
        finally:
            con.close()
        if total == 0:
            raise RuntimeError("PIT 行业面板为空")
        logger.info("PIT 行业面板: %d 行 / %d 只股票 / %d 个交易日 / %s ~ %s",
                    total, stocks, days, dmin, dmax)
        logger.info("行业覆盖 %.2f%%（%d/%d），%s 后 2014 名称 %d 行 / 行业为空 %d 行",
                    covered / total * 100, covered, total, SW_SWITCH,
                    stale, recent_null)

    def run(self) -> int:
        sw2021_path, stock_path, sw2014_path = self._ensure_inputs()
        self.stock_path = stock_path
        taxonomy21 = read_sw2021(sw2021_path)
        taxonomy14 = read_sw2014(sw2014_path)
        events = self._load_events(taxonomy21, taxonomy14)

        con = duckdb.connect(str(self.db_path), read_only=True)
        try:
            _, db_max = con.execute(
                "SELECT MIN(date), MAX(date) FROM stock_daily").fetchone()
            con.register("sw_events", events)
            start = max(self.start, SW_PIT_START)
            if start != self.start:
                logger.warning("申万 PIT 分类从 %s 起可用，起始日向前收敛",
                               SW_PIT_START)
            end = self.end or db_max
            end = min(end, db_max)
            if start > end:
                logger.warning("起始日 %s 晚于结束日 %s，跳过", start, end)
                return 0
            old_max = None
            if self.incremental and self.out.exists():
                old_con = duckdb.connect()
                try:
                    old_max = old_con.execute(
                        "SELECT MAX(date) FROM read_parquet(?)",
                        [str(self.out)]).fetchone()[0]
                finally:
                    old_con.close()
            if old_max is not None and old_max >= start:
                new_start = max(start, old_max)
                tmp_new = self.out.with_name(self.out.name + ".new.tmp")
                self._build_range(con, new_start, end, tmp_new)
                merged = self._merge_incremental(self.out, tmp_new, new_start)
                os.replace(merged, self.out)
                tmp_new.unlink(missing_ok=True)
                logger.info("增量更新: %s ~ %s", new_start, end)
            else:
                self._build_range(con, start, end, self.out)
                logger.info("全量构建: %s ~ %s", start, end)
        finally:
            con.close()

        self._validate(self.out)
        return 0


def load_sw_industry(path: Path = SW_INDUSTRY, start=None, end=None,
                     columns: list[str] | None = None) -> pl.DataFrame:
    """读取 PIT 申万行业面板，可按日期过滤/选列。

    ``start`` / ``end`` 支持 ``date``、``datetime`` 或 ISO 字符串；返回列默认
    为 ``date, stock_code, sw_lvl1_code, sw_lvl1, sw_lvl2_code, sw_lvl2,
    sw_lvl3_code, sw_lvl3, taxonomy``。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PIT 行业面板不存在: {path}")

    lf = pl.scan_parquet(path)
    start, end = to_date(start), to_date(end)
    if start is not None:
        lf = lf.filter(pl.col("date") >= start)
    if end is not None:
        lf = lf.filter(pl.col("date") <= end)
    if columns is not None:
        lf = lf.select(columns)
    return lf.collect()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="申万 PIT 行业面板构建")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sw-pit", help="构建申万 PIT 日频行业面板")
    p.add_argument("--out", type=Path, default=SW_INDUSTRY,
                   help="输出 parquet（默认 conf.json 的 sw_industry_panel）")
    p.add_argument("--db-path", type=Path, default=DEFAULT_DB,
                   help="行情库，用于生成逐日股票网格")
    p.add_argument("--start", type=Date.fromisoformat, default=SW_PIT_START,
                   help="起始日期（默认 1990-01-01，个股归属事件起点）")
    p.add_argument("--end", type=Date.fromisoformat, default=None,
                   help="结束日期（默认行情库最后一天）")
    p.add_argument("--raw-dir", type=Path, default=None,
                   help="原始文件缓存目录（默认输出目录下 sw_raw）")
    p.add_argument("--refresh", action="store_true",
                   help="强制重新下载申万原始文件")
    p.add_argument("--incremental", action="store_true",
                   help="只追加存量最后日期之后的数据")
    p.add_argument("--sw2021", type=Path, default=None,
                   help="本地 SwClassCode_2021.xls")
    p.add_argument("--stock-history", type=Path, default=None,
                   help="本地 StockClassifyUse_stock.xls")
    p.add_argument("--sw2014", type=Path, default=None,
                   help="本地申万 2014 分类 JSON")
    p.add_argument("--timeout", type=float, default=60.0,
                   help="单次下载超时秒数")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)
    if args.command == "sw-pit":
        builder = SwPitBuilder(
            out=args.out, db_path=args.db_path, start=args.start, end=args.end,
            raw_dir=args.raw_dir, refresh=args.refresh,
            sw2021_path=args.sw2021, stock_path=args.stock_history,
            sw2014_path=args.sw2014, incremental=args.incremental,
            timeout=args.timeout,
        )
        return builder.run()
    return 1


if __name__ == "__main__":
    sys.exit(main())
