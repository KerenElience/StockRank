#!/usr/bin/env python3
"""行业数据构建：tdx 映射、同花顺申万行业爬取、退市股行业回填。

子命令：
  tdx-map        构建「付费源行业名 → 通达信 T 代码」映射表
  fetch-listed   按 tdx 二级分层抽样爬取存续股申万行业，写入 ths_listed_industry
  fetch-delisted 爬取无历史行业的退市股申万行业，写入 delisted_industry
  apply          用个股最后一天非空行业回填缺失行；无历史行业时用爬取结果映射

用法：
  e:/code/venv/Scripts/python.exe scripts/data/industry.py tdx-map
  e:/code/venv/Scripts/python.exe scripts/data/industry.py fetch-listed
  e:/code/venv/Scripts/python.exe scripts/data/industry.py fetch-delisted
  e:/code/venv/Scripts/python.exe scripts/data/industry.py apply
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import duckdb
import polars as pl
import requests

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DB = ROOT / "data/ohlcv_origin.duckdb"
DEFAULT_MAP = ROOT / "data/tdx_industry_map.parquet"

L1_NAME = {
    "T01": "能源", "T02": "材料", "T03": "农业食品", "T04": "消费医药",
    "T05": "商贸零售", "T06": "传媒休闲", "T07": "工业制造", "T08": "公用事业",
    "T09": "交通运输", "T10": "金融", "T11": "房地产建筑", "T12": "信息技术",
    "T13": "综合",
}

L2_NAME = {
    "T0101": "煤炭", "T0102": "电力", "T0103": "石油石化",
    "T0201": "钢铁", "T0202": "有色金属", "T0203": "化纤",
    "T0204": "基础化工", "T0206": "建筑材料", "T0207": "造纸", "T0208": "矿物制品",
    "T0301": "日用化工", "T0302": "农林牧渔", "T0303": "纺织服饰",
    "T0304": "食品", "T0305": "酒类",
    "T0401": "家用电器", "T0402": "汽车", "T0403": "医疗器械",
    "T0404": "轻工家居", "T0405": "医药制造",
    "T0501": "商贸零售", "T0502": "商贸代理",
    "T0601": "传媒", "T0602": "广告包装", "T0603": "文教休闲",
    "T0604": "酒店餐饮", "T0605": "旅游",
    "T0701": "航空航天", "T0702": "船舶", "T0703": "运输设备",
    "T0704": "通用机械", "T0705": "专用机械", "T0706": "电气设备",
    "T0707": "工程机械", "T0708": "仪器仪表",
    "T0801": "电信运营", "T0802": "公共交通", "T0803": "水务",
    "T0804": "供气供热", "T0805": "环境保护",
    "T0901": "运输", "T0902": "物流", "T0903": "交通设施",
    "T1001": "银行", "T1002": "证券", "T1003": "保险", "T1004": "多元金融",
    "T1101": "建筑装饰", "T1102": "房地产",
    "T1201": "IT设备", "T1202": "通信设备", "T1203": "半导体",
    "T1204": "元器件", "T1205": "软件服务", "T1206": "互联网",
    "T1301": "综合",
}

SW_OLD2NEW = {
    "黑色金属": "钢铁",
    "化工": "基础化工",
    "商业贸易": "商贸零售",
    "交运设备": "汽车",
    "金融服务": "非银金融",
    "信息设备": "电子",
    "信息服务": "计算机",
}

SW_L2_ALIAS = {
    "公路铁路运输": "铁路公路",
    "港口航运": "航运港口",
    "机场航运": "航空机场",
    "基础化学": "化学原料",
}

TDX_COLS = ("tdx_leaf", "tdx_lvl2", "tdx_lvl1")
INDUSTRY_COLS = ("leaf_industry", "industry_lvl2", "industry_lvl1")

URL = "http://basic.10jqka.com.cn/{code}/company.html"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
PATTERN = re.compile(r"所属申万行业：</strong><span>([^<]*)</span>")
SPLIT = re.compile(r"\s*[—–]\s*")

LISTED_TABLE = "ths_listed_industry"
DELISTED_TABLE = "delisted_industry"
LISTED_COLUMNS = ("stock_code", "sw_lvl1", "sw_lvl2", "sw_raw", "tdx_lvl2", "status")
DELISTED_COLUMNS = ("stock_code", "name", "sw_lvl1", "sw_lvl2", "sw_raw", "status")
LISTED_DDL = f"""
CREATE TABLE IF NOT EXISTS {LISTED_TABLE} (
    stock_code VARCHAR PRIMARY KEY,
    sw_lvl1    VARCHAR,
    sw_lvl2    VARCHAR,
    sw_raw     VARCHAR,
    tdx_lvl2   VARCHAR,
    status     VARCHAR,
    fetched_at TIMESTAMP
)
"""
DELISTED_DDL = f"""
CREATE TABLE IF NOT EXISTS {DELISTED_TABLE} (
    stock_code VARCHAR PRIMARY KEY,
    name       VARCHAR,
    sw_lvl1    VARCHAR,
    sw_lvl2    VARCHAR,
    sw_raw     VARCHAR,
    status     VARCHAR,
    fetched_at TIMESTAMP
)
"""

logger = logging.getLogger("industry")


def latest_sample() -> Path:
    """返回 data/dayk_work 下最新的付费源截面 CSV。"""
    files = sorted((ROOT / "data/dayk_work").glob("*/*.csv"))
    if not files:
        raise FileNotFoundError("data/dayk_work 下无 CSV")
    return files[-1]


def read_sample(path: Path) -> pl.DataFrame:
    """读取截面 CSV 的代码与行业列。"""
    return pl.read_csv(path, encoding="utf-8-sig", columns=["代码", "行业"])


def norm_l1(col: str) -> pl.Expr:
    """申万一级旧名归一。"""
    return pl.col(col).replace_strict(SW_OLD2NEW, default=pl.col(col))


def norm_l2(col: str) -> pl.Expr:
    """申万二级别名与 Ⅱ/Ⅲ 后缀归一。"""
    return (pl.col(col).replace_strict(SW_L2_ALIAS, default=pl.col(col))
            .str.replace_all("Ⅱ", "").str.replace_all("Ⅲ", "").str.strip_chars())


def parse_sw(raw: str) -> tuple[str | None, str | None]:
    """把「申万一级—申万二级」文本拆成两级名称。"""
    raw = raw.strip()
    if not raw or raw in ("--", "-", "—"):
        return None, None
    parts = SPLIT.split(raw)
    return parts[0], parts[1] if len(parts) > 1 else None


def top_mapping(df: pl.DataFrame, key: str) -> pl.DataFrame:
    """按 key 取出现次数最多的 tdx 三元组。"""
    return (df.group_by([key] + list(TDX_COLS)).len()
              .sort("len", descending=True)
              .group_by(key, maintain_order=True)
              .first()
              .drop("len"))


class TdxIndustryMapBuilder:
    """构建付费源行业名到通达信 T 代码层级的映射表。"""

    def __init__(self, sample: Path, out: Path):
        self.sample = Path(sample)
        self.out = Path(out)

    async def fetch_codes(self) -> dict:
        """从 pytdxdata 拉取 code6 → tdx 行业代码。"""
        import pytdxdata

        td = pytdxdata.TdxData(timeout=5.0)
        await td.start()
        try:
            return await td.get_industry_map()
        finally:
            await td.close()

    def build(self) -> pl.DataFrame:
        """按成分股桥梁生成映射表并写入 parquet。"""
        mapping = asyncio.run(self.fetch_codes())
        if not mapping:
            raise RuntimeError("pytdxdata 返回空行业映射")
        tdx = pl.DataFrame([{"code6": k, "tdx_code": v.tdx_industry}
                            for k, v in mapping.items()])
        logger.info("tdxhy.cfg: %d 只股票 / %d 个 T 代码",
                    tdx.height, tdx["tdx_code"].n_unique())

        day = read_sample(self.sample).with_columns(
            pl.col("代码").str.slice(0, 6).alias("code6"))
        mg = (day.join(tdx, on="code6", how="left")
                 .filter(pl.col("tdx_code").is_not_null())
                 .filter(pl.col("tdx_code") != ""))
        logger.info("付费源 %d 只中匹配到 %d 只", day.height, mg.height)

        ct = mg.group_by(["行业", "tdx_code"]).len()
        top = (ct.sort(["行业", "len"], descending=[False, True])
                 .group_by("行业", maintain_order=True)
                 .agg(pl.col("tdx_code").first().alias("tdx_code"),
                      pl.col("len").first().alias("match_n")))
        industry_n = ct.group_by("行业").agg(
            pl.col("len").sum().alias("industry_n"))
        out = (top.join(industry_n, on="行业")
                  .with_columns(
                      (pl.col("match_n") / pl.col("industry_n") * 100).round(1)
                      .alias("purity%"),
                      pl.col("tdx_code").str.slice(0, 5).alias("lvl2"),
                      pl.col("tdx_code").str.slice(0, 3).alias("lvl1"))
                  .with_columns(
                      pl.col("lvl2").replace(L2_NAME).alias("lvl2_name"),
                      pl.col("lvl1").replace(L1_NAME).alias("lvl1_name"))
                  .rename({"行业": "industry_name"})
                  .select(["industry_name", "tdx_code", "lvl2", "lvl2_name",
                           "lvl1", "lvl1_name", "match_n", "industry_n",
                           "purity%"])
                  .sort("tdx_code"))
        return out

    def run(self) -> int:
        """写映射表并输出覆盖与纯度告警。"""
        out = self.build()
        miss = sorted(set(out["lvl1"].drop_nulls().to_list()) - set(L1_NAME))
        miss += sorted(set(out["lvl2"].drop_nulls().to_list()) - set(L2_NAME))
        if miss:
            logger.warning("映射表未覆盖的层级代码: %s", miss)
        low = out.filter(pl.col("purity%") < 95)
        if low.height:
            logger.warning("纯度 < 95%% 的行业 %d 条: %s",
                           low.height, low["industry_name"].to_list())
        self.out.parent.mkdir(parents=True, exist_ok=True)
        out.write_parquet(self.out)
        logger.info("已保存 %s：%d 个叶子行业 / %d 个二级 / %d 个一级",
                    self.out, out.height, out["lvl2"].n_unique(),
                    out["lvl1"].n_unique())
        return 0


def fetch_sw(code: str, sleep: float, timeout: float) -> tuple[str | None, str | None, str | None, str]:
    """抓取单只股票的同花顺申万行业文本。"""
    code6 = code.split(".")[0]
    last_err = "unknown"
    for _ in range(2):
        try:
            r = requests.get(URL.format(code=code6), headers=HEADERS, timeout=timeout)
            r.encoding = "gbk"
            m = PATTERN.search(r.text)
            raw = m.group(1).strip() if m else ""
            if raw and raw not in ("--", "-", "—"):
                lvl1, lvl2 = parse_sw(raw)
                return lvl1, lvl2, raw, "ok"
            last_err = "页面无申万行业字段"
            break
        except Exception as e:  # noqa: BLE001 单只失败重试一次
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(2.0)
        finally:
            time.sleep(sleep)
    return None, None, None, f"miss: {last_err}"


class IndustryFetcher:
    """同花顺行业爬取的公共流程：目标、线程池、批量写库。"""

    table = ""
    ddl = ""
    columns: tuple[str, ...] = ()

    def __init__(self, db_path: Path, workers: int = 3, sleep: float = 1.0,
                 timeout: float = 15.0):
        self.db_path = Path(db_path)
        self.workers = workers
        self.sleep = sleep
        self.timeout = timeout
        self.con: duckdb.DuckDBPyConnection | None = None

    def connect(self) -> None:
        if self.con is None:
            self.con = duckdb.connect(str(self.db_path))
            self.con.execute(self.ddl)

    def close(self) -> None:
        if self.con is not None:
            self.con.close()
            self.con = None

    def load_targets(self, limit: int = 0) -> list[tuple]:
        raise NotImplementedError

    def make_row(self, task: tuple, lvl1: str | None, lvl2: str | None,
                 raw: str | None, status: str) -> dict:
        raise NotImplementedError

    def fetch_one(self, task: tuple) -> dict:
        lvl1, lvl2, raw, status = fetch_sw(task[0], self.sleep, self.timeout)
        return self.make_row(task, lvl1, lvl2, raw, status)

    def save(self, rows: list[dict]) -> int:
        if not rows:
            return 0
        df = (pl.DataFrame(rows)
              .with_columns(pl.lit(datetime.now()).alias("fetched_at"))
              .select(list(self.columns) + ["fetched_at"]))
        self.con.register("tmp_industry", df)
        cols = ", ".join(df.columns)
        self.con.execute(
            f"INSERT OR REPLACE INTO {self.table} ({cols}) SELECT {cols} FROM tmp_industry")
        self.con.unregister("tmp_industry")
        return df.height

    def run(self, limit: int = 0) -> int:
        """爬取目标并批量写库。"""
        self.connect()
        targets = self.load_targets(limit)
        if not targets:
            logger.info("没有待处理的目标")
            self.close()
            return 0
        logger.info("待爬取 %d 只 | workers=%d | 间隔=%.1fs | 库=%s",
                    len(targets), self.workers, self.sleep, self.db_path)

        buf: list[dict] = []
        ok = 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futures = [ex.submit(self.fetch_one, t) for t in targets]
            for i, fut in enumerate(as_completed(futures), 1):
                r = fut.result()
                buf.append(r)
                ok += r["status"] == "ok"
                if len(buf) >= 50:
                    self.save(buf)
                    buf.clear()
                if i % 100 == 0 or i == len(targets):
                    logger.info("进度 %d/%d | 命中 %d | 已用 %.1f 分",
                                i, len(targets), ok, (time.time() - t0) / 60)
        if buf:
            self.save(buf)
        logger.info("完成: %d/%d 命中", ok, len(targets))
        self.close()
        return 0


class ListedIndustryFetcher(IndustryFetcher):
    """按 tdx 二级分层抽样爬取存续股申万行业。"""

    table = LISTED_TABLE
    ddl = LISTED_DDL
    columns = LISTED_COLUMNS

    def __init__(self, db_path: Path, sample: Path, tdx_map: Path,
                 per_group: int = 10, workers: int = 3, sleep: float = 1.0,
                 timeout: float = 15.0):
        super().__init__(db_path, workers, sleep, timeout)
        self.sample = Path(sample)
        self.tdx_map = Path(tdx_map)
        self.per_group = per_group

    def load_targets(self, limit: int = 0) -> list[tuple[str, str]]:
        mp = pl.read_parquet(self.tdx_map).select(["industry_name", "lvl2"])
        day = (read_sample(self.sample)
               .join(mp, left_on="行业", right_on="industry_name", how="left")
               .drop_nulls("lvl2"))
        sample = day.group_by("lvl2", maintain_order=True).head(self.per_group)
        done = {r[0] for r in self.con.execute(
            f"SELECT stock_code FROM {self.table} WHERE status = 'ok'").fetchall()}
        targets = [(r["代码"], r["lvl2"]) for r in sample.iter_rows(named=True)
                   if r["代码"] not in done]
        return targets[:limit] if limit else targets

    def make_row(self, task: tuple[str, str], lvl1: str | None, lvl2: str | None,
                 raw: str | None, status: str) -> dict:
        code, tdx_lvl2 = task
        return {"stock_code": code, "sw_lvl1": lvl1, "sw_lvl2": lvl2,
                "sw_raw": raw, "tdx_lvl2": tdx_lvl2, "status": status}


class DelistedIndustryFetcher(IndustryFetcher):
    """爬取没有历史行业的退市股申万行业。"""

    table = DELISTED_TABLE
    ddl = DELISTED_DDL
    columns = DELISTED_COLUMNS

    def load_targets(self, limit: int = 0) -> list[tuple[str, str | None]]:
        rows = self.con.execute("""
            SELECT stock_code, ANY_VALUE(name)
            FROM stock_daily
            GROUP BY stock_code
            HAVING COUNT(*) FILTER (WHERE leaf_industry IS NOT NULL) = 0
            ORDER BY stock_code
        """).fetchall()
        done = {r[0] for r in self.con.execute(
            f"SELECT stock_code FROM {self.table} WHERE status = 'ok'").fetchall()}
        targets = [(c, n) for c, n in rows if c not in done]
        return targets[:limit] if limit else targets

    def make_row(self, task: tuple[str, str | None], lvl1: str | None,
                 lvl2: str | None, raw: str | None, status: str) -> dict:
        code, name = task
        return {"stock_code": code, "name": name, "sw_lvl1": lvl1,
                "sw_lvl2": lvl2, "sw_raw": raw, "status": status}


class DelistedIndustryApplier:
    """回填 stock_daily 的行业列。

    个股存在非空历史行业时，取最后一天非空值回填所有空值行；完全无历史
    行业的股票再用 delisted_industry 的申万行业映射到 tdx 三元组。
    """

    def __init__(self, db_path: Path, map_path: Path, sample: Path | None):
        self.db_path = Path(db_path)
        self.map_path = Path(map_path)
        self.sample = Path(sample) if sample else None
        self.con: duckdb.DuckDBPyConnection | None = None
        self.map_l2: pl.DataFrame | None = None
        self.map_l1: pl.DataFrame | None = None

    def connect(self) -> None:
        if self.con is None:
            self.con = duckdb.connect(str(self.db_path))

    def close(self) -> None:
        if self.con is not None:
            self.con.close()
            self.con = None

    def table_exists(self, name: str) -> bool:
        return bool(self.con.execute(
            "SELECT COUNT(*) FROM duckdb_tables() WHERE table_name = ?",
            [name]).fetchone()[0])

    def build_bridge(self) -> None:
        """用存续股样本建立申万二级/一级到 tdx 三元组的映射。"""
        if not self.table_exists(LISTED_TABLE) or not self.map_path.exists():
            logger.warning("缺少 %s 或 %s，爬取映射不可用", LISTED_TABLE, self.map_path)
            return
        try:
            sample = self.sample or latest_sample()
        except FileNotFoundError as e:
            logger.warning("%s，爬取映射不可用", e)
            return
        mp = pl.read_parquet(self.map_path).select(
            ["industry_name", "tdx_code", "lvl2", "lvl1"]).rename(
            {"tdx_code": "tdx_leaf", "lvl2": "tdx_lvl2", "lvl1": "tdx_lvl1"})
        day = (read_sample(sample)
               .join(mp, left_on="行业", right_on="industry_name", how="left")
               .drop_nulls("tdx_leaf"))
        listed = self.con.execute(
            f"SELECT stock_code, sw_lvl1, sw_lvl2 FROM {LISTED_TABLE} WHERE status = 'ok'"
        ).pl()
        m = (day.join(listed, left_on="代码", right_on="stock_code", how="inner")
                .with_columns(norm_l1("sw_lvl1").alias("k1"),
                              norm_l2("sw_lvl2").alias("k2")))
        self.map_l2 = top_mapping(m, "k2")
        self.map_l1 = top_mapping(m, "k1")
        logger.info("桥接映射: 申万二级 %d 条 / 申万一级 %d 条（样本 %d 只）",
                    self.map_l2.height, self.map_l1.height, m.height)

    def fill_from_history(self, dry_run: bool = False) -> tuple[int, int]:
        """用每股最后一天非空行业回填空值行，返回 (回填行数, 原空值行数)。"""
        self.con.execute("""
            CREATE OR REPLACE TEMP TABLE _last_industry AS
            SELECT stock_code, leaf_industry, industry_lvl2, industry_lvl1
            FROM (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY stock_code ORDER BY date DESC) AS rn
                FROM stock_daily
                WHERE leaf_industry IS NOT NULL
            )
            WHERE rn = 1
        """)
        null_rows = self.con.execute("""
            SELECT COUNT(*) FROM stock_daily s
            JOIN _last_industry l USING (stock_code)
            WHERE s.leaf_industry IS NULL
        """).fetchone()[0]
        if dry_run or null_rows == 0:
            return 0, int(null_rows)
        self.con.execute("""
            UPDATE stock_daily AS s
            SET leaf_industry = l.leaf_industry,
                industry_lvl2 = l.industry_lvl2,
                industry_lvl1 = l.industry_lvl1,
                updated_at = now()
            FROM _last_industry l
            WHERE s.stock_code = l.stock_code AND s.leaf_industry IS NULL
        """)
        logger.info("历史行业回填 %d 行", null_rows)
        return int(null_rows), int(null_rows)

    def apply_crawled(self, dry_run: bool = False) -> int:
        """用 delisted_industry 的申万行业回填仍为空的行。"""
        if not self.table_exists(DELISTED_TABLE):
            logger.warning("%s 不存在，跳过爬取映射", DELISTED_TABLE)
            return 0
        di = self.con.execute(
            f"SELECT stock_code, name, sw_lvl1, sw_lvl2 FROM {DELISTED_TABLE} WHERE status = 'ok'"
        ).pl()
        if di.is_empty():
            return 0
        if self.map_l2 is None:
            self.build_bridge()
        if self.map_l2 is None:
            return 0
        di = di.with_columns(norm_l1("sw_lvl1").alias("k1"),
                             norm_l2("sw_lvl2").alias("k2"))
        r = di.join(self.map_l2, on="k2", how="left")
        r = r.join(self.map_l1, on="k1", how="left", suffix="_fb")
        result = (r.with_columns(
            pl.coalesce("tdx_leaf", "tdx_leaf_fb").alias("leaf"),
            pl.coalesce("tdx_lvl2", "tdx_lvl2_fb").alias("lvl2"),
            pl.coalesce("tdx_lvl1", "tdx_lvl1_fb").alias("lvl1"))
            .filter(pl.col("leaf").is_not_null())
            .select(["stock_code", "leaf", "lvl2", "lvl1"]))
        if result.is_empty():
            return 0
        self.con.register("tmp_map", result)
        null_rows = self.con.execute("""
            SELECT COUNT(*) FROM stock_daily s
            JOIN tmp_map m USING (stock_code)
            WHERE s.leaf_industry IS NULL
        """).fetchone()[0]
        if dry_run or null_rows == 0:
            self.con.unregister("tmp_map")
            return int(null_rows)
        self.con.execute("""
            UPDATE stock_daily AS s
            SET leaf_industry = m.leaf,
                industry_lvl2 = m.lvl2,
                industry_lvl1 = m.lvl1,
                updated_at = now()
            FROM tmp_map m
            WHERE s.stock_code = m.stock_code AND s.leaf_industry IS NULL
        """)
        self.con.unregister("tmp_map")
        logger.info("爬取映射回填 %d 行", null_rows)
        return int(null_rows)

    def unresolved(self) -> tuple[int, int]:
        """返回仍为空值的股票数与行数。"""
        stocks, rows = self.con.execute("""
            SELECT COUNT(DISTINCT stock_code), COUNT(*)
            FROM stock_daily WHERE leaf_industry IS NULL
        """).fetchone()
        return int(stocks), int(rows)

    def run(self, dry_run: bool = False) -> int:
        """执行历史回填与爬取映射回填。"""
        if dry_run:
            logger.info("dry-run：只统计，不写库")
        self.connect()
        history_rows, null_before = self.fill_from_history(dry_run)
        crawled_rows = self.apply_crawled(dry_run)
        stocks, rows = self.unresolved()
        logger.info("行业回填完成: 历史 %d 行 / 爬取 %d 行 | 原空值 %d 行 | "
                    "仍为空 %d 只 %d 行", history_rows, crawled_rows,
                    null_before, stocks, rows)
        self.close()
        return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="行业映射、同花顺申万行业爬取与退市股回填")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("tdx-map", help="构建付费源行业名到 tdx 层级的映射表")
    p.add_argument("--sample", type=Path, default=None,
                   help="付费源截面 CSV（默认 dayk_work 最新一天）")
    p.add_argument("--out", type=Path, default=DEFAULT_MAP, help="输出 parquet")

    p = sub.add_parser("fetch-listed", help="爬取存续股申万行业样本")
    p.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    p.add_argument("--sample", type=Path, default=None,
                   help="付费源截面 CSV（默认 dayk_work 最新一天）")
    p.add_argument("--tdx-map", type=Path, default=DEFAULT_MAP)
    p.add_argument("--per-group", type=int, default=10, help="每个 tdx 二级抽样上限")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--sleep", type=float, default=1.0)
    p.add_argument("--limit", type=int, default=0, help="只处理前 N 只（试跑）")

    p = sub.add_parser("fetch-delisted", help="爬取无历史行业的退市股")
    p.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--sleep", type=float, default=1.0)
    p.add_argument("--limit", type=int, default=0, help="只处理前 N 只（试跑）")

    p = sub.add_parser("apply", help="回填 stock_daily 行业列")
    p.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    p.add_argument("--map-path", type=Path, default=DEFAULT_MAP)
    p.add_argument("--sample", type=Path, default=None,
                   help="付费源截面 CSV（默认 dayk_work 最新一天）")
    p.add_argument("--dry-run", action="store_true", help="只统计不写库")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)
    if args.command == "tdx-map":
        sample = args.sample or latest_sample()
        return TdxIndustryMapBuilder(sample, args.out).run()
    if args.command == "fetch-listed":
        sample = args.sample or latest_sample()
        fetcher = ListedIndustryFetcher(args.db_path, sample, args.tdx_map,
                                        args.per_group, args.workers, args.sleep)
        return fetcher.run(args.limit)
    if args.command == "fetch-delisted":
        fetcher = DelistedIndustryFetcher(args.db_path, args.workers, args.sleep)
        return fetcher.run(args.limit)
    if args.command == "apply":
        applier = DelistedIndustryApplier(args.db_path, args.map_path, args.sample)
        return applier.run(dry_run=args.dry_run)
    return 1


if __name__ == "__main__":
    sys.exit(main())
