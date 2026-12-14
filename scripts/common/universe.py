"""主板股票池定义：数据构建、标签、回测与风险模型共用同一前缀口径。"""
from __future__ import annotations

MAINBOARD_PREFIX = ("600", "601", "603", "605", "000", "001", "002", "003")

# 最小上市自然日数（约 120 个交易日）：剔除新股炒作期，避免极端自由流通市值
# 扭曲截面中性化的 OLS 斜率，也避免次新股以缺失特征进入模型与组合。
MIN_LISTED_DAYS = 180


def mainboard_sql(column: str = "stock_code") -> str:
    """生成 DuckDB 的主板前缀过滤条件。"""
    prefixes = ", ".join(f"'{p}'" for p in MAINBOARD_PREFIX)
    return f"substr({column}, 1, 3) IN ({prefixes})"


def first_seen_join(alias: str = "fs", column: str = "stock_code") -> str:
    """生成上市首日 LEFT JOIN 片段：``alias.first_seen`` 为每只主板股票最早交易日。"""
    return (f"LEFT JOIN (SELECT stock_code, min(date) AS first_seen"
            f" FROM stock_daily WHERE {mainboard_sql()} GROUP BY stock_code)"
            f" {alias} ON {alias}.stock_code = {column}")


def listed_days_expr(date_column: str = "date", alias: str = "fs") -> str:
    """生成上市自然日数表达式。

    数据库首日（1990-12-19）即有行情的老股按极大值处理：当前全量库只有 3 只
    股票落在该分支，属于防御性口径——若未来裁掉早期数据，窗口内所有老股的
    ``first_seen`` 都会等于库首日，不能被误判为新股。
    """
    return (f"CASE WHEN {alias}.first_seen = (SELECT min(date) FROM stock_daily)"
            f" THEN 999999"
            f" ELSE DATE_DIFF('day', {alias}.first_seen, {date_column}) END")
