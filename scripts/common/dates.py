"""日期解析工具：把 datetime / ISO 字符串统一成 date。"""
from __future__ import annotations

import datetime as dt


def to_date(value) -> dt.date | None:
    """``datetime`` / ``date`` / ISO 字符串 → ``date``；``None`` 或无法解析时返回 ``None``。"""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    try:
        return dt.date.fromisoformat(str(value)[:10])
    except ValueError:
        return None
