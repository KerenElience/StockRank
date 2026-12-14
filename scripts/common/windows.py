"""窗口与周期常量：训练/验证区间、标签周期与年化交易日数。"""
from __future__ import annotations

import datetime as dt

HOLD_DAYS = (3, 5, 10, 15, 20)
TRADING_DAYS = 252

TRAIN_EFF = (dt.date(2016, 1, 1), dt.date(2022, 12, 4))
VAL_EFF = (dt.date(2023, 1, 20), dt.date(2024, 12, 31))
