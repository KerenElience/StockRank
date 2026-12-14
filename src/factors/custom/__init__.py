"""自定义因子：估值、股本结构、股息、复权、流动性、市场状态、基本面质量。

各因子在类别模块底部自注册到 ``FUND79_REGISTRY``；导入本包会依次
导入所有类别模块并触发注册。
"""

from src.factors.registry import FUND79_REGISTRY as REGISTRY

# Importing each category module triggers its self-registration.
from . import (
    valuation,  # noqa: F401
    share_structure,  # noqa: F401
    dividend,  # noqa: F401
    adjust,  # noqa: F401
    liquidity,  # noqa: F401
    market_state,  # noqa: F401
    fundamental,  # noqa: F401
)

__all__ = ["REGISTRY"]
