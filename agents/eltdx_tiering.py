"""Score and tier eltdx prediction snapshots for next-session selection."""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import date, datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Mapping, Sequence


TREND_WEIGHT = 25.0
FLOW_WEIGHT = 30.0
SECTOR_WEIGHT = 10.0
QUALITY_WEIGHT = 25.0
MODEL_WEIGHT = 10.0

SUBSTANTIVE_RISK_KEYWORDS = (
    "高负债",
    "现金流风险",
    "低现金流",
    "应收款",
    "最大客户占营收",
    "关联交易",
    "扣非亏损",
    "扣非净利润陡降",
    "存货同比大幅增加",
    "高库存",
    "高预付款",
    "控股股东高质押",
    "股东退出",
    "短期负债",
)
MINOR_RISK_KEYWORDS = (
    "主力资金卖出",
    "股权分散",
    "高管人员偏少",
    "主要高管长期空缺",
    "未入主要指数",
)
INVESTIGATION_KEYWORDS = ("立案", "调查")
DATE_PATTERN = re.compile(r"20\d{2}[-/]?\d{2}[-/]?\d{2}")


class StockMetricsCalculator:
    """Derive technical, fund-flow, theme, and F10 metrics from raw snapshots."""

    def build_assessments(self, snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Build one assessment record per selected stock."""
        assessments: list[dict[str, Any]] = []
        for selected in snapshot["selection"]["selected"]:
            full_code = selected["full_code"]
            stock = snapshot["stocks"][full_code]
            technical = self.calculate_technical(stock.get("bars", []))
            trade_date = technical.pop("trade_date", None)
            flow = self.calculate_money_flow(
                stock.get("bars", []),
                stock.get("money_flow_daily", []),
                stock.get("money_flow_history", []),
            )
            f10 = stock.get("f10", {})
            theme = self.calculate_theme(f10)
            fundamentals = self.calculate_f10(
                f10,
                stock.get("profile", {}),
                trade_date,
            )
            profile = stock.get("profile", {})
            record = {
                "code": selected["code"],
                "full_code": full_code,
                "name": selected["name"],
                "roles": selected.get("roles", []),
                "is_top_model": "top_model" in selected.get("roles", []),
                "is_holding": "holding" in selected.get("roles", []),
                "model_rank": selected["rank"],
                "model_position": selected.get("model_position"),
                "candidate_position": selected.get("candidate_position"),
                "model_score": selected["model_score"],
                "close": float(profile.get("last_price", selected.get("close", 0.0))),
                "pct_chg": float(profile.get("change_pct", selected.get("pct_chg", 0.0))),
                "amount_yi": float(profile.get("amount", 0.0)) / 1e8,
                "turnover_rate": float(profile.get("turnover_rate", 0.0)),
                "float_mv_yi": float(profile.get("circulating_market_value", 0.0)) / 1e8,
                "total_mv_yi": float(profile.get("total_market_value", 0.0)) / 1e8,
                "trade_date": trade_date,
                **technical,
                **flow,
                **theme,
                **fundamentals,
            }
            assessments.append(record)
        return assessments

    def calculate_technical(self, bars: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Calculate moving averages, momentum, RSI, drawdown, and volatility."""
        clean_bars = [bar for bar in bars if bar.get("close") is not None]
        if len(clean_bars) < 65:
            return {
                "trade_date": clean_bars[-1]["time"][:10] if clean_bars else None,
                "ma5": None,
                "ma10": None,
                "ma20": None,
                "ma60": None,
                "ma_count": 0,
            }

        closes = [float(bar["close"]) for bar in clean_bars]
        highs = [float(bar.get("high", bar["close"])) for bar in clean_bars]
        volumes = [float(bar.get("volume_lots", 0.0)) for bar in clean_bars]
        close = closes[-1]
        moving_averages = {
            "ma5": mean(closes[-5:]),
            "ma10": mean(closes[-10:]),
            "ma20": mean(closes[-20:]),
            "ma60": mean(closes[-60:]),
        }
        ma_count = sum(close > value for value in moving_averages.values())
        high20 = max(highs[-20:])
        high60 = max(highs[-60:])
        daily_returns = [
            closes[index] / closes[index - 1] - 1.0
            for index in range(1, len(closes))
            if closes[index - 1] != 0
        ]
        returns20 = daily_returns[-20:]
        vol20 = pstdev(returns20) * math.sqrt(252.0) * 100.0 if len(returns20) > 1 else None
        volume_ratio5_20 = (
            mean(volumes[-5:]) / mean(volumes[-20:])
            if mean(volumes[-20:]) > 0
            else None
        )
        return {
            "trade_date": clean_bars[-1]["time"][:10],
            **moving_averages,
            "ma_count": ma_count,
            "close_vs_ma5_pct": self.percent_change(close, moving_averages["ma5"]),
            "close_vs_ma20_pct": self.percent_change(close, moving_averages["ma20"]),
            "ret5": self.period_return(closes, 5),
            "ret10": self.period_return(closes, 10),
            "ret20": self.period_return(closes, 20),
            "ret60": self.period_return(closes, 60),
            "rsi14": self.rsi14(closes),
            "high20_price": high20,
            "high60_price": high60,
            "high20_drawdown_pct": self.percent_change(close, high20),
            "high60_drawdown_pct": self.percent_change(close, high60),
            "vol20_pct": vol20,
            "volume_ratio5_20": volume_ratio5_20,
        }

    def calculate_money_flow(
        self,
        bars: Sequence[Mapping[str, Any]],
        daily_records: Sequence[Mapping[str, Any]],
        history_rows: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Calculate multi-horizon main-force net-flow ratios."""
        amount_by_date = {
            str(bar.get("time", ""))[:10]: float(bar.get("amount", 0.0))
            for bar in bars
            if bar.get("time")
        }
        history = sorted(
            [
                row
                for row in history_rows
                if str(row.get("N001", "")) in amount_by_date
            ],
            key=lambda row: str(row.get("N001", "")),
            reverse=True,
        )
        daily_latest = (
            max(daily_records, key=lambda row: str(row.get("date", "")))
            if daily_records
            else None
        )
        result: dict[str, Any] = {}
        for horizon in (1, 3, 5, 10, 20, 60):
            window = history[:horizon]
            net_sum = sum(float(row.get("N004", 0.0) or 0.0) for row in window)
            amount_sum = sum(
                amount_by_date.get(str(row.get("N001", "")), 0.0) for row in window
            )
            ratio = net_sum / amount_sum * 100.0 if amount_sum > 0 else None
            if horizon == 1 and daily_latest is not None:
                ratio = self.float_or_none(daily_latest.get("main_ratio")) or ratio
                net_sum = float(daily_latest.get("main_net", net_sum) or net_sum)
            result[f"mf{horizon}"] = ratio
            result[f"mfsum{horizon}_yi"] = net_sum / 1e8
            result[f"pos{horizon}"] = sum(
                float(row.get("N004", 0.0) or 0.0) > 0 for row in window
            )
        return result

    def calculate_theme(self, f10: Mapping[str, Any]) -> dict[str, Any]:
        """Summarize industry and related-theme performance."""
        score_rows = self.response_rows(f10.get("score_pf"))
        score_row = score_rows[0] if score_rows else {}
        industry = str(score_row.get("N012", "") or "")
        themes = self.response_rows(f10.get("themes"))
        theme_changes = [
            value
            for value in (self.float_or_none(row.get("chg")) for row in themes)
            if value is not None
        ]
        industry_change = None
        for row in themes:
            if str(row.get("name", "")) == industry:
                industry_change = self.float_or_none(row.get("chg"))
                break
        hot_theme_count = sum(
            (self.int_or_none(row.get("limit_up")) or 0) >= 5
            and (self.float_or_none(row.get("chg")) or 0.0) > 0
            for row in themes
        )
        ranked_themes = sorted(
            [
                {
                    "name": str(row.get("name", "")),
                    "chg": self.float_or_none(row.get("chg")),
                    "limit_up": self.int_or_none(row.get("limit_up")),
                }
                for row in themes
            ],
            key=lambda item: item["chg"] if item["chg"] is not None else -999.0,
            reverse=True,
        )
        return {
            "industry": industry,
            "industry_change": industry_change,
            "theme_average": mean(theme_changes) if theme_changes else None,
            "hot_theme_count": hot_theme_count,
            "top_themes": ranked_themes[:5],
        }

    def calculate_f10(
        self,
        f10: Mapping[str, Any],
        profile: Mapping[str, Any],
        trade_date: str | None,
    ) -> dict[str, Any]:
        """Extract F10 scores, valuation, risks, and catalysts."""
        score_rows = self.response_rows(f10.get("score_pf"))
        score_row = score_rows[0] if score_rows else {}
        valuation_rows = self.response_rows(f10.get("valuation"))
        valuation_row = valuation_rows[0] if valuation_rows else {}
        risk_rows = self.response_rows(f10.get("score_fxts"))
        highlight_rows = self.response_rows(f10.get("score_ldts"))
        plans = self.response_rows(f10.get("shareholder_plans"))
        restricted = self.response_rows(f10.get("restricted"))
        announcements = self.response_rows(f10.get("announcements"))
        news = self.response_rows(f10.get("news"))
        risk_analysis = self.analyze_risks(
            risk_rows,
            plans,
            restricted,
            announcements,
            news,
            trade_date,
        )
        return {
            "f10_score": self.float_or_none(score_row.get("N001")),
            "f10_fund_score": self.float_or_none(score_row.get("N008")),
            "f10_basic_score": self.float_or_none(score_row.get("N009")),
            "f10_news_score": self.float_or_none(score_row.get("N010")),
            "market_rank": self.market_rank_text(score_row),
            "pe_ttm": self.float_or_none(valuation_row.get("PETTM")),
            "pb_mrq": self.float_or_none(valuation_row.get("PBMRQ")),
            "risk_deduction": risk_analysis["deduction"],
            "risk_flags": risk_analysis["flags"],
            "legacy_risk_flags": risk_analysis["legacy_flags"],
            "active_reduction": risk_analysis["active_reduction"],
            "active_increase": risk_analysis["active_increase"],
            "upcoming_restricted": risk_analysis["upcoming_restricted"],
            "catalysts": [
                f"{row.get('N001', '')}：{row.get('N002', '')}"
                for row in highlight_rows[:8]
                if row.get("N001")
            ],
        }

    def analyze_risks(
        self,
        risk_rows: Sequence[Mapping[str, Any]],
        plans: Sequence[Mapping[str, Any]],
        restricted: Sequence[Mapping[str, Any]],
        announcements: Sequence[Mapping[str, Any]],
        news: Sequence[Mapping[str, Any]],
        trade_date: str | None,
    ) -> dict[str, Any]:
        """Classify F10 risk tags and recent shareholder events."""
        reference_date = self.parse_date(trade_date) or date.today()
        recent_titles = " ".join(
            [
                str(row.get("title", ""))
                for row in list(announcements[:20]) + list(news[:20])
            ]
        )
        flags: list[str] = []
        legacy_flags: list[str] = []
        deduction = 0.0
        substantive_found = False

        for row in risk_rows:
            label = str(row.get("N001", "") or "")
            description = str(row.get("N002", "") or "")
            combined = f"{label} {description}"
            if not label:
                continue
            is_investigation = any(key in combined for key in INVESTIGATION_KEYWORDS)
            if is_investigation:
                risk_date = self.latest_date_in_text(description, reference_date)
                recent_confirmation = (
                    risk_date is not None
                    and (reference_date - risk_date).days <= 120
                ) or any(key in recent_titles for key in INVESTIGATION_KEYWORDS)
                if recent_confirmation:
                    deduction += 2.0
                    substantive_found = True
                    flags.append(f"{label}（近期事件）")
                else:
                    legacy_flags.append(f"{label}（未见近期公告印证）")
                continue
            if any(key in label for key in SUBSTANTIVE_RISK_KEYWORDS):
                deduction += 2.0
                substantive_found = True
                flags.append(label)
            elif any(key in label for key in MINOR_RISK_KEYWORDS):
                deduction += 1.0
                flags.append(label)
            else:
                deduction += 1.0
                flags.append(label)

        if legacy_flags and not substantive_found:
            deduction = min(deduction, 1.0)
        elif legacy_flags:
            deduction += min(1.0, 0.5 * len(legacy_flags))

        active_reduction = False
        active_increase = False
        for plan in plans:
            action = str(plan.get("N002", ""))
            status = str(plan.get("N011", ""))
            holder = str(plan.get("N003", ""))
            if "拟减持" in action and status not in {"完成", "停止实施", "时间届满"}:
                active_reduction = True
                flags.append(f"{holder}减持计划{status or '进行中'}")
            if "拟增持" in action and status not in {"完成", "停止实施", "时间届满"}:
                active_increase = True

        upcoming_restricted: list[str] = []
        for row in restricted:
            unlock_date = self.parse_date(row.get("T003"))
            status = str(row.get("T012", ""))
            shares = self.float_or_none(row.get("T004")) or 0.0
            if unlock_date is None or shares <= 0:
                continue
            days_to_unlock = (unlock_date - reference_date).days
            if status == "预估" and 0 <= days_to_unlock <= 90:
                upcoming_restricted.append(
                    f"{unlock_date.isoformat()} 解禁 {shares:.2f} 万股"
                )

        if active_reduction:
            deduction += 1.0
        if upcoming_restricted:
            deduction += 1.0
            flags.extend(upcoming_restricted)

        return {
            "deduction": min(deduction, 5.0),
            "flags": self.unique(flags),
            "legacy_flags": self.unique(legacy_flags),
            "active_reduction": active_reduction,
            "active_increase": active_increase,
            "upcoming_restricted": upcoming_restricted,
        }

    @staticmethod
    def response_rows(response: Any) -> list[dict[str, Any]]:
        """Extract JSON rows from an F10 response wrapper."""
        if isinstance(response, Mapping):
            rows = response.get("rows", [])
            return [dict(row) for row in rows] if isinstance(rows, list) else []
        return []

    @staticmethod
    def period_return(closes: Sequence[float], periods: int) -> float | None:
        """Return percentage change over a number of trading days."""
        if len(closes) <= periods or closes[-periods - 1] == 0:
            return None
        return (closes[-1] / closes[-periods - 1] - 1.0) * 100.0

    @staticmethod
    def percent_change(current: float, base: float) -> float | None:
        """Return percentage change from base to current."""
        return (current / base - 1.0) * 100.0 if base else None

    @staticmethod
    def rsi14(closes: Sequence[float]) -> float | None:
        """Calculate the 14-day Wilder relative strength index."""
        if len(closes) < 15:
            return None
        changes = [closes[index] - closes[index - 1] for index in range(1, len(closes))]
        gains = [max(change, 0.0) for change in changes]
        losses = [max(-change, 0.0) for change in changes]
        average_gain = mean(gains[:14])
        average_loss = mean(losses[:14])
        for gain, loss in zip(gains[14:], losses[14:]):
            average_gain = (average_gain * 13.0 + gain) / 14.0
            average_loss = (average_loss * 13.0 + loss) / 14.0
        if average_loss == 0:
            return 100.0 if average_gain > 0 else 50.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    @staticmethod
    def market_rank_text(score_row: Mapping[str, Any]) -> str | None:
        """Format the F10 market-rank field."""
        position = score_row.get("N004")
        total = score_row.get("N005")
        if position is None or total is None:
            return None
        return f"{position}/{total}"

    @staticmethod
    def latest_date_in_text(text: str, upper_bound: date) -> date | None:
        """Return the latest parseable date in text no later than a bound."""
        parsed_dates: list[date] = []
        for token in DATE_PATTERN.findall(text):
            parsed = StockMetricsCalculator.parse_date(token)
            if parsed is not None and parsed <= upper_bound:
                parsed_dates.append(parsed)
        return max(parsed_dates) if parsed_dates else None

    @staticmethod
    def parse_date(value: Any) -> date | None:
        """Parse common YYYYMMDD and ISO date representations."""
        if value is None:
            return None
        digits = re.sub(r"\D", "", str(value))
        if len(digits) < 8:
            return None
        try:
            return datetime.strptime(digits[:8], "%Y%m%d").date()
        except ValueError:
            return None

    @staticmethod
    def float_or_none(value: Any) -> float | None:
        """Convert a value to float, returning None when unavailable."""
        if value in (None, "", "--"):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def int_or_none(value: Any) -> int | None:
        """Convert a value to int, returning None when unavailable."""
        if value in (None, "", "--"):
            return None
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def unique(values: Sequence[str]) -> list[str]:
        """Return unique values while preserving order."""
        seen: set[str] = set()
        result: list[str] = []
        for value in values:
            if value and value not in seen:
                seen.add(value)
                result.append(value)
        return result


class StockTierScorer:
    """Convert raw stock metrics into a 0-100 score and tier."""

    def __init__(self, tier_one_cutoff: float, tier_two_cutoff: float) -> None:
        self.tier_one_cutoff = tier_one_cutoff
        self.tier_two_cutoff = tier_two_cutoff

    def score_all(
        self, assessments: Sequence[Mapping[str, Any]], top_n: int
    ) -> list[dict[str, Any]]:
        """Score and tier every assessment record."""
        scored: list[dict[str, Any]] = []
        for source in assessments:
            record = dict(source)
            trend = self.score_trend(record)
            flow = self.score_flow(record)
            sector = self.score_sector(record)
            quality = self.score_quality(record)
            model = self.score_model(record, top_n) if record["is_top_model"] else None
            component_sum = trend + flow + sector + quality
            total = component_sum + (model or 0.0)
            equivalent = (
                round(total, 1)
                if model is not None
                else round(component_sum * 100.0 / 90.0, 1)
            )
            record.update(
                {
                    "model_component": model,
                    "trend_score": trend,
                    "flow_score": flow,
                    "sector_score": sector,
                    "quality_score": quality,
                    "total_score": round(total, 1),
                    "holding_equivalent_score": equivalent,
                    "tier": self.assign_tier(total)
                    if record["is_top_model"]
                    else None,
                }
            )
            scored.append(record)
        return sorted(
            scored,
            key=lambda item: (
                item["tier"] is None,
                item["tier"] or 9,
                -item["total_score"],
                item["model_rank"],
            ),
        )

    def score_model(self, record: Mapping[str, Any], top_n: int) -> float:
        """Assign 10 to 3 points by filtered model position."""
        position = int(record.get("model_position") or 1)
        denominator = max(top_n - 1, 1)
        return round(10.0 - 7.0 * (position - 1) / denominator, 1)

    def score_trend(self, record: Mapping[str, Any]) -> float:
        """Score moving-average structure, momentum, RSI, and volatility."""
        points = float(record.get("ma_count") or 0) * 3.0
        for key, weight in (("ret5", 2.0), ("ret10", 1.0), ("ret20", 2.0), ("ret60", 2.0)):
            if (record.get(key) or 0.0) > 0:
                points += weight
        rsi = record.get("rsi14")
        if rsi is not None:
            if 45.0 <= rsi <= 70.0:
                points += 3.0
            elif 35.0 <= rsi <= 75.0:
                points += 1.0
            elif rsi < 30.0 or rsi > 78.0:
                points -= 2.0
        drawdown = record.get("high20_drawdown_pct")
        if drawdown is not None:
            if drawdown >= -3.0:
                points += 3.0
            elif drawdown >= -8.0:
                points += 1.0
            elif drawdown <= -15.0:
                points -= 2.0
        volume_ratio = record.get("volume_ratio5_20")
        if volume_ratio is not None and 0.8 <= volume_ratio <= 1.8:
            points += 1.0
        vol20 = record.get("vol20_pct")
        if vol20 is not None:
            if vol20 <= 25.0:
                points += 1.0
            elif vol20 > 40.0:
                points -= 2.0
        return round(self.clamp(points, 0.0, TREND_WEIGHT), 1)

    def score_flow(self, record: Mapping[str, Any]) -> float:
        """Score multi-horizon main-force flow and inflow consistency."""
        weights = {1: 1.2, 3: 1.0, 5: 1.0, 10: 0.8, 20: 0.5, 60: 0.2}
        weighted_ratio = sum(
            weight * (record.get(f"mf{horizon}") or 0.0)
            for horizon, weight in weights.items()
        )
        consistency = (
            0.8 * ((record.get("pos5") or 0) - 2.5)
            + 0.5 * ((record.get("pos10") or 0) - 5.0)
            + 0.3 * ((record.get("pos20") or 0) - 10.0)
        )
        points = 5.0 + 1.35 * weighted_ratio + 1.2 * consistency
        return round(self.clamp(points, -10.0, FLOW_WEIGHT), 1)

    def score_sector(self, record: Mapping[str, Any]) -> float:
        """Score industry change, related-theme breadth, and hot themes."""
        industry_change = record.get("industry_change")
        if industry_change is None:
            points = 1.5
        elif industry_change >= 2.0:
            points = 4.0
        elif industry_change >= 1.0:
            points = 3.0
        elif industry_change >= 0.0:
            points = 2.0
        elif industry_change >= -1.0:
            points = 1.0
        else:
            points = 0.0
        theme_average = record.get("theme_average")
        if theme_average is None:
            points += 1.0
        elif theme_average >= 1.5:
            points += 3.0
        elif theme_average >= 0.5:
            points += 2.0
        elif theme_average >= 0.0:
            points += 1.0
        elif theme_average < -0.5:
            points -= 1.0
        hot_count = int(record.get("hot_theme_count") or 0)
        if hot_count >= 5:
            points += 3.0
        elif hot_count >= 2:
            points += 2.0
        elif hot_count >= 1:
            points += 1.0
        return round(self.clamp(points, 0.0, SECTOR_WEIGHT), 1)

    def score_quality(self, record: Mapping[str, Any]) -> float:
        """Score F10 fundamentals, valuation, liquidity, and risk deductions."""
        f10_score = record.get("f10_score") or 0.0
        fund_score = record.get("f10_fund_score") or 0.0
        basic_score = record.get("f10_basic_score") or 0.0
        news_score = record.get("f10_news_score") or 0.0
        points = 8.0 * f10_score / 5.0
        points += 6.0 * (
            0.35 * fund_score + 0.40 * basic_score + 0.25 * news_score
        ) / 5.0

        pe_ttm = record.get("pe_ttm")
        if pe_ttm is not None:
            if 0 < pe_ttm <= 20:
                points += 1.0
            elif pe_ttm < 0 or pe_ttm > 60:
                points -= 1.0
        pb_mrq = record.get("pb_mrq")
        if pb_mrq is not None:
            if 0 < pb_mrq <= 2.0:
                points += 1.0
            elif pb_mrq >= 8.0:
                points -= 1.0

        amount_yi = record.get("amount_yi") or 0.0
        if amount_yi >= 20.0:
            points += 3.0
        elif amount_yi >= 10.0:
            points += 2.0
        elif amount_yi >= 5.0:
            points += 1.0
        elif amount_yi < 0.5:
            points -= 2.0
        turnover = record.get("turnover_rate") or 0.0
        if 0.3 <= turnover <= 5.0:
            points += 1.0
        elif turnover > 10.0:
            points -= 1.0
        vol20 = record.get("vol20_pct")
        if vol20 is not None:
            if vol20 <= 25.0:
                points += 1.0
            elif vol20 > 45.0:
                points -= 2.0
        if record.get("active_increase"):
            points += 1.0
        points -= float(record.get("risk_deduction") or 0.0)
        return round(self.clamp(points, -10.0, QUALITY_WEIGHT), 1)

    def assign_tier(self, total: float) -> int:
        """Map a total score to tier 1, 2, or 3."""
        if total >= self.tier_one_cutoff:
            return 1
        if total >= self.tier_two_cutoff:
            return 2
        return 3

    @staticmethod
    def clamp(value: float, lower: float, upper: float) -> float:
        """Clamp a numeric value into a closed interval."""
        return max(lower, min(upper, value))


class TieringReportWriter:
    """Write structured JSON and readable Markdown tiering reports."""

    def write_json(
        self,
        path: Path,
        snapshot: Mapping[str, Any],
        assessments: Sequence[Mapping[str, Any]],
        target_date: str | None,
        tier_one_cutoff: float,
        tier_two_cutoff: float,
    ) -> None:
        """Write complete assessment data as JSON."""
        payload = {
            "meta": {
                **snapshot["meta"],
                "target_date": target_date,
                "tier_one_cutoff": tier_one_cutoff,
                "tier_two_cutoff": tier_two_cutoff,
            },
            "market": snapshot["market"],
            "selection": snapshot["selection"],
            "assessments": list(assessments),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def write_markdown(
        self,
        path: Path,
        snapshot: Mapping[str, Any],
        assessments: Sequence[Mapping[str, Any]],
        target_date: str | None,
        tier_one_cutoff: float,
        tier_two_cutoff: float,
    ) -> None:
        """Write a concise tiering report with stock-level rationale."""
        lines: list[str] = []
        trade_date = self.common_trade_date(assessments) or "未知"
        lines.append(f"# {trade_date} 候选股分档与持仓复核")
        lines.append("")
        lines.append(
            f"- 模型预测文件：`{snapshot['meta'].get('predictions', '')}`"
        )
        lines.append(
            f"- 行情/F10 截止：{trade_date} 收盘；目标交易：{target_date or '下一交易日'}"
        )
        lines.append(
            f"- 过滤条件：`suggest stock=1`、名称不含 `ST`、`close>=10`、沪深主板；"
            f"过滤后 {snapshot['selection']['filtered_count']} 只，取模型前 {snapshot['meta']['top_n']} 只"
        )
        if snapshot["selection"].get("boundary_ties"):
            ties = "、".join(
                f"{row['code']} {row['name']}"
                for row in snapshot["selection"]["boundary_ties"]
            )
            lines.append(
                f"- top20 边界同分提示：{ties} 与第 20 名模型分相同，本次按原文件顺序取第 20 名。"
            )
        market = snapshot.get("market", {})
        lines.append(
            "- 市场：上涨 {up}、下跌 {down}、涨停 {limit_up}、跌停 {limit_down}，"
            "成交额 {amount:.2f} 万亿元。".format(
                up=market.get("up_count", 0),
                down=market.get("down_count", 0),
                limit_up=market.get("limit_up_count", 0),
                limit_down=market.get("limit_down_count", 0),
                amount=float(market.get("total_amount", 0.0)) / 1e12,
            )
        )
        lines.append("")
        lines.append(
            f"评分权重：模型信号 10、趋势技术 25、主力资金 30、行业题材 10、"
            f"基本面/风险/流动性 25；一档 ≥ {tier_one_cutoff:.0f}，"
            f"二档 {tier_two_cutoff:.0f}–{tier_one_cutoff:.0f}，三档 < {tier_two_cutoff:.0f}。"
        )
        lines.append("")

        tier_names = {
            1: "一档：核心优先（回踩分批、避免追高）",
            2: "二档：次选观察（等资金或突破确认）",
            3: "三档：谨慎暂缓（左侧回避，等右侧信号）",
        }
        for tier in (1, 2, 3):
            rows = [row for row in assessments if row.get("tier") == tier]
            lines.append(f"## {tier_names[tier]}")
            lines.append("")
            lines.append(
                "| 综合序 | 代码 | 名称 | 现价 | 涨跌 | 模型位 | 总分 | "
                "趋势 | 资金 | 题材 | 质量 | MA上方 | RSI14 | 5日主力 | 20日主力 |"
            )
            lines.append(
                "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
            )
            for index, row in enumerate(rows, start=1):
                lines.append(
                    f"| {index} | {row['code']} | {row['name']} | "
                    f"{row['close']:.2f} | {row['pct_chg']:+.2f}% | "
                    f"{row['model_position']}/{snapshot['meta']['top_n']} | "
                    f"{row['total_score']:.1f} | {row['trend_score']:.1f} | "
                    f"{row['flow_score']:.1f} | {row['sector_score']:.1f} | "
                    f"{row['quality_score']:.1f} | {row['ma_count']}/4 | "
                    f"{self.format_number(row.get('rsi14'), 1)} | "
                    f"{self.format_percent(row.get('mf5'))} | "
                    f"{self.format_percent(row.get('mf20'))} |"
                )
            lines.append("")
            for row in rows:
                lines.extend(self.stock_detail_lines(row))

        lines.append("## 当前持仓复核")
        lines.append("")
        holdings = [row for row in assessments if row.get("is_holding")]
        lines.append(
            "| 代码 | 名称 | 模型位/过滤位 | 现价 | 涨跌 | 持仓复核分 | 趋势 | 资金 | 风险扣分 | 建议 |"
        )
        lines.append(
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"
        )
        for row in holdings:
            model_position = (
                f"{row['model_position']}/{snapshot['meta']['top_n']}"
                if row.get("model_position") is not None
                else f"未入top20（候选第{row.get('candidate_position') or '-'}）"
            )
            lines.append(
                f"| {row['code']} | {row['name']} | {model_position} | "
                f"{row['close']:.2f} | {row['pct_chg']:+.2f}% | "
                f"{row['holding_equivalent_score']:.1f} | {row['trend_score']:.1f} | "
                f"{row['flow_score']:.1f} | "
                f"{self.format_risk_deduction(row.get('risk_deduction'))} | "
                f"{self.holding_action(row)} |"
            )
        lines.append("")
        for row in holdings:
            lines.append(f"### {row['code']} {row['name']}")
            lines.append("")
            lines.append(self.metric_sentence(row))
            lines.append(self.flow_sentence(row))
            lines.append(self.risk_sentence(row))
            lines.append(f"- 持仓处理：{self.holding_action(row)}")
            lines.append("")

        lines.append("## 数据口径与限制")
        lines.append("")
        lines.append(
            "- 技术面使用 `eltdx` 前复权日 K；资金流使用当日分档与 60 日历史主力净额，"
            "并按同日成交额汇总计算区间净占比。"
        )
        lines.append(
            "- F10 风险标签优先按原始标签扣分，并对无近期公告或新闻印证的立案/调查类"
            "历史标签降权处理；一档并不代表无风险。"
        )
        lines.append(
            f"- 结论只使用 {trade_date} 收盘及盘前可见资料，未使用下一交易日集合竞价或盘中数据。"
        )
        lines.append("")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines), encoding="utf-8")

    def stock_detail_lines(self, row: Mapping[str, Any]) -> list[str]:
        """Create a compact rationale block for one stock."""
        lines = [f"### {row['code']} {row['name']}（{row['total_score']:.1f} 分）", ""]
        lines.append(self.metric_sentence(row))
        lines.append(self.flow_sentence(row))
        lines.append(self.theme_sentence(row))
        lines.append(self.risk_sentence(row))
        lines.append(f"- 操作：{self.candidate_action(row)}")
        lines.append("")
        return lines

    def metric_sentence(self, row: Mapping[str, Any]) -> str:
        """Describe price, moving averages, RSI, and drawdown."""
        ma_text = (
            f"MA5 {self.format_number(row.get('ma5'), 2)} / "
            f"MA10 {self.format_number(row.get('ma10'), 2)} / "
            f"MA20 {self.format_number(row.get('ma20'), 2)} / "
            f"MA60 {self.format_number(row.get('ma60'), 2)}"
        )
        return (
            f"- 技术：收 {row['close']:.2f}（{row['pct_chg']:+.2f}%），"
            f"站上 {row['ma_count']}/4 条均线；{ma_text}；"
            f"RSI14 {self.format_number(row.get('rsi14'), 1)}，"
            f"距 20 日高 {self.format_number(row.get('high20_drawdown_pct'), 1)}%，"
            f"20 日年化波动 {self.format_number(row.get('vol20_pct'), 1)}%；"
            f"5/10/20/60 日涨跌 "
            f"{self.format_percent(row.get('ret5'))}/"
            f"{self.format_percent(row.get('ret10'))}/"
            f"{self.format_percent(row.get('ret20'))}/"
            f"{self.format_percent(row.get('ret60'))}。"
        )

    def flow_sentence(self, row: Mapping[str, Any]) -> str:
        """Describe multi-horizon main-force money flow."""
        return (
            f"- 资金：1/3/5/10/20/60 日主力净额占成交额 "
            f"{self.format_percent(row.get('mf1'))}/"
            f"{self.format_percent(row.get('mf3'))}/"
            f"{self.format_percent(row.get('mf5'))}/"
            f"{self.format_percent(row.get('mf10'))}/"
            f"{self.format_percent(row.get('mf20'))}/"
            f"{self.format_percent(row.get('mf60'))}；"
            f"5/10/20 日净流入天数 {row.get('pos5')}/{row.get('pos10')}/{row.get('pos20')}。"
        )

    def theme_sentence(self, row: Mapping[str, Any]) -> str:
        """Describe industry and related-theme performance."""
        top_themes = ", ".join(
            f"{item['name']} {self.format_percent(item.get('chg'))}"
            for item in row.get("top_themes", [])[:3]
        )
        return (
            f"- 题材：行业 {row.get('industry') or '-'} "
            f"{self.format_percent(row.get('industry_change'))}，"
            f"关联题材平均 {self.format_percent(row.get('theme_average'))}，"
            f"涨停数≥5 的强势题材 {row.get('hot_theme_count', 0)} 个；"
            f"靠前题材：{top_themes or '-'}。"
        )

    def risk_sentence(self, row: Mapping[str, Any]) -> str:
        """Describe F10 quality, risk flags, and catalysts."""
        flags = list(row.get("risk_flags") or []) + list(
            row.get("legacy_risk_flags") or []
        )
        catalysts = row.get("catalysts") or []
        flag_text = "；".join(flags[:5]) if flags else "未触发显著 F10 风险标签"
        catalyst_text = "；".join(catalysts[:3]) if catalysts else "暂无突出亮点"
        return (
            f"- F10：综合 {self.format_number(row.get('f10_score'), 2)}，"
            f"资金/基本/消息 {self.format_number(row.get('f10_fund_score'), 2)}/"
            f"{self.format_number(row.get('f10_basic_score'), 2)}/"
            f"{self.format_number(row.get('f10_news_score'), 2)}，"
            f"PE {self.format_number(row.get('pe_ttm'), 2)} / "
            f"PB {self.format_number(row.get('pb_mrq'), 2)}，"
            f"风险扣分 {self.format_risk_deduction(row.get('risk_deduction'))}；"
            f"风险：{flag_text}；亮点：{catalyst_text}。"
        )

    def candidate_action(self, row: Mapping[str, Any]) -> str:
        """Generate an actionable entry/observation rule from the tier."""
        ma5 = row.get("ma5") or row["close"]
        ma10 = row.get("ma10") or row["close"]
        ma20 = row.get("ma20") or row["close"]
        ma60 = row.get("ma60") or row["close"]
        high20 = row.get("high20_price") or row["close"]
        breakout = max(high20, ma60) if row["close"] < ma60 else high20
        if row.get("tier") == 1:
            lower = min(ma5, ma10)
            upper = max(ma5, ma10)
            return (
                f"优先等回踩 {lower:.2f}–{upper:.2f} 分批承接，"
                f"不追高；放量站上 {breakout:.2f} 可加仓，跌破 MA20 {ma20:.2f} 减仓。"
            )
        if row.get("tier") == 2:
            if row["close"] >= ma20:
                return (
                    f"已站上 MA20 {ma20:.2f}，等主力资金连续转正后轻仓试错；"
                    f"放量站稳 {breakout:.2f} 再加仓，跌回 MA20 下方减仓。"
                )
            return (
                f"先等主力资金转为连续净流入并收复 MA20 {ma20:.2f}；"
                f"放量站稳 {breakout:.2f} 后再提高仓位，未确认前轻仓观察。"
            )
        if row["close"] >= ma20:
            return (
                f"虽仍在 MA20 {ma20:.2f} 上方，暂缓追高；等主力资金连续 2–3 日转正、"
                f"放量站稳 {breakout:.2f} 后再观察。"
            )
        return (
            f"暂缓左侧介入；至少收复 MA20 {ma20:.2f}，且主力资金连续 2–3 日转正后"
            "再纳入观察。"
        )

    def holding_action(self, row: Mapping[str, Any]) -> str:
        """Generate a holding decision based on score, trend, and flow."""
        equivalent = row["holding_equivalent_score"]
        ma20 = row.get("ma20") or row["close"]
        ma60 = row.get("ma60") or row["close"]
        high20 = row.get("high20_price") or row["close"]
        breakout = max(high20, ma60) if row["close"] < ma60 else high20
        mf5 = row.get("mf5") or 0.0
        trend = row.get("trend_score") or 0.0
        above_ma20 = row["close"] >= ma20
        if equivalent >= 60.0 and mf5 >= 0 and above_ma20:
            return f"继续持有，回踩 MA10/MA20 分批加仓；跌破 MA20 {ma20:.2f} 减仓"
        if trend >= 20.0 and int(row.get("ma_count") or 0) >= 3 and above_ma20:
            return (
                f"持有观察，暂不追高；资金转正或放量站稳 {breakout:.2f} 再加仓，"
                f"跌破 MA20 {ma20:.2f} 减仓"
            )
        if equivalent >= 45.0 and above_ma20:
            return f"持有观察，资金转强再加仓；跌破 MA20 {ma20:.2f} 或反弹滞涨时减仓"
        return f"反弹减仓/换股；未收复 MA20 {ma20:.2f} 前不宜补仓"

    @staticmethod
    def common_trade_date(rows: Sequence[Mapping[str, Any]]) -> str | None:
        """Return the most common trade date across assessments."""
        dates = [row.get("trade_date") for row in rows if row.get("trade_date")]
        return max(set(dates), key=dates.count) if dates else None

    @staticmethod
    def format_number(value: Any, digits: int) -> str:
        """Format a numeric value with fixed precision or a dash."""
        if value is None:
            return "-"
        return f"{float(value):.{digits}f}"

    @staticmethod
    def format_percent(value: Any) -> str:
        """Format a percentage value with sign and one decimal."""
        if value is None:
            return "-"
        return f"{float(value):+.2f}%"

    @staticmethod
    def format_risk_deduction(value: Any) -> str:
        """Format a positive risk deduction as a negative score contribution."""
        deduction = float(value or 0.0)
        return "0.0" if deduction == 0.0 else f"-{deduction:.1f}"


class TieringApplication:
    """Coordinate metric calculation, scoring, and report output."""

    def run(
        self,
        snapshot_path: Path,
        output_json: Path,
        output_markdown: Path,
        target_date: str | None,
        tier_one_cutoff: float,
        tier_two_cutoff: float,
    ) -> list[dict[str, Any]]:
        """Run the complete snapshot-to-report workflow."""
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        calculator = StockMetricsCalculator()
        assessments = calculator.build_assessments(snapshot)
        scorer = StockTierScorer(tier_one_cutoff, tier_two_cutoff)
        scored = scorer.score_all(assessments, int(snapshot["meta"]["top_n"]))
        writer = TieringReportWriter()
        writer.write_json(
            output_json,
            snapshot,
            scored,
            target_date,
            tier_one_cutoff,
            tier_two_cutoff,
        )
        writer.write_markdown(
            output_markdown,
            snapshot,
            scored,
            target_date,
            tier_one_cutoff,
            tier_two_cutoff,
        )
        return scored


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Score and tier an eltdx prediction snapshot."
    )
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    parser.add_argument(
        "--target-date",
        default=None,
        help="Trading date targeted by the report, for example 2026-12-31.",
    )
    parser.add_argument("--tier-one-cutoff", type=float, default=55.0)
    parser.add_argument("--tier-two-cutoff", type=float, default=35.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the tiering command."""
    args = build_parser().parse_args(argv)
    if args.tier_two_cutoff >= args.tier_one_cutoff:
        raise ValueError("tier-two-cutoff must be lower than tier-one-cutoff")
    if not args.snapshot.exists():
        raise FileNotFoundError(args.snapshot)
    app = TieringApplication()
    assessments = app.run(
        snapshot_path=args.snapshot,
        output_json=args.output_json,
        output_markdown=args.output_md,
        target_date=args.target_date,
        tier_one_cutoff=args.tier_one_cutoff,
        tier_two_cutoff=args.tier_two_cutoff,
    )
    candidate_count = sum(row["is_top_model"] for row in assessments)
    holding_count = sum(row["is_holding"] for row in assessments)
    print(f"Scored {candidate_count} candidates and {holding_count} holdings")
    print(f"JSON: {args.output_json}")
    print(f"Markdown: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
