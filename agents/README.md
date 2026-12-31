# 预测候选股 eltdx 抓取与分档

本目录提供两段式研究工具，不进入正式因子/训练管线：

1. `eltdx_snapshot.py` 读取预测 CSV，按 `suggest stock=1`、预测日 `st_daily.isST=0` 且 `isDelisting!=1`、`close>=10` 和沪深主板规则筛选，取模型前 N 只并加入当前持仓，抓取行情、日 K、资金流、题材、估值、F10 评分/风险/公告/新闻，写入原始快照。风险状态按预测日期关联 `share_status.duckdb`，不解析可能被历史重刷的 `stock_daily.name`。
2. `eltdx_tiering.py` 读取原始快照，计算趋势、资金流、行业题材、F10 风险与流动性评分，输出 JSON 明细和 Markdown 分档报告。

## 运行

```powershell
e:/code/venv/Scripts/python.exe agents/eltdx_snapshot.py `
  --predictions runs/<YYYY-MM-DD>.csv `
  --output <snapshot.json> `
  --holdings <持仓代码1>,<持仓代码2> `
  --status-db <share_status.duckdb>

e:/code/venv/Scripts/python.exe agents/eltdx_tiering.py `
  --snapshot <snapshot.json> `
  --output-json <tiering.json> `
  --output-md <tiering.md> `
  --target-date <下一交易日>
```

两个脚本都不硬编码输入、输出或数据目录；`--status-db` 默认读取 `conf.json` 的 `share_status`，`--top-n`、`--min-close`、`--timeout`、`--max-retries` 与分档阈值均可通过命令行调整。

## 评分口径

- 模型信号 10 分：过滤后 top N 按模型位置线性给 10 至 3 分。
- 趋势技术 25 分：均线结构、5/10/20/60 日动量、RSI14、距 20 日高回撤、量比和 20 日年化波动。
- 主力资金 30 分：1/3/5/10/20/60 日主力净额占成交额比例及净流入天数，范围 -10 至 30。
- 行业题材 10 分：申万一/通达信行业涨幅、关联题材平均涨幅和涨停数不少于 5 的强势题材数。
- 基本/风险/流动性 25 分：F10 综合及分项评分、PE/PB、成交额、换手率、波动率、增持/减持、限售解禁和风险标签扣分。

## 注意事项

- 资金流区间净占比按 `money_flow.history()` 的主力净额除以同日成交额汇总，不使用未来数据。
- `st_daily.isST` 是 ST/*ST 风险警示的逐日 PIT 字段，缺失时保守排除；`isDelisting` 是退市整理期的逐日 PIT 字段，缺失时在回测中回退到连续 60 个交易日无报价清算。
- F10 `fxts` 可能保留历史标签；无近期公告或新闻印证的立案/调查类标签会标记为未确认并降低权重。
- 分档结果用于下一交易日开盘前的候选筛选，不能替代开盘后的量价确认。
