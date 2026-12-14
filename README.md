# 基于日线频率的回归（排序）选股模型
基于tdx付费源日频行情数据使用Lightgbm模型对沪深主板(非科创、非创新)选股的研究、探索、与实践部署。项目使用worldquant alpha101、gtja191、估值、质量/盈利、股本、换手率、股息等因子作为特征输入（质量/盈利在构造层先做行业内 rank），标签使用rank-z的日截面排序后的逆高斯变换，设定模型为回归任务。项目部分思路参考[Liao Tonglang](https://quant67.com/)博客`量化交易`文章内容。

# Feature 特点
1. 数据：严格的前视审查，对于前视特征零容忍；
2. 数据：对于NaN值的边界处理完善；
3. 数据：使用DuckDB列式存储日线原始数据（单线写入，多线读取），节省内存，加快读取；
4. 数据：因子行业+自由流通市值中性化+rank（剔除上市不足 180 自然日的次新股；质量/盈利因子先做行业内 rank；估值因子保留亏损股的负 EP/BP），确保模型不受风格切换影响（使用$t_{close-n}\~t_{close}$日数据执行训练）；
5. 数据：标签行业+自由流通市值中性化+rank+逆高斯变换(对停牌\涨跌停\st特殊处理)，与特征构造对称，确保模型不在缝隙中学习，标签使用\D = [3, 5, 10, 15,  20\]日构建满足大多数预测需求（原始收益计算使用$log(t_{open}+1+D) - log(t_{open}+1)$）; 模型优化标签的mse等同于优化排序结果，损失也好计算，便后续的RL侧进行同类比较；
6. 数据：采用Polar与PyArrow对数据进行流式处理，高精度计算，低精度存储。因子数据计算精度控制在float64，落盘控制在float32存储友好；
7. 探索：支持Optuna对lgb\xgb\cat模型调参，采用Purged/embargo策略进行Fold；
8. 探索：支持lgb\xgb\cat模型独立验证，自带IC评估器；
9.  训练：支持滚动训练(walk forward)，分为expanding、sliding模式。
10. 训练：支持分周、月、季、半年、年度时间线滚动训练；
11. 验证：自带缓冲调仓+市值约束+行业上限+趋势降仓的逐日回测；
12. 验证：支持自定义回测class;
13. 验证：自带Barra归因（部分因子为近似计算，涉及日内数据存储过大暂无无日内波动相关因子）；
14. 实盘：适配散户小资金，自动交易机器人/脚本（待实现）；

# Usage 使用
## 1. 用户需要自行获取付费源数据:
数据契约如下:
| 原表头 | 字段名 | 原表头 | 字段名 |
| --- | --- | --- | --- |
| 日期 | `date` | 成交量(手) | `volume` |
| 代码 | `stock_code` | 成交额(千元) | `amount` |
| 名称 | `name` | 复权因子 | `adj_factor` |
| 开盘价 | `open` | 市盈率TTM | `pe_ttm` |
| 最高价 | `high` | 市净率 | `pb` |
| 最低价 | `low` | 市销率TTM | `ps_ttm` |
| 收盘价 | `close` | 股息率TTM% | `dv_ttm` |
| 昨日收盘价 | `prev_close` | 总股本(万股) | `total_share` |
| 涨幅% | `pct_chg` | 流通股本(万股) | `float_share` |
|  |  | 自由流通股本(万股) | `free_float_share` |

付费源 CSV 的 `行业` 列不再入库；行业统一使用 `sw-pit` 生成的申万 PIT 面板。

## 2. 构建数据库
```bash
##构建ohlcv.duckdb（行业不再入库，改由 sw-pit 生成 PIT 面板）
python scripts/data/localbuild_database.py --csv-path <你的csv数据存放目录>

## baostock拉取**历史**退市信息
python scripts/data/get_share_status.py --full
##根据tdx数据重建历史停牌信息
python scripts/data/build_suspend.py --since 1990-12-19
```
### 申万 PIT 行业面板
```bash
## 从申万官方分类与个股变动历史构建 2014-02-21 起的日频 PIT 行业面板
python scripts/data/industry.py sw-pit
```
输出 `data/sw_industry.parquet`，字段为 `date, stock_code, sw_lvl1_code, sw_lvl1, sw_lvl2_code, sw_lvl2, sw_lvl3_code, sw_lvl3, taxonomy`。行业归属只使用当日已生效的 `计入日期`，2021-07-30 起优先申万 2021 版名称，之前使用 2014 版。2014 版名称表来自公开镜像；离线环境可用 `--sw2021`、`--stock-history`、`--sw2014` 指定本地文件。

### 财务 PIT 面板与无风险利率（Barra Leverage / Growth / EarningsYield / Beta）
```bash
## Tushare fina_indicator 季频指标，按报告期年份分区；公告日 PIT
## 输出 data/financial_pit.parquet（内存 staging，不落盘）
python scripts/data/financial_pit.py

## 3M SHIBOR（回退 1 年期定存基准），输出 data/risk_free.parquet
python scripts/data/risk_free.py
```

## 3. 构建训练特征面板
```bash
# 构建原始的量价+估值因子面板
## --column-config输入含有drop:[...]内容的json文件路径即可
python scripts/data/build_feature_panel.py --column-config <冗余因子.json>

# 对特征进行rankz，二值化和部分
python scripts/data/rankz_features.py --feature-panel-in <raw panel path> --feature-panel-out <clean panel path> --column-config <rankz.json>
```
- rankz.json包含需要跳过截面排序的列，例如市场类因子属于全市场共用不需要rank化，catergory分类标签同样不需要rank化：
```json
{
  "pass_cols": ["dv_missing", "dv_paying", "adj_event"],
  "pass_prefix": ["mkt_"]
}
- 冗余因子由全因子面板建立后的rankz生成截面面板执行 `scripts/factor/collinearity.py`计算相关性高的因子，而后进行模型训练消融实验结果而来。
```
## 4. 构建标签面板
```bash
# 需要先构建出涨跌停的数据，基于日线数据和退市停牌信息
python scripts/data/price_limit.py --out <outpath>

# 标签行业+自由流通市值中性化
python scripts/data/target_y_neutralized.py --out <outpath>
```
## 5. 训练与回测
```bash
## 滚动训练
python scripts/model/rolling_train.py \
    --model lgb \
    --target <target.parquet> \
    --target-col <需要预测的标签值列名> \
    --params-json <模型参数> \
    --period <滚动窗口 week、month、quarter、half、year> \
    --oos-start <YYYY-MM-DD> \
    --oos-end <YYYY-MM-DD> \
    --train-start <YYYY-MM-DD> \
    --round <训练轮次> \
    --out <outpath>
```

- 默认使用`--mode expanding`拓展窗口训练模式，`--mode sliding`切换为滑动窗口模式
- 自动输出result.json文件
- 支持每个训练窗口自行早停，需要指定`--valid-days <int> --early-stoping <int>`，开启后由于使用purged fold方式，测试集也将跳过valid-days进行测试，若模型本身信号衰减过快可能导致回测指标崩塌。

## 6. 交易Agent
待实现


## 7. 数据库日更新
### 获取付费源数据（需要个人自己匹配）
```shell
## pandownload.py自用脚本，不进行开源
python scripts/data/pandownload.py
```
### 1. 付费源 CSV 入库
```python scripts/data/localbuild_database.py --db-path data/ohlcv_origin.duckdb --csv-path data/new```
### 2. 更新申万 PIT 行业面板（特征/标签/Barra 都依赖）
```python scripts/data/industry.py sw-pit --incremental```
### 2.1 更新财务 PIT 面板（月度/财报季执行，Barra Leverage/Growth 依赖）
```python scripts/data/financial_pit.py```
### 2.2 更新 PIT 无风险利率（日/周执行，Barra Beta 依赖）
```python scripts/data/risk_free.py```
### 3. 补充停牌信息（新日期在这里生成，isST 暂为 NULL）
```python scripts/data/build_suspend.py --since <上一交易日>```
### 4. 补充 isST（读到 isST 为 NULL 的日期就会处理）
```python scripts/data/build_isst_from_csv.py```
### 5. 更新price_limit.parquet
```python scripts/data/price_limit.py --out <data/price_limit.parquet>```
### 6. 执行增量更新raw_panel
冗余因子需要与全量面板使用文件保持一致
```python scripts/data/build_feature_panel.py --incremental --column-config <冗余因子.json>```
原始因子面板存储采用float64
### 7. 执行增量更新clean_panel
```python scripts/data/rankz_features.py --incremental --column-config <rankz.json>```
rankz面板存储采用float32
### 8. 更新target(可选)
```python scripts/data/target_y_neutralized.py```

# 模型指标
基于缓冲调仓策略规则下的top50支股票回测2020-2026年
## 回测指标
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/01_returns.png" alt="总收益趋势"  width="600"></p>
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/07_rotation.png" alt="每期收益"  width="600"></p>
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/02_industry.png" alt="行业配置变化" width="600"></p>
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/05_position.png" alt="仓位变化" width="600"></p>
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/19_liquidity.png" alt="持仓分位流动性" width="600"></p>
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/16_monthly.png" alt="月度收益" width="600"></p>


## 评估指标
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/03_ic.png" alt="20日滚动IC/IR/ICIR" width = "600"></p>
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/08_decile_returns.png" alt="十分位组收益及单调性" width = "600"></p>
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/15_rolling.png" alt="滚动Sharpe" width = "600"></p>
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/20_period_ic.png" alt="按训练周期滚动IC" width = "600"></p>
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/11_ic_regime.png" alt="行业配置变化" width = "600"></p>
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/06_ic_decay.png" alt="IC变化" width = "600"></p>
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/12_score_autocorr.png" alt="自相关性" width = "600"></p>
虽然显示ic在20日最大，但是实测使用20日的gaussian_rank做标签训练结果进行回测反而偏低，原因是20日受到更多的市场下跌影响，模型获得的alpha收益远不能抵消beta带来的影响。

## Barra归因
风格因子按 CNE5 的 10 因子口径（Beta、Momentum、Size、EarningsYield、ResidualVol、Growth、BookToPrice、Leverage、Liquidity、NonlinearSize），行业因子以哑变量进入回归并施加市值加权零和约束。EarningsYield = ETOP（亏损股用 BaoStock `epsTTM` 做 PIT 回填）+ CETOP 代理（`CFOToOR × MBRevenue / 总市值`）；Growth = `0.47 SGRO + 0.24 EGRO`（SGRO 用 MBRevenue、EGRO 用 epsTTM，按可用权重归一）。EPIBS/EGIBS 分析师预期不可得；`EBIT/EV` 作为诊断字段，`ebitToInterest` 是利息保障倍数而非 EV。具体描述符权重、半衰期与不可复现项见 `scripts/portfolio/risk_model_barra.py` 模块 docstring。

<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/13_style_exposure.png" alt="风格暴露" width = "600"></p>
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/14_attribution.png" alt="收益构成" width = "600"></p>
<p><img src="https://github.com/KerenElience/StockRank/blob/main/figure/04_factor_drift.png" alt="top20因子漂移" width = "600"></p>