# AGENTS.md

你是这个仓库的资深维护者。依据下方内容对StockRank项目进行维护与升级迭代，协助开发者完成代码编写、链路流程的探讨、以及对应的金融知识。

## 项目定位

A 股沪深主板日频多因子选股研究。主链路：

```text
付费源 CSV → DuckDB 日线/状态库 → 原始因子面板（Parquet，按年分区）
→ 行业+自由流通市值中性化 rank-z（剔除次新股，clean panel）→ 中性化+逆高斯标签
→ LightGBM / XGBoost / CatBoost（单次训练、滚动训练、Optuna 调参）
→ 日频组合回测、Barra 归因与图表
```

硬约束：

- 只做沪深主板：股票代码前缀 `600/601/603/605/000/001/002/003`；剔除创业板（300/301）、科创板（688）、北交所。
- 前视零容忍：特征只能使用 t 日收盘可得的信息；标签在 t+1 开盘入场。
- 风格中性化：特征与标签使用同一投影基 `[行业哑变量 | log(自由流通市值)]`；上市不足 `MIN_LISTED_DAYS`（180 自然日，约 120 个交易日）的次新股从 clean panel 剔除、标签中性化样本置空。质量/盈利因子在构造层先做行业内 rank；估值因子保留亏损股的负 EP/BP（PE 本身不排序）。

历史决策、消融实验与踩坑记录见 `devlog.md`（本地文件，不入 git，不能写入仅由用户自行修改）；改动相关模块前先扫一眼对应日期。

## 运行环境

- Windows + Python 3.12，固定解释器 `e:/code/venv/Scripts/python.exe`；所有命令从仓库根目录执行。
- 没有 pytest / CI / 构建系统。改动后的最低验证：
  - `e:/code/venv/Scripts/python.exe -m py_compile <改动的 .py>`
  - 用 `--limit-dates` / `--limit-stocks` 或小日期窗口做一次针对性 CLI 试算，不要动全量面板。
- 路径常量集中在 `conf.json`，由 `scripts/common/paths.py` 读取并导出 `ORIGIN_DB`、`STATUS_DB`、`RAW_PAENL`、`CLEAN_PANEL`、`SW_INDUSTRY`、`FINANCIAL_PIT`、`RISK_FREE`。不要在脚本里硬编码 `data/` 路径。
- `.gitignore` 忽略 `data/*`、`runs/*`、`devlog.md`；数据和训练产物不入库。
- `requirements.txt` 是历史清单，未覆盖绘图/加速依赖（matplotlib、seaborn、numba 等）；以现有 venv 为准，不要直接用它重建环境。

## 常用命令

### 数据层

```bash
# 付费源日线 CSV → DuckDB
e:/code/venv/Scripts/python.exe scripts/data/localbuild_database.py \
    --db-path data/ohlcv_origin.duckdb --csv-path data/new

# 申万 PIT 行业面板
# 特征/标签/回测/Barra 都依赖该面板，更新行情后先跑这一步
e:/code/venv/Scripts/python.exe scripts/data/industry.py sw-pit

# 停牌 / ST / 涨跌停
e:/code/venv/Scripts/python.exe scripts/data/build_suspend.py --since <上一交易日>
e:/code/venv/Scripts/python.exe scripts/data/build_isst_from_csv.py
e:/code/venv/Scripts/python.exe scripts/data/price_limit.py --out data/price_limit.parquet

# 财务 PIT 面板（fina_indicator 源，公告日 as-of；Barra Leverage/Growth/EarningsYield 依赖）
e:/code/venv/Scripts/python.exe scripts/data/financial_pit.py

# PIT 无风险利率（3M SHIBOR，回退 1Y 定存；Barra Beta 依赖）
e:/code/venv/Scripts/python.exe scripts/data/risk_free.py
```

`st_daily` 与 `price_limit` 按全 A 计算，不在构建阶段做主板过滤；回测/标签等使用处在读取时再按 `mainboard_sql()` 过滤。

### 特征面板

```bash
# 原始面板：rawpanel_by_year/year=YYYY/YYYY.parquet
e:/code/venv/Scripts/python.exe scripts/data/build_feature_panel.py \
    --column-config train_columns.json
e:/code/venv/Scripts/python.exe scripts/data/build_feature_panel.py \
    --incremental --column-config train_columns.json

# 行业+自由流通市值中性化 rank-z：cleanpanel_by_year/year=YYYY/YYYY.parquet
e:/code/venv/Scripts/python.exe scripts/data/rankz_features.py \
    --column-config rankz_columns.json
e:/code/venv/Scripts/python.exe scripts/data/rankz_features.py \
    --incremental --column-config rankz_columns.json
```

`rankz_features.py` 行级剔除上市不足 `--min-listed-days`（默认 180 自然日）的次新股。

`build_feature_panel.py` 读取 `column-config` 的 `drop` 字段（跳过计算）；`rankz_features.py` 读取 `pass_cols` / `pass_prefix`（跳过 rank-z、原样透传）。当前透传：`dv_missing`、`dv_paying`、`adj_event` 与全部 `mkt_*`。

### 标签

```bash
e:/code/venv/Scripts/python.exe scripts/data/target_y_neutralized.py \
    --out data/target_y_neutralized.parquet
```

默认生成 `ret_D`、`y_excess_D`、`gaussian_rankD`，`D ∈ [3, 5, 10, 15, 20]`。

### 训练

单次训练（默认训练窗 `2014-01-01 ~ 2018-12-31`，验证窗 `2019-01-01 ~ 至今`）：

```bash
e:/code/venv/Scripts/python.exe scripts/model/lgb_train.py \
    --target data/target_y_neutralized.parquet \
    --target-col gaussian_rank10 \
    --out runs/sl/lgb_base

e:/code/venv/Scripts/python.exe scripts/model/xgboost_train.py \
    --target data/target_y_neutralized.parquet \
    --target-col gaussian_rank10 --out runs/sl/xgb_base

e:/code/venv/Scripts/python.exe scripts/model/catboost_train.py \
    --target data/target_y_neutralized.parquet \
    --target-col gaussian_rank10 --out runs/sl/cat_base
```

### 评估与回测

```bash
# IC 指标 + 默认缓冲调仓组合绩效
e:/code/venv/Scripts/python.exe scripts/portfolio/eval.py \
    --predictions runs/sl/lgb_base/predictions.parquet \
    --target data/target_y_neutralized.parquet \
    --target-col gaussian_rank10 --hold-days 10

# 多模型预测融合（按日 rank 等权平均）
e:/code/venv/Scripts/python.exe scripts/model/blend_predictions.py \
    --runs runs/lgb_a runs/lgb_b --out runs/blend_ab

# 训练/回测全套图表
e:/code/venv/Scripts/python.exe scripts/report/plot_run.py --run runs/roll_lgb

# 调仓参数对比、Barra 组合、Barra 风险模型
e:/code/venv/Scripts/python.exe scripts/portfolio/strategy_sweep.py \
    --predictions runs/roll_lgb/predictions.parquet
e:/code/venv/Scripts/python.exe scripts/portfolio/barra_portfolio.py buffer --run runs/roll_lgb
e:/code/venv/Scripts/python.exe scripts/portfolio/risk_model_barra.py
```

## 脚本目录（按管线）

`scripts/` 按管线收敛为 6 个顶层目录，跨阶段共用代码在 `scripts/common/`：

| 管线阶段 | 目录 | 主要脚本 |
|---|---|---|
| 1-3 数据获取/构建/标签 | `scripts/data/` | `pandownload.py`、`localbuild_database.py`、`industry.py`、`financial_pit.py`、`risk_free.py`、`get_share_status.py`、`build_feature_panel.py`、`rankz_features.py`、`build_suspend.py`、`build_isst_from_csv.py`、`price_limit.py`、`target_y_neutralized.py` |
| 4-5 因子清理与 IC | `scripts/factor/` | `collinearity.py`、`factor_daily_ic.py`、`factor_ic_candidates.py`、`factor_screen.py`（评估→逻辑/粗滤→相关去重→mkt 时序筛选→Löwdin 正交化→RFE→drop JSON `screen_rescreen.json`；默认 `--end-year 2024` 且剔除末 10 交易日，2025 起留作样本外；产物 `runs/factor_screen/`，正交面板 `ORTH_PANEL`；全样本版归档 `runs/archive_biased_screen/` 不作参考） |
| 6-8 模型适配/调优/训练 | `scripts/model/` | `model_adapters.py`、`bayesian_opt.py`、`scan_vol_floor.py`、`train_common.py`、`lgb_train.py`、`xgboost_train.py`、`catboost_train.py`、`rolling_train.py`、`predict_latest.py`、`blend_predictions.py` |
| 9-11 Barra/组合/风控 | `scripts/portfolio/` | `backtest.py`（行情/规则/引擎/绩效）、`barra_model.py`（Barra 风险模型）、`barra_portfolio.py`（μ 标定/权重/回测入口）、`risk_model_barra.py`（模型 CLI）、`eval.py`、`strategy_sweep.py`；CNE5 差异见 `scripts/portfolio/README.md` |
| 12 绘图与监控 | `scripts/report/` | `plot_run.py`、`shap_audit.py` |

共用模块：`paths.py`（conf.json 路径常量）、`universe.py`（主板前缀与 `mainboard_sql`、最小上市天数 `MIN_LISTED_DAYS` 与上市天数 SQL 片段）、`schema.py`（`KEY_COL`）、`windows.py`（`TRAIN_EFF` / `VAL_EFF` / `HOLD_DAYS` / `TRADING_DAYS`）、`metrics.py`（`daily_rank_ic` / `ic_summary` / `hac_t` / `summarize_ic_by_factor`）、`panel.py`（`panel_glob` / `scan_panel` / `panel_columns` / `year_files` / `factor_columns` / `load_target_frame` / `rank_pct` / `mean_rank_score`）、`dates.py`（`to_date`）、`duckdb_pool.py`（DuckDB 连接池）。

脚本可直接 `python scripts/<目录>/<脚本>.py` 运行；跨包引用统一使用 `scripts.<目录>.<模块>` 绝对导入，入口脚本先把仓库根目录插入 `sys.path` 完成自举。

## 架构

### 数据层

- 脚本中索引的数据库路径一律禁止硬编码，读取项目根目录下的 `conf.json`，通过 `scripts/common/paths.py` 解析路径

### 因子库

- `src/factors/registry.py` 是因子唯一注册表，三个子库：`alpha101`、`gtja191`、`custom`。
- 每个因子是一个 `FactorEntry`：`id`、`impl(df) -> pl.Series`、方向、类别、描述。批量文件在 import 时调用 `register_*` 完成注册；`build_feature_panel.registered_factor_ids()` 通过 import 触发注册。
- `custom/fundamental.py` 在导入时把质量/盈利基本面因子注册到 `FUND79_REGISTRY`，随主 raw panel 构建。所有 `fund_*` 在**构造层先做行业内 rank**（财务比率的行业差异是主变异来源，线性行业投影只能去均值）；`fund_cfo_to_np` 用 `cfo / |净利润|`（等价于 `cfo_to_np × sign(net_profit)`），亏损样本按绝对分母修正符号，不再剔除，避免选择偏差。估值因子 `ep`/`bp`/`sp` 保留负值，`ep_rank_ind`/`bp_rank_ind`/`sp_rank_ind` 在 EP/BP/SP 上做行业内 rank（PE 本身不排序，越负不代表越便宜）。
- `register_*` 会自动把 `impl` 包一层 `sanitize_factor_series`：浮点列 `±inf/NaN → null`，有限值裁剪到 `±FACTOR_CLIP_LIMIT`（1e15），最后统一转 `Float32`；非浮点标记列不做裁剪，只转 `Float32`。
- 因子实现约定：接收已派生的日线面板，返回与面板行对齐的 `Series`；不要在因子内部读取数据库。

### 原始因子面板

`scripts/data/build_feature_panel.py`：

- `MarketLoader.CONTRACT` 从 `stock_daily` 取数并 left join `sw_industry.parquet`，派生：复权 OHLC（`× adj_factor`）、`returns = pct_chg / 100`、`volume / 10`（千手 → 万手）、`vwap = amount / volume`、`advN`（5–180 日）；`industry` / `sub_industry` 分别取申万一级/二级代码。另用 DuckDB `ASOF LEFT JOIN financial_pit.parquet`（先按 `(stock_code, stat_date, pub_date)` 合并 5 个 source）注入 `roe_report`（TTM ROE，公告日 as-of，小数）与 `eps_ttm`/`revenue_ps`（TTM），以及 `fund_*` 质量因子所需的 `np_margin`/`gp_margin`/`ebit_to_or`/`net_profit`/`cfo_to_np`/`cfo_to_or`/`dupont_asset_turn`/`tangible_asset_to_asset`：`pe_ttm` 缺失时用 `原始收盘价 / eps_ttm` 兜底（亏损股得到负 PE）、`ps_ttm` 缺失时用 `原始收盘价 / revenue_ps` 兜底；`roe_report` 供 `custom.roe_rank_ind`。股息率无对应财报字段，无法兜底。
- 只保留沪深主板且 `industry` / `sub_industry` 非空的股票。
- 因子按 `--batch-cols`（默认 10）列一批计算，每批写临时 Parquet，最后由 `YearPartitionMerger` 按行对齐横向拼接，写成年分区。
- 增量模式：从旧面板最后日期之后开始，向前回补 `--warmup-dates`（默认 450）个交易日预热滚动窗口；只追加新日期行。
- `--limit-dates` / `--limit-stocks` 是试算开关，必须配合 `--out` 指向临时目录，防止覆盖正式面板。

## 关键约定与常见坑

### 代码风格
1. 尽量避免使用隐藏函数命名例如下划线开头的（允许lambda函数存在），注意并非严苛限制
2. 保持高内聚、低耦合
3. 保持面向对象的书写开发风格，减少特有的函数游离，需要反复调用的函数允许原子化独立
4. 落盘的代码应该保持可复用性，临时验证代码允许硬编码
5. 函数以及对象的说明文档参照google的docstring风格书写
6. 关键变量名需要清晰易懂且具象
7. 禁止在脚本中注释修改日志，脚本/模块的整体docstrings应该简明扼要说明文档的功能，若注意事项过多应该直接在对应的脚本父目录下生成README.md单独说明。
8. 存放文件位置禁止硬编码在脚本中，可提供输入参数供用户确认存放文件夹或文件路径

### 前视与日期

- 特征只使用 t 日收盘可得数据；标签 t+1 开盘入场。Barra 暴露同样只使用 t 日收盘前可知数据。
- 训练/验证窗口有重叠检查：`val_start` 必须晚于 `train_end`。
- `hold_days` 必须与 `target_col` 匹配（例如 `gaussian_rank10` ↔ 10 日）；回测/评估的 `--hold-days` 也要一致。

### 市值口径与次新股

- 中性化（`rankz_features`）、raw panel 的 `cap` 与回测 `size_band`（`backtest.ReturnLoader`）用**自由流通市值** `close × free_float_share`；Barra 风险模型的 Size 因子保持**总市值** `close × total_share`，与 CNE5 对齐。三者口径不同是刻意的，比较暴露时注意。
- `float_mv` / `free_float_mv` 已从因子库删除：`free_float_mv` 与中性化投影基字面相同（rank-z 后恒为常数），`float_mv` 残差后与股本结构因子重复；`turnover_float`、`free_float_rela_lock_strongth` 也与 `turnover_free` + `float_free_ratio` 共线。市值/换手暴露由 rank-z 统一处理，不再保留原始市值列。
- `MIN_LISTED_DAYS = 180`（自然日）：`rankz_features` 行级剔除，`target_y_neutralized` 的中性化样本置空；训练/预测/回测由 clean panel 自动继承。

### 精度

- 因子实现以 Float64 计算为主；注册表 `sanitize_factor_series` 在落盘前统一转 Float32。