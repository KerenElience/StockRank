# CLAUDE.md

你是这个仓库的资深维护者。依据下方内容对StockRank项目进行维护与升级迭代，协助开发者完成代码编写、链路流程的探讨、以及对应的金融知识。

## 项目定位

A 股沪深主板日频多因子选股研究。主链路：

```text
付费源 CSV → DuckDB 日线/状态库 → 原始因子面板（Parquet，按年分区）
→ 行业+市值中性化 rank-z（clean panel）→ 中性化+逆高斯标签
→ LightGBM / XGBoost / CatBoost（单次训练、滚动训练、Optuna 调参）
→ 日频组合回测、Barra 归因与图表
```

硬约束：

- 只做沪深主板：股票代码前缀 `600/601/603/605/000/001/002/003`；剔除创业板（300/301）、科创板（688）、北交所。
- 前视零容忍：特征只能使用 t 日收盘可得的信息；标签在 t+1 开盘入场。
- 风格中性化：特征与标签使用同一投影基 `[行业哑变量 | log(cap)]`。

历史决策、消融实验与踩坑记录见 `devlog.md`（本地文件，不入 git）；改动相关模块前先扫一眼对应日期。

## 运行环境

- Windows + Python 3.12，固定解释器 `e:/code/venv/Scripts/python.exe`；所有命令从仓库根目录执行。
- 没有 pytest / CI / 构建系统。改动后的最低验证：
  - `e:/code/venv/Scripts/python.exe -m py_compile <改动的 .py>`
  - 用 `--limit-dates` / `--limit-stocks` 或小日期窗口做一次针对性 CLI 试算，不要动全量面板。
- 路径常量集中在 `conf.json`，由 `scripts/data/parse.py` 读取并导出 `ORIGIN_DB`、`STATUS_DB`、`RAW_PAENL`、`CLEAN_PANEL`。不要在脚本里硬编码 `data/` 路径。
- `.gitignore` 忽略 `data/*`、`runs/*`、`devlog.md`；数据和训练产物不入库。
- `requirements.txt` 是历史清单，未覆盖绘图/加速依赖（matplotlib、seaborn、numba 等）；以现有 venv 为准，不要直接用它重建环境。

## 常用命令

### 数据层

```bash
# 付费源日线 CSV → DuckDB
e:/code/venv/Scripts/python.exe scripts/data/localbuild_database.py \
    --db-path data/ohlcv_origin.duckdb --csv-path data/new

# 行业映射与回填
e:/code/venv/Scripts/python.exe scripts/data/industry.py tdx-map
e:/code/venv/Scripts/python.exe scripts/data/industry.py fetch-listed
e:/code/venv/Scripts/python.exe scripts/data/industry.py fetch-delisted
e:/code/venv/Scripts/python.exe scripts/data/industry.py apply

# 停牌 / ST / 涨跌停
e:/code/venv/Scripts/python.exe scripts/data/build_suspend.py --since <上一交易日>
e:/code/venv/Scripts/python.exe scripts/data/build_isst_from_csv.py
e:/code/venv/Scripts/python.exe scripts/data/price_limit.py --out data/price_limit.parquet
```

`st_daily` 与 `price_limit` 按全 A 计算，不在构建阶段做主板过滤；回测/标签等使用处在读取时再按 `mainboard_sql()` 过滤。

### 特征面板

```bash
# 原始面板：rawpanel_by_year/year=YYYY/YYYY.parquet
e:/code/venv/Scripts/python.exe scripts/data/build_feature_panel.py \
    --column-config train_columns.json
e:/code/venv/Scripts/python.exe scripts/data/build_feature_panel.py \
    --incremental --column-config train_columns.json

# 行业+市值中性化 rank-z：cleanpanel_by_year/year=YYYY/YYYY.parquet
e:/code/venv/Scripts/python.exe scripts/sl/rankz_features.py \
    --column-config rankz_columns.json
e:/code/venv/Scripts/python.exe scripts/sl/rankz_features.py \
    --incremental --column-config rankz_columns.json
```

`build_feature_panel.py` 读取 `column-config` 的 `drop` 字段（跳过计算）；`rankz_features.py` 读取 `pass_cols` / `pass_prefix`（跳过 rank-z、原样透传）。

### 标签

```bash
e:/code/venv/Scripts/python.exe scripts/sl/target_y_neutralized.py \
    --out data/target_y_neutralized.parquet
```

默认生成 `ret_D`、`y_excess_D`、`gaussian_rankD`，`D ∈ [3, 5, 10, 15, 20]`。

### 训练

单次训练（默认训练窗 `2016-01-01 ~ 2022-12-04`，验证窗 `2023-01-20 ~ 2024-12-31`）：

```bash
e:/code/venv/Scripts/python.exe scripts/sl/lgb_train.py \
    --target data/target_y_neutralized.parquet \
    --target-col gaussian_rank10 \
    --out runs/sl/lgb_base

e:/code/venv/Scripts/python.exe scripts/sl/xgboost_train.py \
    --target data/target_y_neutralized.parquet \
    --target-col gaussian_rank10 --out runs/sl/xgb_base

e:/code/venv/Scripts/python.exe scripts/sl/catboost_train.py \
    --target data/target_y_neutralized.parquet \
    --target-col gaussian_rank10 --out runs/sl/cat_base
```

三个脚本共用 `scripts/sl/train_common.add_common_args`，可用 `--train-start/--train-end/--val-start/--val-end` 覆盖默认窗口；`run_experiment` 会断言 `val_start > train_end`。

三个脚本也都支持 `--params-json <file>`。JSON 中缺省轮数时会回落到 CLI：LGB 用 `--num-iterations` 控制 `num_boost_round`，XGB 回落到 `n_estimators`，CatBoost 回落到 `iterations`；早停仍由 `--early-stopping-rounds` 控制（XGB/CatBoost JSON 里的 `early_stopping_rounds` 作为兜底）。

滚动训练（expanding/sliding、week/month/quarter/half/year）：

```bash
e:/code/venv/Scripts/python.exe scripts/sl/rolling_train.py \
    --model lgb \
    --target data/target_y_neutralized.parquet \
    --target-col gaussian_rank5 \
    --params-json <params.json> \
    --period quarter --oos-start 2020-01-01 --oos-end 2026-11-01 \
    --out runs/roll_lgb
```

Optuna 调参：

```bash
e:/code/venv/Scripts/python.exe scripts/sl/bayesian_opt.py \
    --model lgb \
    --target data/target_y_neutralized.parquet \
    --target-col gaussian_rank10 \
    --n-trials 60
```

`--stage search|final|all` 控制搜索与最终训练是否分进程；CV 只使用 `TRAIN_EFF` 内的 expanding folds（默认验证年 2019–2022）。

### 评估与回测

```bash
# IC 指标 + 默认缓冲调仓组合绩效
e:/code/venv/Scripts/python.exe scripts/sl/eval.py \
    --predictions runs/sl/lgb_base/predictions.parquet \
    --target data/target_y_neutralized.parquet \
    --target-col gaussian_rank10 --hold-days 10

# 多模型预测融合（按日 rank 等权平均）
e:/code/venv/Scripts/python.exe scripts/sl/blend_predictions.py \
    --runs runs/lgb_a runs/lgb_b --out runs/blend_ab

# 训练/回测全套图表
e:/code/venv/Scripts/python.exe scripts/sl/plot_run.py --run runs/roll_lgb

# 调仓参数对比、Barra 组合、Barra 风险模型
e:/code/venv/Scripts/python.exe scripts/sl/strategy_sweep.py \
    --predictions runs/roll_lgb/predictions.parquet
e:/code/venv/Scripts/python.exe scripts/sl/barra_portfolio.py buffer --run runs/roll_lgb
e:/code/venv/Scripts/python.exe scripts/sl/risk_model_barra.py
```

## 架构

### 数据层

- `data/ohlcv_origin.duckdb`：日线原始库，主表 `stock_daily`（未复权价格 + `adj_factor`、`pct_chg`、`volume`、`amount`、股本、估值、`industry_lvl2`、`leaf_industry`）。
- `data/share_status.duckdb`：状态库，主表 `st_daily`（`isST`、`suspend`）。
- 计算产物全部写 Parquet，按年分区 `year=YYYY/YYYY.parquet`；训练与评估都按年扫描，避免整表物化。

### 因子库

- `src/factors/registry.py` 是因子唯一注册表，三个子库：`alpha101`、`gtja191`、`custom/fund79`。
- 每个因子是一个 `FactorEntry`：`id`、`impl(df) -> pl.Series`、方向、类别、描述。批量文件在 import 时调用 `register_*` 完成注册；`build_feature_panel.registered_factor_ids()` 通过 import 触发注册。
- `register_*` 会自动把 `impl` 包一层 `sanitize_factor_series`：浮点列 `±inf/NaN → null`，有限值裁剪到 `±1e6`，最后统一转 `Float32`；非浮点标记列不做裁剪，只转 `Float32`。
- 因子实现约定：接收已派生的日线面板，返回与面板行对齐的 `Series`；不要在因子内部读取数据库。

### 原始因子面板

`scripts/data/build_feature_panel.py`：

- `MarketLoader.CONTRACT` 从 `stock_daily` 取数并派生：复权 OHLC（`× adj_factor`）、`returns = pct_chg / 100`、`volume / 10`（千手 → 万手）、`vwap = amount / volume`、`advN`（5–180 日）。
- 只保留沪深主板且 `industry` / `sub_industry` 非空的股票。
- 因子按 `--batch-cols`（默认 10）列一批计算，每批写临时 Parquet，最后由 `YearPartitionMerger` 按行对齐横向拼接，写成年分区。
- 增量模式：从旧面板最后日期之后开始，向前回补 `--warmup-dates`（默认 450）个交易日预热滚动窗口；只追加新日期行。
- `--limit-dates` / `--limit-stocks` 是试算开关，必须配合 `--out` 指向临时目录，防止覆盖正式面板。

### rank-z clean panel

`scripts/sl/rankz_features.py`：

- 按交易日独立处理。对每个因子列，取有效截面（cap > 0、行业非空、因子非空），用 `[行业哑变量 | 标准化 log(cap)]` 的 QR 正交基回归取残差，再把残差转为截面分位 `(rank/N - 0.5) * 2`，落在 `[-1, 1]`。
- 单日有效股票少于 `--min-stocks`（默认 300）的截面不产出。
- `pass_cols` / `pass_prefix` 指定的列不参与变换；其中浮点透传列也必须经过 `sanitize_factor_series`，否则同一个 Parquet 内会混有 Float64 与 Float32 列。
- 输出按年分区；`--single-file` 时合并为单文件。`--incremental` 只处理存量最后日期之后的交易日，并与存量拼接。

### 标签

`scripts/sl/target_y_neutralized.py`：

- t+1 开盘买入，t+1+D 开盘卖出：`y = log(open_adj[t+1+D] / open_adj[t+1])`。
- 超额收益减去等权市场基准；按日对 `[行业哑变量, log(cap)]` 做线性中性化（FWL：先组内去均值，再回归 `log(cap)`），与 rank-z 的投影基一致。
- 中性化后的收益做截面 rank，再转逆高斯；输出 `ret_D`、`y_excess_D`、`gaussian_rankD`。
- 停牌与涨跌停按 `st_daily.suspend` 和 `price_limit.parquet` 处理；不完整的前瞻窗口不生成标签。
- `scripts/sl/target.py` 是旧口径（按行业 + 市值桶分组去均值），当前流程使用 `target_y_neutralized.py`。

### 训练栈

`scripts/sl/train_common.py`：

- `Split` 是统一数据容器：`key`（`trade_date, stock_code`）、`x`（float32 矩阵）、`y`、`feature`；`release()` 释放大数组。
- `load_slice()` 扫描年分区 → 按日期过滤 → 可选关联 `extra_panel` → 可选 `drop_null_label`（semi join 下推）→ 按年预分配 C 连续 `np.float32` 矩阵，避免 pandas/polars 中间宽表。
- `run_experiment()` 解析训练/验证窗口、断言 `val_start > train_end`、训练、预测、调用 `eval.evaluate()`，写出 `predictions.parquet`、模型文件、`results.json`。
- 默认窗口常量：`TRAIN_EFF = (2016-01-01, 2022-12-04)`，`VAL_EFF = (2023-01-20, 2024-12-31)`。验证只使用 `VAL_EFF`，或用户通过 `--val-start/--val-end` 指定的窗口；不额外测试其他固定时段。

`scripts/sl/model_adapters.py`：

- `LGBAdapter` / `CatBoostAdapter` / `XGBAdapter` 提供统一接口：`suggest_params`、`build_train_pool`、`build_valid_pool`、`fit`、`predict`、`best_iter`。
- 三种模型的 Dataset/Pool/QuantileDMatrix 会跨 trial 复用，避免每次 Optuna trial 重新量化。

`scripts/sl/bayesian_opt.py`：

- `ExpandingFolds` 按 `--val-years`（默认 2019–2022）切连续前缀，purge 宽度默认 `2 × hold_days` 个交易日。
- 只使用训练窗口内数据做 CV；`VAL_EFF` 不进入 objective。
- `CVDataset` 组合 `Split` 与各折 pool；搜索阶段与最终训练可用 `--stage` 分进程，避免两套数据同时驻留。
- `--storage sqlite:///runs/opt/bayes.db` + `load_if_exists=True` 支持中断续跑；最终用 top-k × `--final-seeds` 在全量训练窗重训。

`scripts/sl/rolling_train.py`：

- `PeriodPlan` 按 week / month / quarter / half / year 切 OOS 周期；`--mode expanding|sliding` 控制训练窗；每个窗口前 purge `2 × hold_days` 个交易日。
- `--valid-days > 0` 时从训练窗尾部切验证段做早停，测试集再跳过 purge；否则固定轮数。
- 多 seed 预测先按日 rank 归一化再取均值，输出拼接后的 `predictions.parquet`、`models/` 和 `results.json`。

### 评估与回测

- `scripts/sl/eval.py`：`daily_rank_ic` 按日计算 Spearman IC，`ic_summary` 给出 IC 均值、ICIR、t 值、胜率；`evaluate()` 额外跑默认组合回测。
- `scripts/sl/backtest.py`：`BufferScheme` 默认 top-k=50、缓冲阈值 0.90/0.65、市值区间 `[-0.60, 0.60]`（clean panel 的 `float_mv`，已 rank-z 到 `[-1, 1]`）、单边成本 0.0015（成本按 `turnover * cost_rate * 2` 计双边）、20 日趋势降仓。行业配额约束已移除。`ReturnLoader` 按交易日网格重建复权开盘价，停牌/退市日 ffill 且收益记 0，收益统一为简单收益；`BufferScheme` 只用信号日已知的 `buyable` 标记选股，`Backtester` 在下一交易日按 `buyable`/`sellable` 模拟成交并记录实际权重。`Backtester` 输出换手、持仓、净值、超额与满仓等权市场 `benchmark` 列，另支持 `vol_target`、`dd_trigger`、`rebuy_return` 与 `trend_min_days`；overlay 使用滞后一期已实现的 NAV/收益，默认关闭。`net_excess` 是按实际仓位缩放的市场基准下的主动收益（用于 IR / 超额），`benchmark` 是满仓买入持有的等权市场（用于净值/回撤展示与市场状态划分）。
- `scripts/sl/plot_run.py`：读取 run 目录，生成净值/回撤、行业构成、IC/ICIR/IR、因子漂移、十分组收益、Barra 暴露与归因、换手成本等图表。
- `scripts/sl/risk_model_barra.py` + `scripts/sl/barra_portfolio.py`：Barra 风格风险模型与均值-方差组合优化回测。实测在当前 alpha 上，`inv_vol` / `minvar` / `meanvar` / Black-Litterman 加权都会明显稀释收益，组合层风控以等权缓冲为主，仓位缩放只作为可选开关。
- `scripts/sl/strategy_sweep.py`：对比不同缓冲阈值、持仓数与多来源分数融合。

## 关键约定与常见坑

### 前视与日期

- 特征只使用 t 日收盘可得数据；标签 t+1 开盘入场。Barra 暴露同样只使用 t 日收盘前可知数据。
- 训练/验证窗口有重叠检查：`val_start` 必须晚于 `train_end`。
- `hold_days` 必须与 `target_col` 匹配（例如 `gaussian_rank10` ↔ 10 日）；回测/评估的 `--hold-days` 也要一致。

### 精度

- 因子实现以 Float64 计算为主；注册表 `sanitize_factor_series` 在落盘前统一转 Float32。
- 同一面板内不要混用 Float32 与 Float64：Polars `to_numpy()` 会把混合数值列提升为共同超类型，`load_slice` 的 float32 预分配会因此多一次大拷贝，严重时 OOM。
- 任何跳过 rank-z 的浮点透传列都必须走 `sanitize_factor_series`；Int8/Int64 标记列不要走该函数，避免被转成 Float32。
- 磁盘上历史 raw panel 可能是旧版 Float64 产物；全量重建或增量追加前先用 `collect_schema()` 核对，必要时重新全量构建。

### column-config 语义不同

- `build_feature_panel.py`：读 `drop`（不计算这些因子）。
- `rankz_features.py`：读 `pass_cols` / `pass_prefix`（不做 rank-z，原样透传）。
- 训练/评估的 `load_column_config`：读 `drop` / `drop_prefix`（从特征矩阵中排除）。
- `train_columns.json` 与 `rankz_columns.json` 不能互换使用。

### CV 与调参

- 只用 expanding folds，不做对称 K-fold（会让训练集包含未来）。
- purge 默认 `2 × hold_days` 个交易日；改 `hold_days` 必须重跑 CV。
- `VAL_EFF`（2023–2024）不得用于超参搜索或 trial 筛选；搜索只看训练窗口内的折。
- `bayesian_opt` 的搜索与最终训练默认分进程（`--stage search` / `--stage final`），避免 CV 数据与全量数据同时驻留。

### 增量与全量

- 优先全量重建。增量更新对跨全序列累积的因子不可靠（`gtja_143` 因此已从因子库剔除），且浮点累加会带来 1e-3 量级漂移。
- 原始面板增量会回补 450 个交易日预热；`rankz` 增量只处理存量最后日期之后的数据。
- 增量追加要求新输出列集与存量完全一致；列不一致时脚本会直接报错并要求全量重建。

### 内存

- 原始面板按因子列批计算（`--batch-cols`），按年合并写盘；不要一次性加载全量宽表。
- `train_common.load_slice` 按年预分配 C 连续 float32 矩阵；`Split.release()` 及时释放训练/验证数组。
- 训练脚本 `--n-jobs` 默认多为 `-1`（全部核心，`rolling_train.py` 默认 16）；内存紧张时先降 `--batch-cols` 或 `--n-jobs`。

### 遗留与易误用文件

- `README.md` 的命令路径有历史遗留（根目录脚本名）；以本文件中的 `scripts/data/...`、`scripts/sl/...` 路径为准。
- `src/data_loader.py` 是 AurumQ RL 遗留加载器（`ts_code` schema），当前因子/训练链路不使用(已删除)。
- `scripts/sl/purged_k_fold.py` 当前未被调用；CV 实现在 `bayesian_opt.ExpandingFolds`。
- `scripts/sl/valuation_features.py` 的估值/股本/股息因子已并入 `src/factors/custom/fund79.py`，不再单独生成 `valuation_limit.parquet`。
- `scripts/sl/target.py` 是旧标签口径；当前使用 `target_y_neutralized.py`。
- `scripts/deprecated/` 是归档目录，不要在新流程中引用。
- 单模型训练可用 CLI 超参，也可传 `--params-json`（lgb/xgb/cat 三个脚本均支持）。
