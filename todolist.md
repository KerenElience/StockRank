# 三模型贝叶斯调优 Todo

范围：LightGBM / CatBoost / XGBoost 的超参搜索。
前置：`lgb_train.py` / `catboost_train.py` / `xgboost_train.py` 已统一重构到 `scripts/sl/train_common.py`。

---

## 0. 清理失效脚本

- [x] `scripts/sl/bayesian_opt.py` 已按本清单重写，支持 `--model lgb|cat|xgb`
- [ ] `scripts/sl/xgb_cb_grid.py` 指向已删除的 `path2_train_*_streaming.py`；grid 已弃用，确认后删除
- [ ] `scripts/sl/lgb_grid.py` 指向不存在的 `path1_train.py`，并引用已移除的 `--limit-weight`；同上

---

## 1. 折方案（先定，其余全部依赖它）

- [x] expanding 折实现在 `bayesian_opt.ExpandingFolds`（按交易日索引切连续前缀，零拷贝）。
      `purged_k_fold.PurgedKFold` 未改，它按行索引返回，与这里不共用
- [x] purge 宽度跟着 `--hold-days` 走：默认 `2 × hold_days` 个**交易日**。
      改 `--hold-days` 必须重跑 CV，否则 purging 不足会虚抬分数
- [x] 采用 4 折 expanding：验证 2019 / 2020 / 2021 / 2022，训练窗口 2016–2018 … 2016–2021
- [x] 确认 VAL_EFF(2023-01-20 ~ 2024-12-31) / H1 / H2 完全不进入 CV
- [ ] 落盘每折 OOF 预测（2019–2022），后续做 ensemble 权重时直接复用

折方案对比（日度 IC std 按 0.08 估）：

| 方案 | 验证天数 | IC 均值 SE | 训练成本(×全量) | 训练方向 |
|---|---|---|---|---|
| 单 split（2016–21 训 / 2022 验） | 240 | 0.0052 | 1.0 | 过去→未来 ✓ |
| 3 折 expanding（验 2020/21/22） | 720 | 0.0030 | 2.1 | ✓ |
| **4 折 expanding（验 2019–22）** | **1360** | **0.0022** | **2.6** | ✓ |
| 5 折对称 K-fold | 1700 | 0.0019 | 4.0 | 含未来 ✗ |
| 5 折 expanding（验 2018–22） | 1700 | 0.0019 | 2.9 | ✓ |

---

## 2. 目标函数

- [x] 只用 `daily_rank_ic` + `ic_summary`，不用 `evaluate()`。
      `evaluate()` 里的 top50 净超额由 50 只股票决定、方差极大，且要跑分组回测和换手，成本高一个数量级
- [x] 4 折日度 IC **拼接成一条序列**后再算 ICIR，不是各折 ICIR 取平均
- [x] 每折 IC 分别记入 `trial.set_user_attr`，排序时用「折间符号一致性」做 tie-breaker
- [x] 目标口径与正式训练完全一致：同一 `column_config` 剔除规则、同一 `drop_null_label`、同一特征顺序
- [x] H1/H2 指标可以记录，但不得进入 objective 或用于筛选 trial

---

## 3. 搜索空间

### LightGBM

- [ ] `num_leaves` 15–127
- [ ] `learning_rate` 0.01–0.05（log）
- [ ] `min_data_in_leaf` 200–5000（log）
- [ ] `feature_fraction` 0.3–0.9
- [ ] `bagging_fraction` 0.5–0.9，`bagging_freq` 固定 5
- [ ] `lambda_l1` 1e-3–10（log）、`lambda_l2` 1e-2–100（log）
- [x] `max_bin` 固定（`--max-bin`，默认 255）。它与预构建的 Dataset 绑定，不能进搜索空间

### CatBoost

- [ ] `depth` 4–10
- [ ] `learning_rate` 0.02–0.1（log）
- [ ] `l2_leaf_reg` 1–30（log）
- [ ] `random_strength` 1e-3–10（log）
- [ ] `bagging_temperature` 0–5
- [x] `border_count` 固定（`--max-bin`，默认 254），理由同 LightGBM 的 `max_bin`
- [ ] `rsm` 0.3–1.0（仅 CPU 生效）
- [ ] `grow_policy` 先固定 `Depthwise` 再比较，默认 `SymmetricTree` 在 5M 行 × 363 列上明显更慢

### XGBoost

- [ ] `max_depth` 4–9
- [ ] `min_child_weight` 50–2000（log）
- [ ] `subsample` 0.5–1.0、`colsample_bytree` 0.3–0.9
- [ ] `reg_lambda` 1–100（log）、`reg_alpha` 1e-3–10（log）
- [ ] `gamma` 0–5
- [x] `max_bin` 固定（`--max-bin`，默认 256）

### 轮数不进入搜索空间

- [ ] `learning_rate` 与 `num_boost_round` 可互换，同时搜会让 TPE 在等价方向上浪费试验
- [ ] 固定 `num_boost_round` + `early_stopping=50`，把 `best_iteration` 记入 `trial.set_user_attr`
- [ ] 按 `best_iteration` 的中位数确定正式训练的固定轮数

---

## 4. 工程实现

- [x] 数据只加载一次：在一个进程内缓存各折 numpy 矩阵，不要每个 trial 重跑 `load_slice`
- [x] 预构建并跨 trial 复用：
      LightGBM `Dataset` / XGBoost `xgb.QuantileDMatrix` / CatBoost `Pool(...).quantize()`；
      按训练集降序构建，压低峰值
- [x] 接入剪枝回调。venv 里没有 `optuna-integration`，三个回调改为自写，仍配合 `MedianPruner`
- [x] Optuna 用 `storage="sqlite:///runs/opt/bayes.db"`、`load_if_exists=True`，支持中断续跑
- [x] 搜索阶段单 seed；top-k 再用 `--final-seeds` 在**全量数据**上重训
- [x] `study.trials_dataframe()` 落盘为 `trials.csv`，另有 `trials.json` / `best_params.json`
- [x] 搜索与最终训练分进程执行（`--stage search|final|all`），避免 CV 数据与全量数据同时驻留

---

## 5. 执行节奏

- [x] 阶段 1 搜索：LightGBM 60 trial（TPE 建议 ≥ 10 × 维度数）；XGBoost / CatBoost 先做 20–30 trial 窄范围
- [x] 阶段 2 复核：top-5 × 3 seed，全量训练窗口
- [ ] 阶段 3 终选：top-3 × 3 seed，此时才第一次看 H1/H2
- [ ] 搜索阶段把 `learning_rate` 固定在 0.05、`num_boost_round=300` + 早停 30，只搜容量与正则；
      `lr` 在缩小后的范围单独做一维扫描

成本估算：单 trial ≈ 2.6 次全量训练。全量 500 轮按 8 分钟计，LightGBM 60 trial ≈ 21 h，
加早停和剪枝后 ≈ 6–8 h。三个模型全做接近 3 天。

---

## 6. 禁止事项

- [x] 不在 VAL_EFF 上调参又在 VAL_EFF 上汇报
- [x] 不用同一份验证集同时做早停、选参和汇报
- [x] 不使用对称 K-fold 做选参（训练集含未来，与实盘方向相反）
- [x] 不对 CatBoost 传 `early_stopping_rounds=False`（1.2.10 报 `Can't parse parameter "wait_iterations"`），
      只在 > 0 时把该键放进 params
- [x] 不把 `num_leaves` 开到 255、`min_data_in_leaf` 开到 20 —— 那是小数据配置
- [x] 不用 `top50 net excess return` 排序 trial

---

## 7. 内存

- [x] `train_common.load_slice` 改为按年预分配到 C 连续 float32 矩阵。
      2016–2022 全量 RSS 由 12.1 GB 降到 10.1 GB，且 LGB / XGB 不再为 F 序数组额外复制一份（此前 4.2 GB）
- [x] `drop_null_label` 的空标签过滤下推到 lazy 计划（semi join），省掉一次整表过滤复制
- [x] `cleanpanel_by_year` 峰值约为特征矩阵的 2 倍将输出数据改为float32。

---

## 8. 可视化指标

现有 7 张图由 `scripts/sl/plot_run.py` 生成：净值/日收益/回撤、行业构成、IC/ICIR/IR、
因子漂移、仓位、IC 期限结构、10 日清仓轮换。以下为待补项，计算函数落在 `utils/metric.py`，
绘图函数落在 `utils/plots.py`，编排接入 `plot_run.py` 的 `FIGURES`。

### 8.1 选股质量

- [x] **十分组收益柱 + 分位收益漂移**。IC 只证明相关性，分组才证明排名的单调性与尾部有效性；
      A 股常见毛病是中间组乱、只有头尾有效。直接按模型 score 分位与标签 ret_D 均值统计
- [x] **分组收益时序热力图**。定位多空失效时段，与 `03_ic.png` 的负 IC 段对齐
- [x] **十分位多空价差（非重叠 D 日）**。score 已按日 rank 归一化，分布本身没有漂移信息；
      用标签 ret_D 每个非重叠 D 日区间统计一次十分位多空价差，观察映射随时间的衰减
- [x] **IC × 市场状态切片**。按上涨/下跌/震荡三档分组看 IC 与胜率，回答「该降仓还是根本不该买」。
      市场状态由 `frame["net"] - net_excess` 还原，与日 IC 均已具备
- [x] **score 自相关衰减**。1/5/10/20 日 rank 自相关，给出换手下限；
      用于判断实测 5.42%/day 是模型属性还是缓冲参数过松

### 8.2 风险与归因

- [x] **Barra 风格暴露时序**。11 个风格暴露的漂移带。当前只知截面值（Size −1.674、
      NonlinearSize −2.336），无从判断稳定性。需跑 `scripts/sl/risk_model_barra.py`，约数分钟
- [x] **收益归因堆叠面积**。行业/市场 −0.52%、风格 19.62%、特异 6.51% 的时序版本；
      特异收益是否逐年衰减，是判断 alpha 是否尚存的直接证据。同上
- [x] **滚动夏普与超额净值**。`03_ic.png` 有滚动 IR，但净值层面缺稳健性视图。数据现成
- [x] **月度收益热力图（年 × 月）**。盈亏集中度比累计曲线诚实。数据现成

### 8.3 交易与成本

- [x] **逐日换手率 + 累计成本侵蚀**。成本 4.10%/年，但无时序，看不出哪段时间在空转。
      `frame` 已含 turnover
- [x] **成本敏感度曲线**。费率 0–30bp 扫描，净年化如何变化，给出可容忍的执行劣化上限。
      由毛利 − 换手 × 费率直接推得
- [x] **持仓流动性分位**。top50 的成交额在全市场的分位，估算资金容量。`stock_daily` 含 amount

### 8.4 训练健康度

- [x] **各期模型验证集 IC 随训练期变化**。滚动训练是否退化，比因子重要性排名更有诊断力
- [x] **特征 gain 绝对值**。现有 `04_factor_drift.png` 只画 rank；
      rank 稳定而 gain 整体塌缩意味着模型在吃噪声

### 8.5 优先级

只补三张时按此顺序：**十分组收益**（模型是否有效的证据缺口）、**Barra 归因堆叠**
（收益是否为运气）、**换手成本时序**（成本能否扛住）。

### 8.6 已排除

- [x] 桑基图：试过，其他类占 66%，竖向条纹与交叉带不可读，已改为条形比例图
- [x] 雷达图：11 维风格读不出趋势
- [x] 双轴图：一律不用，两种量纲拆成两张图或指数化到同一基期
