# Barra 风险模型：CNE5 实现差异

模型实现见 [barra_model.py](barra_model.py)，组合优化见 [barra_portfolio.py](barra_portfolio.py)。

## 1. 模型与收益口径

$$r_{i,t} = \beta_i f_{m,t} + \sum_{s=1}^{10} X_{i,s,t-1} f_{s,t} + \sum_{k=1}^{K} I_{i,k} f_{k,t} + \varepsilon_{i,t}$$

- 截面 WLS 权重：$w_i = \text{cap}_i$（总市值）。
- 暴露：$X_{i,t-1}$ 只使用 $t-1$ 日收盘前可得信息；$f_t$ 由 $t$ 日截面暴露对 $t+1$ 日收益回归。
- **收益口径差异**：本实现为 open-to-open
  $$r_{i,t} = \frac{P^{open}_{i,t+1}}{P^{open}_{i,t}} - 1$$
  与回测 $t+1$ 开盘入场一致；CNE5 原始实现为 close-to-close。停牌日开盘价前值填充。

## 2. 风格因子

| 因子 | 本实现 | 与 CNE5 的差异 |
|---|---|---|
| **Beta** | 252 日 EWMA（半衰期 63）加权市场模型：$\beta_i = \frac{\mathrm{Cov}_w(r_i-r_f,\, r_m-r_f)}{\mathrm{Var}_w(r_m-r_f)}$；$r_m$ 市值加权；至少 120 obs | 收益口径 open-to-open |
| **Momentum** | $\mathrm{RSTR}_i = \frac{\sum_{k=0}^{503} 2^{-k/126}\,[\ln(1+r_{i,t-22-k})-\ln(1+r_{f,t-22-k})]}{\sum_{k=0}^{503} 2^{-k/126}}$；有效观测 $\ge 0.7\times 504$ | 同 CNE5（504 日、滞后 21 日、半衰期 126） |
| **Size** | $\ln(\text{cap})$，$\text{cap}=\text{close}\times\text{total\_share}$ | 同 CNE5 |
| **NonlinearSize** | $\mathrm{NLSIZE}=z\big(\mathrm{orth}(\tilde{\mathrm{Size}}^3,\tilde{\mathrm{Size}})\big)$，$\tilde{\mathrm{Size}}$ 已标准化，orth 为市值加权 WLS 残差 | 同 CNE5 |
| **EarningsYield** | $\mathrm{EY}=\frac{0.11\,z(\mathrm{ETOP})+0.21\,z(\widehat{\mathrm{CETOP}})}{0.32}$；$\mathrm{ETOP}=1/pe_{ttm}$（亏损/缺失用 $\text{close}/\mathrm{eps}_{TTM}$ 回填，可为负）；$\widehat{\mathrm{CETOP}}=\frac{\mathrm{CFO/OR}\times\mathrm{MBRevenue}}{\text{cap}}$ | CNE5：$0.68\,\mathrm{EPIBS}+0.11\,\mathrm{ETOP}+0.21\,\mathrm{CETOP}$；EPIBS 不可得，CETOP 用现金流收益率代理，按 0.11:0.21 归一 |
| **ResidualVol** | $0.74\,\mathrm{DASTD}+0.16\,\mathrm{CMRA}+0.10\,\mathrm{HSIGMA}$，组合后对 Beta 正交 | 同 CNE5 权重 |
| ├ DASTD | 252 日 EWMA（半衰期 42）加权标准差，至少 120 obs | 同 |
| ├ CMRA | $Z_m=\sum_{j=1}^{21m}\big(\ln(1+r_{i,t-j})-\ln(1+r_{f,t-j})\big),\ m=1..12$；$\mathrm{CMRA}=\max_m Z_m-\min_m Z_m$ | 同 |
| └ HSIGMA | Beta 回归残差的 EWMA 波动（252 日、半衰期 63） | 同 |
| **Growth** | $\mathrm{Growth}=\frac{0.47\,z(\mathrm{SGRO})+0.24\,z(\mathrm{EGRO})}{0.71}$；$\mathrm{SGRO}=\frac{\mathrm{slope}_{5y}(\mathrm{MBRevenue}/\mathrm{totalShare})}{\overline{\mathrm{MBRevenue}}}$，$\mathrm{EGRO}=\frac{\mathrm{slope}_{5y}(\mathrm{eps})}{\overline{\mathrm{eps}}}$ | CNE5 另有 $0.18\,\mathrm{EGIBS}+0.11\,\mathrm{EGIBS}_s$（分析师预期不可得）；无 `growth_cne5` 时回退 `growth_5y`，再无回退 $\mathrm{ROE}_t/\mathrm{ROE}_{t-252}-1$ |
| **BookToPrice** | $\mathrm{BTOP}=1/pb$，保留符号 | 同 |
| **Leverage** | $\mathrm{BE}=\text{cap}/pb,\ \mathrm{TA}=\mathrm{BE}\cdot\mathrm{A2E},\ \mathrm{TL}=\mathrm{LTA}\cdot\mathrm{TA}$；$\mathrm{MLEV}=\frac{\mathrm{ME}+\mathrm{TL}}{\mathrm{ME}}$，$\mathrm{DTOA}=\mathrm{LTA}$，$\mathrm{BLEV}=\frac{\mathrm{ME}+\mathrm{TL}}{\mathrm{BE}}$；$0.38\,z(\mathrm{MLEV})+0.35\,z(\mathrm{DTOA})+0.27\,z(\mathrm{BLEV})$ | TL 用总负债（含经营性负债）代理带息债务，未使用 `interestdebt`；MLEV/BLEV 为近似 |
| **Liquidity** | $\mathrm{STO}_n=\ln\sum_{j=0}^{n-1}\frac{V_{i,t-j}}{S_{i,t-j}}$，$n\in\{21,63,252\}$；$0.35\,z(\mathrm{STOM})+0.35\,z(\mathrm{STOQ})+0.30\,z(\mathrm{STOA})$ | 换手率 $S$ 用 `free_float_share`（CNE5 为浮动调整/总股本口径）；月度平均与窗口和在截面标准化后等价 |

诊断字段（不属于 CNE5 10 风格）：$\mathrm{EBIT/EV}=\frac{\mathrm{EBIT/OR}\times\mathrm{MBRevenue}}{\text{cap}+\mathrm{LTA}\cdot\mathrm{TA}}$；`interest_coverage` 为利息保障倍数 `ebit_to_interest`。

## 3. 截面标准化与回归

- 缩尾：$x'=\mathrm{clip}\big(x,\ \mathrm{med}-3\cdot1.4826\,\mathrm{MAD},\ \mathrm{med}+3\cdot1.4826\,\mathrm{MAD}\big)$（CNE5 为迭代 $3\sigma$）。
- 行业去均值：$x''_{i}=x'_{i}-\bar x'_{\text{ind}(i)}$；Beta、Size、NonlinearSize 用全市场均值。
- 标准化：$\tilde x_i=x''_i/\sigma_{\mathrm{eq}}(x'')$，$\sigma_{\mathrm{eq}}$ 为等权标准差；组合因子（EarningsYield、ResidualVol、Growth、Leverage、Liquidity）再标准化一次。
- 正交化：$\mathrm{NLSIZE}\perp\mathrm{Size}$、$\mathrm{ResidualVol}\perp\mathrm{Beta}$，均按市值加权 WLS 取残差。
- 行业零和约束：
  $$f_k=\hat f_k-\sum_{j=1}^{K} w_j\hat f_j$$
  其中 $w_j$ 为行业市值权重；因子协方差与风险投影使用 $K-1$ 个哑变量的满秩表示。

## 4. 因子协方差与特异风险

$$\Sigma = B F B^\top + \mathrm{diag}(\delta)$$

- **因子协方差 $F$**：EWMA 半衰期 `halflife=90`，Newey-West lag 2 自相关修正。
- **Eigenfactor 收缩**：$\lambda_j<\bar\lambda$ 时 $\lambda'_j=\lambda_j+0.5(\bar\lambda-\lambda_j)$，再整体缩放使 $\sum\lambda'=\sum\lambda$，$\lambda'_j\ge10^{-12}$。
- **VRA 近似**：
  $$\mathrm{stat}_t=f_t^\top F^{+}f_t,\quad s=\sqrt{\frac{\mathrm{mean}\big(\min(\mathrm{stat}_t,q_{99})\big)}{k}},\quad F'=\mathrm{clip}(s,0.5,2.0)^2\,F$$
- **特异方差**：
  $$\delta_i^{raw}=\mathrm{EWMA}_{h=45}(e_i^2),\quad \delta_i=w_i\delta_i^{raw}+(1-w_i)\,\mathrm{med}_{g(i)}(\delta^{raw}),\quad w_i=\frac{n_i}{n_i+40}$$
  $g(i)$ 为市值十分组，$n_i$ 为近 252 日有效残差数；有效观测不足时用组中位数。特异协方差仅对角项，行业共同风险已计入 $F$，不重复计入。

## 5. 数据限制与回退

| 项目 | 实现 |
|---|---|
| EPIBS / EGIBS / EGIBS_s | 分析师预期不可得 |
| 亏损股 P/E 回填 | 用最新年报 `eps_ttm`（Q4，报告间隔内滞后；`eps_ttm=0` 或缺失不填） |
| CETOP / SGRO / EGRO | 年报 TTM 口径 |
| 财务面板缺失 | Growth 回退旧 ROE 同比，Leverage 置空；生产运行应先构建 `financial_pit.parquet` |
| 无风险利率 | 3M SHIBOR（回退 1Y 定存），按 `risk_free.parquet` as-of |
| 窗口覆盖率 | 描述符至少 70% 有效观测；Beta 至少 120 obs |
| 精度 | 全程 float64 |

## 6. 参数

| 参数 | 值 |
|---|---|
| Beta 窗口 / 半衰期 / 最少观测 | 252 / 63 / 120 |
| Momentum 窗口 / 滞后 / 半衰期 | 504 / 21 / 126 |
| DASTD 半衰期 | 42 |
| CMRA 月数 / 月长 | 12 / 21 |
| ResVol 权重 | (0.74, 0.16, 0.10) |
| Liquidity 权重 / 窗口 | (0.35, 0.35, 0.30) / 21, 63, 252 |
| Leverage 权重 | (0.38, 0.35, 0.27) |
| 缩尾 | median ± 3·MAD |
| 特异方差半衰期 / 收缩 K | 45 / 40 |
| 因子协方差半衰期 | 90 |
| Eigen 收缩 / VRA 范围 | 0.5 / [0.5, 2.0] |
