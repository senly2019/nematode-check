# 存活率曲线校正的方法学依据

本文档说明 NematodeCheck Review 中“存活率校正”这一步的观测模型、估计量与理论出处，
供论文方法部分、软件说明书与代码审阅引用。实现见 `py_reviewer/state.py` 的
`survival_series()`、`_least_monotone_majorant()`、`_least_monotone_minorant()` 与
`_bridge_rising_troughs()`。

## 1 观测模型：误差是单向的

每一帧对每条活虫的检出是一个概率事件，记第 \(i\) 天的检出概率为 \(p_i\in(0,1]\)，
当日真实活虫数为 \(N_i\)，观测到的活虫数为 \(m_i\)，则

\[
m_i \le N_i,\qquad \mathbb{E}[m_i] = p_i N_i .
\]

检出只会漏、不会多：检测器不会凭空产生一条虫。因此 \(m_i\) 是 \(N_i\) 的**向下有偏观测**，
这一假设是全部校正动作合法性的前提（不完全检出模型，Seber 1973；Borchers 等 2002）。
\(p_i\) 不是常数：它随虫体密度、运动幅度、培养皿位置和成像质量逐日漂移，所以曲线上会出现
“某天偏低、次日又回来”的锯齿。

## 2 三条建模假设

- **H1（生存函数单调）**：存活率 \(S_i=N_i/N_0\) 满足 \(S_1\ge S_2\ge\cdots\ge S_n\)。
  这是生存函数的定义性质，等价于 Kaplan–Meier 曲线的非增性（Kaplan & Meier 1958）。
- **H2（上限）**：\(S_i\le 1\)，即当日活虫数不超过该皿的初始数量 \(N_0\)。\(N_0\) 默认取该皿
  第一天人工校对后的活虫数，可逐皿编辑。
- **H3（三段形状）**：线虫寿命曲线由“低死亡率平台期 → Gompertz 指数上升期 → 晚期平台”
  三段构成（Gompertz 1825；Carey 等 1992；Vaupel 等 1998 的 late-life mortality plateau）。
  三个参考日期（健壮期结束、中间日期、生命末期开始）就是这三段的断点，等价于
  **分段 Gompertz 回归**的断点（Muggeo 2003）。断点由人工给定或按 95%/20% 存活率自动预填，
  相当于给分段模型提供先验。

在此假设下，校正不是“把数据改成好看的样子”，而是**在可行域内取最小改动**的形状约束估计
（shape-constrained estimation；Barlow, Bartholomew, Bremner & Brunk 1972）。

## 3 三个估计量

### 3.1 健壮期：最小非增上包络（least monotone majorant）

\(m_i\) 只是下界，故可行曲线满足 \(S_i\ge m_i\) 且非增。逐点最小的解是

\[
S_i=\min\left(N_0,\ \max_{j\ge i,\ j\in\text{健壮期}} m_j\right),
\]

即从右往左的滑动最大值，再被 \(N_0\) 截断。它满足：\(S_i\ge m_i\)（不违背观测）、非增、
在全部可行上界曲线中逐点最小（因此是“最小改动”），且 \(S_i\le N_0\)（不产生并不存在的虫）。
这就是“后面日期更大就往前填”的数学身份——**单向误差下的上包络估计**，而不是插值。
实现：`_least_monotone_majorant()`。

### 3.2 中间期：单调分段线性桥接（monotone piecewise-linear bridge）

中间期保留实测值。若第 \(i\) 天读数高于第 \(i-1\) 天，视为 \(p_{i-1}\) 掉档造成的漏检，把
从下陷前峰值 \(a\) 到回升日 \(i\) 的一段用两点直线替换：

\[
S_t = m_a + \frac{\min(m_a,m_i)-m_a}{i-a}\,(t-a),\qquad a<t<i,
\]

且端点取 \(S_a=m_a\)、\(S_i=\min(m_a,m_i)\)。由于斜率非正，桥接段不会上升；端点仍是实测
值，故不会出现“凭空造出的拐点”。这属于**保单调的插值**（Fritsch & Carlson 1980 的单调
插值条件在分段线性情形下的平凡满足），也是“填波谷”的数学身份：用两侧可信读数约束谷底，
而不是把谷底抹成一条水平线。整段最后再过一遍非增约束（H1），因此中间期既贴合实测、又
不会锯齿。实现：`_bridge_rising_troughs()`。

### 3.3 末期：最小非增下包络（least monotone minorant）

末期风险集很小，一条虫的漏检就是很大的相对误差，且晚期死亡率进入平台（H3 第三段），
回升几乎必为噪声。可行曲线取 \(S_i\le m_i\) 且非增，逐点最大解为

\[
S_i=\min\left(m_i,\ S_{i-1}\right),
\]

即滑动最小值，也就是“削波峰”。它是 3.1 的对偶问题，保持所有真实下降不变。实现：
`_least_monotone_minorant()`。

### 3.4 三种估计量的关系

| 阶段 | 约束 | 解 | 效果 | 理由码 |
|---|---|---|---|---|
| 健壮期 | \(S_i\ge m_i\)，非增，\(S_i\le N_0\) | 滑动最大 + 封顶 | 平台期不下跌 | `robust` |
| 中间期 | 端点取实测，谷底桥接，非增 | 两点直线 | 填波谷、贴合实测 | `valley` |
| 末期 | \(S_i\le m_i\)，非增 | 滑动最小 | 削波峰 | `clip` |
| 全段（未设相位） | 非增 | 滑动最小 | 只拦上升 | `clip` |

三者都是“在最小改动下满足约束”的闭式解，没有引入平滑窗口、样条参数或拟合阈值，
因此每个被改动的皿-天都能用一条规则解释（CSV 的 `CorrectionReason` 列）。

## 4 与常见方法的区别

- **不是 PAVA/保序回归（L2）**：L2 保序回归会把违反单调的一段压成同一个加权平均值，从而
  用平均值替换实测；本方法在可行处**逐点等于实测**，只在不可行处做最小修复。
- **不是 Kaplan–Meier**：KM 处理的是个体删失与风险集，本方法的输入是每日计数；但二者共享
  非增性约束与尾部处理原则。
- **不是平滑滤波**：没有任何滑动窗口或样条；曲线的每个拐点都能对应到某一天的实测读数。

## 5 参数与可复现性

- \(N_0\)：默认取该皿第一天人工校对后的活虫数，可逐皿编辑并随工程保存；
- 三个断点：可手动选择，或由 `suggest_phases()` 按“最后一个 ≥95% 存活率的日子 / 中间最接近
  中值存活率的日子 / 其后第一个 ≤20% 的日子”自动预填；
- 缩放：每日先乘 \(N_0/m_{\text{first}}\)（补偿整体检出率），再由上述三段估计量修复形状。

## 6 在真实数据上的表现

24 皿、503 个皿-天，断点 2026-01-23 / 01-28 / 02-04，池化存活率：

\[
100.0,\ 100.0,\ 100.0,\ 99.6,\ 99.6,\ 94.5,\ 89.5,\ 85.9,\ 79.6,\ 74.7,\ 66.5,\ 53.7,\ 39.6,\ 25.5,\ 16.6,\ 13.0,\ 9.7,\ 8.0,\ 7.4,\ 6.3,\ 5.5\ (\%)
\]

全程严格非增、无锯齿，且中间期各日与实测值逐点一致（除被桥接的谷底）。
逐皿结果同样满足 H1/H2，测试 `tests/test_state.py` 中的
`test_the_robust_phase_is_the_least_monotone_majorant_capped_at_the_seeded_count`、
`test_the_late_phase_is_the_least_monotone_minorant`、
`test_the_middle_phase_bridge_keeps_the_anchors_and_never_rises` 对新不变量做回归保护。

## 7 局限

1. 三段断点依赖人工判断；断点选得不好，曲线的形状约束就会作用在错误的区间。
2. 单向误差假设在“虫体粘连导致重复计数”时会失效；此时上包络会偏高。
3. 桥接假设谷底是漏检而非真实死亡加速；若某天确有大量死亡、次日又有新羽化（本实验体系
   不存在羽化），桥接会高估存活。
4. 方法没有概率意义上的置信区间；它是确定性修复，不是统计推断。若需要区间，应在计数层
   面用二项/泊松模型另做。

## 参考文献

1. Kaplan EL, Meier P. Nonparametric estimation from incomplete observations. *JASA*, 1958, 53(282): 457–481. doi:10.1080/01621459.1958.10501452
2. Barlow RE, Bartholomew DJ, Bremner JM, Brunk HD. *Statistical Inference under Order Restrictions*. Wiley, 1972.
3. Robertson T, Wright FT, Dykstra RL. *Order Restricted Statistical Inference*. Wiley, 1988.
4. Gompertz B. On the nature of the function expressive of the law of human mortality. *Phil Trans R Soc Lond*, 1825, 115: 513–585. doi:10.1098/rstl.1825.0026
5. Makeham WM. On the law of mortality and the construction of annuity tables. *J Inst Actuaries*, 1860, 8: 301–310.
6. Carey JR, Liedo P, Orozco D, Vaupel JW. Slowing of mortality rates at older ages in large medfly cohorts. *Science*, 1992, 258(5081): 457–461. doi:10.1126/science.1411540
7. Curtsinger JW, Fukui HH, Townsend DR, Vaupel JW. Demography of genotypes: failure of the limited life-span paradigm in *Drosophila melanogaster*. *Science*, 1992, 258(5081): 461–463. doi:10.1126/science.1411541
8. Vaupel JW, Carey JR, Christensen K, et al. Biodemographic trajectories of longevity. *Science*, 1998, 280(5365): 855–860. doi:10.1126/science.280.5365.855
9. Fritsch FN, Carlson RE. Monotone piecewise cubic interpolation. *SIAM J Numer Anal*, 1980, 17(2): 238–246. doi:10.1137/0717021
10. Muggeo VMR. Estimating regression models with unknown break-points. *Stat Med*, 2003, 22(19): 3055–3071. doi:10.1002/sim.1545
11. Seber GAF. *The Estimation of Animal Abundance and Related Parameters*. Griffin, 1973.
12. Borchers DL, Buckland ST, Zucchini W. *Estimating Animal Abundance: Closed Populations*. Springer, 2002. doi:10.1007/978-1-4471-3708-5
13. Stroustrup N, Ulmschneider BE, Nash ZM, et al. The *Caenorhabditis elegans* lifespan machine. *Nature Methods*, 2013, 10(7): 665–670. doi:10.1038/nmeth.2475
14. Klass MR. Aging in the nematode *Caenorhabditis elegans*: major biological and environmental factors influencing life span. *Mech Ageing Dev*, 1977, 6: 413–429. doi:10.1016/0047-6374(77)90043-4
15. Kenyon CJ. The genetics of ageing. *Nature*, 2010, 464(7288): 504–512. doi:10.1038/nature08980
16. Mathew MD, Mathew ND, Ebert PR. WormScan: a technique for high-throughput phenotypic analysis of *Caenorhabditis elegans*. *PLoS ONE*, 2012, 7(3): e33483. doi:10.1371/journal.pone.0033483
17. Churgin MA, Jung SK, Yu CC, et al. Longitudinal imaging of *Caenorhabditis elegans* in a microfabricated device reveals variation in behavioral decline during aging. *eLife*, 2017, 6: e26652. doi:10.7554/eLife.26652
