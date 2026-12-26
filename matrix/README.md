# 矩阵二次优化实验

本次运行使用 Python 3.12.14、NumPy 2.3.5、OpenBLAS 单线程、CPU 双精度计算。无需联网下载数据。进入此目录后运行以下命令。

```sh
python matrix_experiment.py --check
python matrix_experiment.py --out rerun
```

第一条命令从 `results/` 读取原数据，重算九组预算的双对数回归斜率，并从逐步记录计算均值、最小值、末值和目标函数上升次数。第二条命令独立运行全部 20 组实验，将数据写入 `rerun/`。省略 `--out` 时默认写入 `results/`。

## 问题与步长

目标为 $F(W)=\tfrac12\langle W-W_*,A(W-W_*)\rangle_F$。矩阵 $W$ 有 16 行、32 列，$W_0=M_{-1}=0$。令 $A=Q\operatorname{diag}(10^{-2k/15})Q^\top$，其中 $Q_{jk}=\sqrt{(2-\delta_{k0})/16}\cos(\pi(j+1/2)k/16)$，$j,k=0,\ldots,15$。以 20261226 初始化 NumPy 的 PCG64 随机数生成器。将生成的标准高斯矩阵除以其 Frobenius 范数得到 $W_*$。因此 $\min F=0$，梯度为 $A(W-W_*)$，光滑常数为 1。

动量系数固定为 0.9。方向分别按五步 Newton–Schulz 多项式（`ns5`）和奇异值分解得到的极因子（`svd`）计算。后者用机器精度乘以矩阵最大边长和最大奇异值作为数值秩阈值。两种更新均不加权重衰减，不额外按长宽比缩放。

- `budget` 对每个 $T=2^8,\ldots,2^{16}$ 从零重启，运行期间步长保持为 $1/(4\sqrt T)$。系数 $1/4=1/\sqrt{16}$ 取自满行秩极因子的 Frobenius 范数的倒数。所有预算和步长均在运行前确定。
- `fixed` 与 `decay` 各运行 16384 步，均采用 `ns5`。前者全程步长为 $1/64$，后者为 $(1+t/256)^{-3/4}/64$。

## 数据列与统计量

- `matrix_A.csv`、`matrix_target.csv` 分别保存 $A$ 与 $W_*$，无列名。
- `matrix_summary.csv` 每组实验一行。`grad_mean`、`grad_min` 对 $t=0,\ldots,T-1$ 的梯度 Frobenius 范数统计，`grad_end` 和 `f_end` 取 $W_T$ 处的值。`tail_mean` 取最后 $\min(T,1024)$ 个更新前点，`sqrtT_mean` 为 $\sqrt T$ 乘以 `grad_mean`。
- `matrix_trace.csv` 保存四组 $T=16384$ 的全部迭代点，含初值与最后一次更新所得点。列名后缀 `_f` 和 `_grad` 分别对应目标残差与梯度 Frobenius 范数。

对非零输入 $H$，`min_h_align` 记录 $\langle H,D\rangle_F/\|H\|_F$ 最小值。`max_op` 和 `max_fro` 记录方向谱范数与 Frobenius 范数最大值。`max_bias` 对应 $\|H_t/(1-\beta^{t+2})-G_t\|_F$ 最大值。常步长的 `mean_bound` 使用 `ns5` 的 $(a,B)=(0.68,4.84)$ 或 `svd` 的 $(1,4)$。变步长行不计算常步长界。每次运行还检验多项式与奇异值代入的一致性、数值梯度、二次函数展开和单步光滑性不等式，绝对容差见脚本。

不同平台的线性代数运算舍入顺序可能改变后期振荡轨迹。可用随附的原始数据作逐点比较，跨平台复算可对照平均梯度与拟合斜率。

## 含噪梯度实验

```sh
python stochastic_experiment.py --check
python stochastic_experiment.py --out rerun
```

脚本从 `matrix_experiment.py` 导入同一目标函数的参数与多项式系数。每次更新使用 $G_t=g_t+\xi_t$，其中 $g_t=A(W_t-W_*)$。噪声元素独立服从 $\mathcal N(0,0.1^2/512)$，故 $\mathbb E\|\xi_t\|_F^2=0.01$。分别以 10001 至 10016 初始化 PCG64，生成 16 条独立的噪声序列。两种动量使用相同的输入噪声，各预算复用噪声流的前 $T$ 项。

每次从零重启，预算 $T\in\{2^8,2^9,\ldots,2^{14}\}$。两组均使用 $\eta=0.25T^{-3/4}$ 和五步 Newton–Schulz 迭代，分母不加稳定项。动量系数在一次运行内保持不变，`scheduled` 取 $1-T^{-1/2}$，`fixed` 取 0.9。

`stochastic_seeds.csv` 保存 224 次运行的统计量。`grad_mean` 为 $t=0,\ldots,T-1$ 的真实梯度范数 $\|g_t\|_F$ 均值。`tail_mean` 使用末 $T/4$ 个更新前点，`tail1024_mean` 使用末 $\min(T,1024)$ 个更新前点。`grad_end` 与 `f_end` 取 $W_T$ 处的值。

令 $V_t=H_t/(1-\beta^{t+2})=\sum_jw_{tj}G_{t-j}$，$Z_t=\sum_jw_{tj}\xi_{t-j}$。`noise_rms`、`filtered_noise_rms` 和 `drift_rms` 分别记录原噪声 $\xi_t$、动量加权噪声 $Z_t$ 与历史梯度偏差 $V_t-Z_t-g_t$ 的均方根，按 $\sqrt{T^{-1}\sum_{t=0}^{T-1}\|X_t\|_F^2}$ 计算。

`stochastic_summary.csv` 按总步数与动量系数分组，给出每组 16 条轨迹的均值与样本标准差（后缀 `_sd`，分母为 15）。另将跨时间和轨迹合并计算的加权噪声均方根 `noise_filtered_pooled_rms` 与理论值 `noise_predicted_rms` 对照。脚本检验噪声是否配对、方向界是否成立，并复算各项统计量。双对数斜率仅描述这七个预算的观测趋势，不能据此确定复杂度下界。

## 分母稳定项与固定步长

在本目录执行 `python stabilized_experiment.py --out rerun`。取一维目标 $f(w)=w^2/2$、分母稳定项 $\varepsilon=10^{-7}$、初始值 $w_0=10^{-4}\varepsilon$ 和 $M_{-1}=0$，每次运行 512 步。用 $\omega=3.4445^5 \eta/\varepsilon$ 表示无量纲步长。动量系数为 0 时取 0.1、1.8、2、2.1，为 0.9 时取 0.1、13、$95/7$、14。两组临界值分别为 2 和 $95/7$。临界值用双精度浮点数表示，谱半径按 $10^{-12}$ 的绝对容差与 1 比较。

`stabilized_trace.csv` 保存每组的初值和所有更新结果，共 4104 条记录。`rho` 为状态 $(w_t,M_{t-1})$ 在原点的更新映射雅可比矩阵的谱半径，`m_prev` 为当前更新前的动量，`abs_w_over_eps` 为 $|w_t|/\varepsilon$。实际迭代按五步多项式执行。根目录的 `verify.py` 通过特征方程复算谱半径，逐步复算动量、更新值和梯度幅值。对超过临界步长的两组数据，脚本用二分法求出对称二周期的振幅，再与末 32 步的幅值比较并检验符号是否交替。
