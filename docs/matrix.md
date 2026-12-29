# 矩阵二次优化实验

本次运行使用 Python 3.12.14、NumPy 2.3.5、OpenBLAS 单线程、CPU 双精度计算。无需联网下载数据。以下命令在仓库根目录运行。[确定性迭代](../src/muon_study/matrix/deterministic.py)和[随机迭代](../src/muon_study/matrix/stochastic.py)共用[矩阵运算](../src/muon_study/matrix/optimizers.py)。

```sh
python scripts/run_matrix.py --check
python scripts/run_matrix.py --out results/rerun/matrix
```

第一条命令从 [results/matrix/](../results/matrix/) 读取原数据，重算九组预算的双对数回归斜率，并从逐步记录计算均值、最小值、末值和目标函数上升次数。第二条命令独立运行全部 20 组实验，将数据写入 `results/rerun/matrix/`。省略 `--out` 时使用同一目录。

## 问题与步长

目标为 $f(W)=\tfrac12\langle W-W_*,A(W-W_*)\rangle_F$。矩阵 $W$ 有 16 行、32 列，$W_0=M_{-1}=0$。令 $A=Q\operatorname{diag}(10^{-2k/15})Q^\top$，其中 $Q_{jk}=\sqrt{(2-\delta_{k0})/16}\cos(\pi(j+1/2)k/16)$，$j,k=0,\ldots,15$。以 20261226 初始化 NumPy 的 PCG64 随机数生成器。将生成的标准高斯矩阵除以其 Frobenius 范数得到 $W_*$。因此 $\min f=0$，梯度为 $A(W-W_*)$，光滑常数为 1。

动量系数固定为 0.9。方向分别按五步 Newton–Schulz 多项式（`ns5`）和奇异值分解得到的极因子（`svd`）计算。后者用机器精度乘以矩阵最大边长和最大奇异值作为数值秩阈值。两种更新均不加权重衰减，不额外按长宽比缩放。

- `budget` 对每个 $T=2^8,\ldots,2^{16}$ 从零重启，运行期间步长保持为 $1/(4\sqrt T)$。系数 $1/4=1/\sqrt{16}$ 取自满行秩极因子的 Frobenius 范数的倒数。所有预算和步长均在运行前确定。
- `fixed` 与 `decay` 各运行 16384 步，均采用 `ns5`。前者全程步长为 $1/64$，后者为 $(1+t/256)^{-3/4}/64$。

## 数据列与统计量

- `matrix_A.csv`、`matrix_target.csv` 分别保存 $A$ 与 $W_*$，无列名。
- `matrix_summary.csv` 每组实验一行。`grad_mean`、`grad_min` 对 $t=0,\ldots,T-1$ 的梯度 Frobenius 范数统计，`grad_end` 和 `f_end` 取 $W_T$ 处的值。`tail_mean` 取最后 $\min(T,1024)$ 个更新前点，`sqrtT_mean` 为 $\sqrt T$ 乘以 `grad_mean`。
- `matrix_trace.csv` 保存四组 $T=16384$ 的全部迭代点，含初值与最后一次更新所得点。列名后缀 `_f` 和 `_grad` 分别对应目标残差与梯度 Frobenius 范数。

对非零输入 $H$，`min_h_align` 记录 $\langle H,D\rangle_F/\|H\|_F$ 的最小值。`max_op` 和 `max_fro` 记录方向的谱范数和 Frobenius 范数的最大值。表1 的五步近似列使用算法 1，动量初值为零，归一化分母不加稳定项。

报告第 4 节直接估计 $\|H_t-g_t\|_F$。在 [test_theory.py](../tests/test_theory.py) 中，`averaged_gradient_check` 按同一递推计算 $Y_t$、$Z_t$ 和 $H_t$。矩阵实验另存一组去除初始偏差后的统计量。令 $c_t=1-\beta^{t+2}$、$V_t=H_t/c_t$。当 $\varepsilon=0$ 时，$c_t>0$，所以 $V_t$ 和 $H_t$ 的归一化结果相同，但二者到真实梯度的距离通常不同。

- `max_bias` 为无噪声时 $\|V_t-g_t\|_F$ 的最大值。`bias_bound` 和 `mean_bound` 是用 $V_t$ 算得的补充界，不能直接代作式 (4.4) 的右端。
- 常步长时，`ns5` 取 $(a,B)=(0.68,4.84)$，`svd` 取 $(1,4)$。变步长实验不计算这两项界。程序还逐项检验多项式与奇异值代入的一致性、数值梯度、二次函数展开和单步光滑性不等式。

不同平台的线性代数运算舍入顺序可能改变后期振荡轨迹。可用随附的原始数据作逐点比较，跨平台复算可对照平均梯度与拟合斜率。

## 含噪梯度实验

```sh
python scripts/run_stochastic.py --check
python scripts/run_stochastic.py --out results/rerun/matrix
```

两组实验使用相同的目标函数和多项式系数。每次更新使用 $G_t=g_t+\xi_t$，其中 $g_t=A(W_t-W_*)$。噪声元素独立服从 $\mathcal N(0,0.1^2/512)$，故 $\mathbb E\|\xi_t\|_F^2=0.01$。分别以 10001 至 10016 初始化 PCG64，生成 16 条独立的噪声序列。两种动量使用相同的输入噪声，各预算复用噪声流的前 $T$ 项。

每次从零重启，预算 $T\in\{2^8,2^9,\ldots,2^{14}\}$。两组均使用 $\eta=0.25T^{-3/4}$ 和五步 Newton–Schulz 迭代，分母不加稳定项。动量系数在一次运行内保持不变，`scheduled` 取 $1-T^{-1/2}$，`fixed` 取 0.9。

`stochastic_seeds.csv` 保存 224 次运行的统计量。`grad_mean` 为 $t=0,\ldots,T-1$ 的真实梯度范数 $\|g_t\|_F$ 均值。`tail_mean` 使用末 $T/4$ 个更新前点，`tail1024_mean` 使用末 $\min(T,1024)$ 个更新前点。`grad_end` 与 `f_end` 取 $W_T$ 处的值。

报告中的 $Z_t=\beta Z_{t-1}+(1-\beta)\xi_t$ 对应 [stochastic.py](../src/muon_study/matrix/stochastic.py) 的 `M_noise`。脚本变量 `Z` 对应校正并除以 $c_t$ 后的噪声 $\widetilde Z_t=((1-\beta)\xi_t+\beta Z_t)/c_t$。这两个量只用于统计，均不参与权重更新。

`noise_rms`、`filtered_noise_rms` 和 `drift_rms` 分别对原噪声 $\xi_t$、加权噪声 $\widetilde Z_t$ 与历史梯度偏差 $V_t-\widetilde Z_t-g_t$ 计算均方根 $\sqrt{T^{-1}\sum_{t=0}^{T-1}\|X_t\|_F^2}$。

`stochastic_summary.csv` 按总步数与动量系数分组，给出每组 16 条轨迹的均值与样本标准差（后缀 `_sd`，分母为 15）。另将跨时间和轨迹合并计算的加权噪声均方根 `noise_filtered_pooled_rms` 与理论值 `noise_predicted_rms` 对照。脚本检验噪声是否配对、方向界是否成立，并复算各项统计量。双对数斜率仅描述这七个预算的观测趋势，不能据此确定复杂度下界。

## 分母稳定项与固定步长

在仓库根目录执行 `python scripts/run_stabilized.py --out results/rerun/matrix`。取一维目标 $f(w)=w^2/2$、分母稳定项 $\varepsilon=10^{-7}$、初始值 $w_0=10^{-4}\varepsilon$ 和 $M_{-1}=0$，每次运行 512 步。用 $\omega=3.4445^5 \eta/\varepsilon$ 表示无量纲步长。动量系数为 0 时取 0.1、1.8、2、2.1，为 0.9 时取 0.1、13、$95/7$、14。两组临界值分别为 2 和 $95/7$。临界值用双精度浮点数表示，谱半径按 $10^{-12}$ 的绝对容差与 1 比较。

`stabilized_trace.csv` 保存每组的初值和所有更新结果，共 4104 条记录。`rho` 为状态 $(w_t,M_{t-1})$ 在原点的更新映射雅可比矩阵的谱半径，`m_prev` 为当前更新前的动量，`abs_w_over_eps` 为 $|w_t|/\varepsilon$。实际迭代按五步多项式执行。[verify.py](../scripts/verify.py) 通过特征方程复算谱半径，逐步复算动量、更新值和梯度幅值。对超过临界步长的两组数据，脚本用二分法求出对称二周期的振幅，再与末 32 步的幅值比较并检验符号是否交替。

## 下降量与误差界

[test_theory.py](../tests/test_theory.py) 先用有理数运算复算第 4.4 节的临界点区间和端点值。函数 `averaged_gradient_check` 按算法 1 直接计算 $H_t$、$D_t$，逐项检验式 (4.1) 至式 (4.4)。含噪算例中，每一步的扰动幅度依赖当前矩阵，正负两种取值等可能。程序保留全部分支，对同一时刻的各条路径取平均。这组小算例用于检验推导的下标和常数，表1 的含噪数据由高斯扰动实验生成。

其余测试包括动量权重、60 条非凸函数轨迹、60 条归一化分母含正数的二次函数轨迹，以及一维二周期和临界步长处的递推。

[analyze_descent.py](../scripts/analyze_descent.py) 使用 `matrix_A.csv`、`matrix_target.csv`、`matrix_summary.csv`、`matrix_trace.csv`、`stochastic_summary.csv` 和 `stochastic_seeds.csv`。若 `--out` 指定的目录中六个文件均不存在，程序读取仓库的原始记录。若只找到其中一部分，程序列出缺失文件并停止。脚本启动时显示实际读取的目录。

程序重放总步数为 16384 的两条确定性轨迹，逐步比对目标函数和梯度范数，并检验二次展开恒等式。[descent_terms.csv](../results/matrix/descent_terms.csv) 的 `projection` 为真梯度与更新方向的内积之和除以真梯度范数之和，`mean_q` 为 $\langle D,AD\rangle$ 的时间平均值。[descent_bounds.csv](../results/matrix/descent_bounds.csv) 给出含噪实验的投影与动量误差范围。投影按 16 条轨迹的分子之和与分母之和的比值计算。动量误差先取各条轨迹的均方根，再取算术平均。
