# Muon 优化器仿真

## 1. 环境配置

先安装 64 位 [Python 3.12](https://www.python.org/downloads/)。所有实验在 CPU 上运行，无需 CUDA。下载代码后，所有 Python 命令均在仓库根目录执行。

### 1.1 获取代码

如已安装 [Git](https://git-scm.com/downloads)，可直接克隆仓库。

```bash
git clone https://github.com/Yi1-Wang/muon-optimizer-study.git
cd muon-optimizer-study
```

也可以在 GitHub 选择 **Code → Download ZIP**，解压后进入含有 `requirements.txt` 和 `verify.py` 的目录。

### 1.2 创建虚拟环境

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

如果 PowerShell 限制运行激活脚本，可直接把后续命令开头的 `python` 换成 `.\.venv\Scripts\python.exe`。

**Linux 或 WSL 2**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Ubuntu 24.04 如提示缺少 `ensurepip`，先执行 `sudo apt install python3.12-venv`，再创建环境。Windows 和 WSL 2 各自使用独立的虚拟环境。

### 1.3 安装依赖

**复算已有结果**只需要 Python 标准库，可直接执行第 2 节的两条复算命令。

**绘图或重做矩阵实验**时，安装 NumPy 和 Matplotlib。

```bash
python -m pip install numpy==2.3.5 matplotlib==3.11.2
```

**从头训练字符预测模型**时，可直接在新环境中执行以下命令。第一条安装 CPU 版 PyTorch，第二条按 [requirements.txt](requirements.txt) 补齐其余依赖。

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -c "import numpy, matplotlib, torch; print(numpy.__version__, matplotlib.__version__, torch.__version__)"
```

绘图需要中文字体。Windows 可用微软雅黑，Ubuntu 可用 `sudo apt install fonts-wqy-microhei` 安装文泉驿微米黑。若 Matplotlib 未找到字体，可在绘图命令末尾加上 `--font` 和字体文件路径。例如，Windows 可加 `--font "C:\Windows\Fonts\msyh.ttc"`。

原实验在 Windows 上用 Python 3.12.14、NumPy 2.3.5 和单线程 OpenBLAS 做双精度矩阵运算，在 WSL 2 的 Ubuntu 24.04 上用 Python 3.12.3 和 PyTorch 2.11.0+cpu 做单精度训练。计时使用 AMD Ryzen 9 8945HX，每个训练进程使用两个计算线程。

## 2. 用已有数据复算和绘图

仓库已附[矩阵实验数据](matrix/results)和[字符预测实验数据](lm/results)。复算和绘图均可离线完成，无需下载语料或训练模型。

```bash
python verify.py
python verify_controls.py
```

- [verify.py](verify.py) 复算收敛曲线的斜率、测试交叉熵、稳定秩和训练用时。在确定性矩阵实验中，五步 Newton–Schulz 迭代对应的双对数回归斜率为 `-0.51874548`。字符预测实验中，八组测试交叉熵的配对差值（AdamW 减 Muon）均值为 `0.1297090` nat/字符。
- [verify_controls.py](verify_controls.py) 复算矩阵二次函数的下降量、首步更新在主奇异方向上的能量占比、固定更新长度后的验证交叉熵和两种方法的配对用时差。

安装绘图依赖后运行 [plot.py](plot.py)。

```bash
python plot.py --out figures --png
```

输出位于 `figures/`。省略 `--png` 时只生成矢量 PDF。报告采用三幅图。另有两幅补充图，`stochastic.pdf` 比较两种动量系数，`stabilized.pdf` 显示归一化分母加上正数后的一维迭代轨迹。

### 报告图表与数据文件

| 报告位置 | 计算依据 | 取值方法或输出文件 |
| --- | --- | --- |
| 图1 | [plot.py](plot.py) 的 `spectral` 函数 | 将归一化后的奇异值分别代入一步和五步多项式，与精确极因子比较。输出 `spectrum.pdf`。 |
| 表1 真实梯度 | [matrix_summary.csv](matrix/results/matrix_summary.csv) | 取 `schedule=budget`，按 `method=ns5` 和 `method=svd` 读取 `grad_mean`。 |
| 表1 随机梯度 | [stochastic_summary.csv](matrix/results/stochastic_summary.csv)、[stochastic_seeds.csv](matrix/results/stochastic_seeds.csv) | 按 `mode=scheduled` 和 `mode=fixed` 读取 `grad_mean`。每格是 16 次运行的均值。 |
| 图2 | [matrix_summary.csv](matrix/results/matrix_summary.csv)、[matrix_trace.csv](matrix/results/matrix_trace.csv) | (a) 取 `budget` 的 `sqrtT_mean`。(b) 取 `fixed` 和 `decay`，每 128 步求平均，不计最后一次更新后的点。输出 `deterministic.pdf`。 |
| 表2 | [tune.csv](lm/results/tune.csv)、[selected.json](lm/results/selected.json)、[paired.csv](lm/results/paired.csv)、[timing.csv](lm/results/timing.csv) | 用验证集选峰值学习率。八组测试交叉熵和准确率取均值及样本标准差，全程用时取中位数。 |
| 图3 | [curves.csv](lm/results/curves.csv)、[paired.csv](lm/results/paired.csv) | (a) 同一步的验证交叉熵均值及上下一个样本标准差。(b) 连接初值和输入相同的 Muon 与 AdamW 测试结果。输出 `language.pdf`。 |
| 表3 | [lengths.csv](lm/results/lengths.csv)、[matched.csv](lm/results/matched.csv) | 取 `donor=fro` 或 `donor=adamw`。比较 `original=1` 与 `direction=muon` 的末步验证交叉熵。 |
| 第 5.3 节 | [initial_direction.csv](lm/results/initial_direction.csv) | 对 8 组共 64 个矩阵，分别取 `e1_fro` 和 `e1_muon` 两列的中位数，换算为百分比。 |
| 第 5.4 节 | [curves.csv](lm/results/curves.csv)、[step_times.csv](lm/results/step_times.csv) | 取验证交叉熵首次低于 2.0 的记录，累计第一步至该步的用时，再取八组中位数。 |

表1 的总步数为 256、1024、4096、16384。第 5.1 节的方向界取这四种步数下的五步近似记录，包含 4 次无噪声运行和 128 次含噪运行。将 `matrix_summary.csv` 中 `budget` 下的 `ns5` 行与 `stochastic_seeds.csv` 中两种动量的行合并，取 `min_h_align` 的最小值和 `max_fro` 的最大值，分别为 0.95616 和 4.13837。

## 3. 重新运行矩阵实验

矩阵和噪声由程序生成。新数据写入 `rerun/matrix/`，保留仓库中的原始记录。请按顺序执行，`descent_terms.py` 需要读取前两项实验的结果。

```bash
python checks/check_theory.py
python matrix/matrix_experiment.py --out rerun/matrix
python matrix/stochastic_experiment.py --out rerun/matrix
python matrix/descent_terms.py --out rerun/matrix
python matrix/stabilized_experiment.py --out rerun/matrix
python plot.py --matrix-only --matrix rerun/matrix --out rerun/figures --png
```

[矩阵实验说明](matrix/README.md)给出目标函数、初值、噪声方差和统计区间。共有 20 次确定性实验、224 次含噪实验和 8 次标量实验。平均梯度范数用每次更新前的迭代点计算，末次迭代点单独保存。

[check_theory.py](checks/check_theory.py) 先用有理数运算复算第 4.4 节的临界点区间和端点值。函数 `averaged_gradient_check` 按算法 1 直接计算 $H_t$、$D_t$，逐项检验式 (4.1) 至式 (4.4)。含噪算例中，每一步的扰动幅度依赖当前矩阵，正负两种取值等可能。程序保留全部分支，对同一时刻的各条路径取平均。这组小算例用于检验推导的下标和常数，表1 的含噪数据由高斯扰动实验生成。

其余测试包括动量权重、60 条非凸函数轨迹、60 条归一化分母含正数的二次函数轨迹，以及一维二周期和临界步长处的递推。

[descent_terms.py](matrix/descent_terms.py) 重放总步数为 16384 的两条确定性轨迹，逐步比对目标函数和梯度范数，并检验二次展开恒等式。[descent_terms.csv](matrix/results/descent_terms.csv) 的 `projection` 为真梯度与更新方向的内积之和除以真梯度范数之和，`mean_q` 为 $\langle D,AD\rangle$ 的时间平均值。[descent_bounds.csv](matrix/results/descent_bounds.csv) 给出含噪实验的投影与动量误差范围。投影按 16 条轨迹的分子之和与分母之和的比值计算。动量误差先取各条轨迹的均方根，再取算术平均。

## 4. 重新运行字符预测实验

### 4.1 准备语料并试运行

首次执行 `checks/check_lm.py` 时，程序会下载 [Tiny Shakespeare 原始文本](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)，比对 SHA-256 后保存为 `lm/input.txt`。离线运行时，预先将原文件放在该路径，保留 LF 换行符。原文件共 1,115,394 字节，SHA-256 摘要如下。

```text
86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed
```

```bash
python checks/check_lm.py
python checks/check_matched.py
python lm/experiment.py smoke --out rerun/smoke
```

前两条命令检验文本划分、因果掩码、损失函数及四种优化器的更新。`smoke` 让 Muon、AdamW、NAG 和 Fro 各运行 40 步。正常结束时，`rerun/smoke/smoke.csv` 含四行结果，测试集字段为空。

### 4.2 选择学习率、训练与计时

```bash
python lm/experiment.py all --workers 4 --threads 2 --out rerun/lm
python lm/profile_steps.py --threads 2 --out rerun/lm
python lm/initial_direction.py --out rerun/lm
python lm/matched.py --workers 4 --threads 2 --out rerun/lm
```

1. `all` 先完成 56 次候选学习率实验，将选定值写入 `selected.json`，再做 8 组共 32 次配对训练，生成 `paired.csv` 和 `curves.csv`。
2. `profile_steps.py` 在相同环境中串行重放 32 次训练，记录每步用时和 Muon 在指定步数的稳定秩。计时期间请避免同时运行其他计算任务。
3. `initial_direction.py` 读取 `paired.csv`，重现每组的第一批输入，计算八个隐藏矩阵在同一输入方向上的响应。
4. `matched.py` 读取 `selected.json` 和 `paired.csv`，按原方法记录逐步更新长度，再替换更新方向，完成 96 次对照实验。

`--workers` 控制并行进程数，内存不足时可设为 `1`。`--threads` 控制每个进程的计算线程数，训练、计时和方向对照保持一致。训练中断后，若环境和参数均未变，可在 `experiment.py all` 命令末尾加 `--resume`，沿用 `runs/` 下已完成的记录。更改参数或运行环境后请改用新目录。

### 4.3 复算新结果

完成矩阵与字符预测实验后，用同一批新生成的数据复算统计量并绘图。

```bash
python verify.py --matrix rerun/matrix --lm rerun/lm
python verify_controls.py --matrix rerun/matrix --lm rerun/lm
python plot.py --matrix rerun/matrix --lm rerun/lm --out rerun/figures --png
```

两组数据的读取路径分别由 `--matrix` 和 `--lm` 指定。绘图时，`--out` 只决定图片保存在哪里。只重做一组实验时，省略另一组的输入参数，程序会使用相应的仓库数据。硬件和计算库的差异可能改变末位数字、训练轨迹和耗时。若计时程序提示训练轨迹不符，请用相同的 PyTorch 版本和线程数在同一目录重新执行第 4.2 节的训练和计时命令。

## 5. 实验设置与数据字段

### 5.1 模型与训练参数

- 语料按顺序划分为 1,003,854 个训练字符、55,770 个验证字符和 55,770 个测试字符。验证与测试各取 871 个完整块，每块 64 个目标。训练时每批随机取 16 个窗口，允许窗口相交。
- 模型含两个采用前置层归一化的 Transformer 块，每块有 4 个注意力头。隐藏维度为 96，前馈层维度为 384。8 个隐藏矩阵共 221,184 个参数。其余 19,584 个参数均用 AdamW，峰值学习率 0.003，无权重衰减。
- 对 $m\times n$ 的隐藏矩阵，Muon、Fro 和 NAG 都取动量系数 $\beta=0.9$。记校正动量为 $H$。Muon 以 $H/(\|H\|_F+10^{-7})$ 为初值，用五次多项式做五步 Newton–Schulz 迭代，再乘 $\sqrt{\max(1,m/n)}$。Fro 取 $\sqrt m H/(\|H\|_F+10^{-7})$，NAG 取 $H/(1-\beta)$。AdamW 的一阶、二阶矩系数分别为 0.9 和 0.95，分母加 $10^{-8}$。四种方法在同一步对隐藏矩阵采用相同的权重衰减比例。
- 每次训练执行 1200 次参数更新，前 60 步线性预热，再按余弦曲线降到峰值的 10%。每种方法先试 5 个候选学习率，再依据验证结果补充 2 个。`INITIAL` 和 `EXTRA` 分别保存两轮的候选值，程序遍历两组的并集。
- 调参实验编号为 811、823，以两次训练末步验证交叉熵的均值选择学习率。正式实验编号为 101、103、107、109、113、127、131、137。数据列 `seed` 记录实验编号 $j$。生成初始权重和抽取文本片段的随机数生成器分别以 $j$ 和 $100000+j$ 初始化。每组的四种方法使用相同的初始权重和输入窗口。每次正式训练结束后只评测一次测试集。

### 5.2 训练与计时记录

- [tune.csv](lm/results/tune.csv) 保存 56 次候选训练，测试字段均为空。[selected.json](lm/results/selected.json) 保存各组峰值。
- [paired.csv](lm/results/paired.csv) 保存 32 次正式训练。交叉熵按自然对数计算，准确率为 0 到 1 之间的比例。每次训练单独对测试交叉熵取指数，再汇总困惑度。
- [curves.csv](lm/results/curves.csv) 记录初值和每 50 步的验证指标。训练交叉熵为最近 50 个训练批次的均值。
- [step_times.csv](lm/results/step_times.csv) 和 [timing.csv](lm/results/timing.csv) 记录 32 次串行重放的批次损失、纳秒耗时与逐次统计。每组结束后，四种方法的执行顺序循环左移一位，使每种方法在每个位置恰好出现两次。每 50 步计算一次训练交叉熵的平均值，与原训练记录之差不得超过 $10^{-6}$。单步时间去掉最初 60 步，累计时间从第一步开始。计时不含验证、测试、文件读写和奇异值分解。
- [spectra.csv](lm/results/spectra.csv) 记录 Muon 在第 1、60、1200 步对 8 个隐藏矩阵计算的范数和稳定秩。每个矩阵在五步变换前后分别计算稳定秩，即 Frobenius 范数平方与谱范数平方之比。

第 5.4 节按每隔 50 步的验证记录统计首次测得交叉熵低于 2.0 nat/字符的步数。这个阈值在实验结束后选取，未参与调参、选模或停止训练。Muon 的记录在第 350 或 400 步，AdamW 在第 650、700 或 750 步。取计时重放中从首步到相应步数的累计用时，八组中位数分别为 6.74 秒和 8.90 秒。若某次运行始终未达到阈值，则对应字段为空。

### 5.3 固定更新长度的方向对照

四种方法分别以选定的峰值学习率重放八组配对实验。代码中的步数 $k$ 从 1 开始，报告中的下标为 $t=k-1$。将矩阵 $i$ 扣除权重衰减后的更新量的 Frobenius 范数记作 $d_{t,i}$。从同一初值出发，按原顺序读入每批数据，用当前轨迹的梯度和历史状态计算方向矩阵 $P$。当 $P\ne0$ 时，从收缩后的权重中减去 $d_{t,i}P/\|P\|_F$。对算法 2，$P=s_{m,n}D$，正的尺寸系数在归一化时约去。其余参数按各自的梯度用 AdamW 更新。这样固定了每个矩阵的更新长度，谱范数仍可随方向改变。

给定非零校正动量 $H$，Fro 和 NAG 的单位方向都等于 $H/\|H\|_F$，记为 `h`。每组实验有四套长度序列，每套分别配合 `muon`、`adamw` 和 `h` 三种方向。八组共包含 32 次原配置重放与 64 次方向替换，均沿用原学习率，只在末步计算验证指标。初始权重和输入序列的摘要，以及原配置的验证结果，须与 `paired.csv` 一致。

- [initial_direction.csv](lm/results/initial_direction.csv) 记录首步各矩阵对同一个输入方向的响应。令 $v_1$ 为 $H$ 的第一右奇异向量，`e1_*` 为 $\|Pv_1\|_2^2/\|P\|_F^2$。最后两列为计入学习率后 Muon 与 Fro 的谱范数之比、Frobenius 范数之比。
- [lengths.csv](lm/results/lengths.csv) 的每行对应一组初值、一种原方法 `donor` 和一次更新。列 `b1_*` 与 `b2_*` 分别对应两个 Transformer 块，`qkv`、`proj`、`up`、`down` 依次为合并投影、注意力输出、前馈升维与降维矩阵。比较矩阵间的幅度时，先将长度除以矩阵行数的平方根。
- [matched.csv](lm/results/matched.csv) 中 `donor` 指定长度来源，`direction` 指定方向规则，`original=1` 表示重放原配置。每个组合的均值与样本标准差按八组验证交叉熵计算。`max_rel_norm_error` 为 1200 步、8 个矩阵中实际更新长度相对指定值的最大偏差，含单精度舍入误差。
- [check_matched.py](checks/check_matched.py) 以双精度直接递推两个矩估计，并用奇异值分解独立计算五步多项式的输出。测试覆盖宽矩阵、方阵、长矩阵以及辅助参数，分别比较原方法和固定长度后的更新。

## 6. 代码版本与参考资料

- [生成原始数据的程序及当时的记录（301aef7）](https://github.com/Yi1-Wang/muon-optimizer-study/tree/301aef7824ff00eb361e4e21315feeabdae238ca)
- [Jordan 等的 Muon 说明](https://kellerjordan.github.io/posts/muon/)与[参考实现](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)
- [Peng 等关于有限步 Newton–Schulz 与 Nesterov 动量的分析](https://arxiv.org/abs/2609.39595v1)
- [Li 与 Tan 关于末次驻点的分析](https://arxiv.org/abs/2610.34158v2)
- [Tiny Shakespeare 语料](https://github.com/karpathy/char-rnn/blob/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt)
