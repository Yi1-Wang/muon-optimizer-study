# Muon 优化器仿真

仓库包含矩阵二次优化、标量稳定性和字符预测的实验程序与原始数据。所有命令均在仓库根目录运行，训练使用 CPU。

## 读取现成数据

使用 Python 3.12 运行以下命令。前两条命令只依赖标准库，无需安装 PyTorch 或下载语料。

```bash
python verify.py
python verify_controls.py
python -m pip install numpy==2.3.5 matplotlib==3.11.2
python plot.py --out figures
```

`verify.py` 复算梯度斜率、噪声均方根、标量轨迹及二周期振幅，并计算同组测试交叉熵之差、每步用时、稳定秩和首步更新范数比。另用 `verify_controls.py` 复算方向投影、二次项、首步输入方向占比、固定更新长度的对照结果和配对用时差。绘图程序输出矢量 PDF，附加 `--png` 可同时输出位图。中文字体可用微软雅黑、思源黑体或 Noto Sans CJK SC，也可通过 `--font` 指定本地中文字体文件。

## 重做矩阵实验

```bash
python matrix/matrix_experiment.py --out rerun/matrix
python matrix/stochastic_experiment.py --out rerun/matrix
python matrix/descent_terms.py --out rerun/matrix
python matrix/stabilized_experiment.py --out rerun/matrix
python checks/check_theory.py
```

[矩阵问题与数据列说明](matrix/README.md)给出目标函数、初值、噪声方差和统计区间。矩阵实验包含 20 次确定性运行和 224 次含噪运行，另有 8 次分母稳定项为正的标量实验。原始数据见 [matrix/results](matrix/results)。最后一次迭代点单独保存，平均梯度范数只计入每次更新前的点。

`checks/check_theory.py` 用有理数运算确定多项式极值所在的区间，检验动量权重、二周期和临界步长处的标量递推。脚本还在 60 条非凸函数轨迹上检验方向和误差不等式，在 60 条二次函数轨迹上检验分母稳定项为正时的累积下降界。后一组包含取步长上界的情形。状态降到双精度正规数范围以下时，脚本停止计算该条轨迹的相对误差。

[descent_terms.py](matrix/descent_terms.py) 重放总步数为 16384 的两条确定性轨迹，逐步比对目标函数及梯度范数并检验二次展开恒等式。[descent_terms.csv](matrix/results/descent_terms.csv) 中的 `projection` 为真梯度与更新方向的内积之和除以真梯度范数之和，`mean_q` 为 ⟨D, AD⟩ 的时间平均值。[descent_bounds.csv](matrix/results/descent_bounds.csv) 给出含噪实验的投影与动量误差范围。投影先对 16 条轨迹合计分子、分母再相除。误差以每条轨迹的均方根为单位，再取算术平均。

## 重做语言模型实验

安装依赖后，先测试数据划分、因果掩码及优化器实现，再用每种方法各做一次短程训练。

```bash
python -m pip install -r requirements.txt
python checks/check_lm.py
python checks/check_matched.py
python lm/experiment.py smoke --out smoke
```

首次运行会下载 [Tiny Shakespeare 原始文本](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) 至 `lm/input.txt`，读取前比对 SHA-256 摘要。离线机器可预先把相同字节的文件放在该路径，保留换行符。不能用短程训练结果代替正式比较。

```bash
python lm/experiment.py all --workers 4 --threads 2 --out rerun/lm
python lm/profile_steps.py --threads 2 --out rerun/lm
python lm/initial_direction.py --out rerun/lm
python lm/matched.py --workers 4 --threads 2 --out rerun/lm
python verify.py --matrix rerun/matrix --lm rerun/lm
python verify_controls.py --matrix rerun/matrix --lm rerun/lm
```

`all` 先执行 `tune`，再用选定学习率执行 `paired`。内存较小可改为 `--workers 1`。中途退出后，配置没变时可加 `--resume` 沿用已完成的单次记录。计时脚本需在训练结束后单独运行，读取相同环境生成的 `curves.csv`。若要绘制本次重跑的数据，执行 `python plot.py --matrix rerun/matrix --lm rerun/lm --out rerun/figures`。

### 训练条件

- 语料按顺序划分为 1,003,854 个训练字符、55,770 个验证字符和 55,770 个测试字符。验证与测试各取 871 个完整块，每块 64 个目标。训练时每批随机取 16 个窗口，允许窗口相交。
- 两个前置层归一化的 Transformer 块，4 头注意力、隐藏维度 96、前馈层维度 384。8 个隐藏矩阵共 221,184 个参数。其余 19,584 个参数一律用 AdamW，峰值学习率 0.003，无权重衰减。
- Muon 使用校正后的动量和五步五次多项式，分母加 1e-7。Fro 将同一形式的动量整体归一化，NAG 使用 Nesterov 动量，三组的动量系数均为 0.9。AdamW 取两项矩估计系数 0.9 和 0.95，分母加 1e-8。隐藏矩阵在同一步使用相同的解耦收缩比例。
- 每次训练执行 1200 次参数更新，前 60 步线性预热，再按余弦曲线降到峰值的 10%。每种方法先试 5 个候选值，依据验证结果再补 2 个。代码保留 `INITIAL` 和 `EXTRA` 两组候选，复现实验直接遍历并集。
- 调参实验编号为 811、823，以两次训练末步验证交叉熵的均值选择学习率。正式实验编号为 101、103、107、109、113、127、131、137。数据列 `seed` 记录实验编号 $j$。生成初始权重和抽取文本片段的随机数生成器分别以 $j$ 和 $100000+j$ 初始化。每组的四种方法使用相同的初始权重和输入窗口。每次正式训练结束后只评测一次测试集。

### 语言模型数据

- [tune.csv](lm/results/tune.csv) 保存 56 次候选训练，测试字段均为空。[selected.json](lm/results/selected.json) 保存各组峰值。
- [paired.csv](lm/results/paired.csv) 保存 32 次正式训练。交叉熵按自然对数计算，准确率为 0 到 1 之间的比例。每次训练单独对测试交叉熵取指数，再汇总困惑度。
- [curves.csv](lm/results/curves.csv) 记录初值和每 50 步的验证指标。训练交叉熵为最近 50 个训练批次的均值。
- [step_times.csv](lm/results/step_times.csv) 和 [timing.csv](lm/results/timing.csv) 记录 32 次串行重放的批次损失、纳秒耗时与逐次统计。每组结束后，四种方法的执行顺序循环左移一位，使每种方法在每个位置恰好出现两次。程序每 50 步计算一次平均交叉熵，与原训练结果之差须在 1e-6 以内。单步时间去掉最初 60 步，累计时间从第一步开始。计时不含验证、测试、文件读写和奇异值分解。验证交叉熵低于 2.0 是观察训练轨迹后选取的描述性比较标准，不用于调参、选模或停止训练。未达到时相关字段留空。
- [spectra.csv](lm/results/spectra.csv) 记录 Muon 在第 1、60、1200 步的 8 个隐藏矩阵。每个矩阵在五步变换前后分别计算稳定秩，即 Frobenius 范数平方与谱范数平方之比。

### 更新方向对照

在相同的八组初值和输入序列上，逐步固定每个隐藏矩阵的更新长度。长度指扣除独立权重衰减后的 Frobenius 范数。用每个原方法和各自选定的学习率重放一次，记录第 `k` 步、第 `j` 个矩阵的长度 `d[k,j]`。同组改用其他方向时，从原初值出发，用自身的梯度和动量历史计算矩阵 `P`，再从收缩后的参数中减去 `d[k,j] * P / ||P||_F`。其余参数始终按自身梯度用 AdamW 更新。相同长度不意味着谱范数或相对权重变化相同。

对给定的非零校正动量 H，Fro 和 NAG 的单位方向都是 H / ‖H‖_F，记为 `h`。四套长度各配三种方向 `muon`、`adamw`、`h`，同一组内共十二个组合。32 次原配置重放与 64 次方向替换共用八组初值，只在末步计算验证指标。各次重放的参数初值、输入序列摘要及原配置的验证指标必须与 `paired.csv` 一致。没有重新选择学习率。

- [initial_direction.csv](lm/results/initial_direction.csv) 记录首步各矩阵对同一个输入方向的响应。令 v₁ 为 H 的第一右奇异向量，`e1_*` 为 ‖Pv₁‖² / ‖P‖²_F。最后两列为计入学习率后 Muon 与 Fro 的谱范数之比、Frobenius 范数之比。
- [lengths.csv](lm/results/lengths.csv) 的每行对应一组初值、一种原方法 `donor` 和一次更新。列 `b1_*` 与 `b2_*` 分别对应两个 Transformer 块，`qkv`、`proj`、`up`、`down` 依次为合并投影、注意力输出、前馈升维与降维矩阵。比较矩阵间的幅度时，先将长度除以矩阵行数的平方根。
- [matched.csv](lm/results/matched.csv) 中 `donor` 指定长度来源，`direction` 指定方向规则，`original=1` 表示重放原配置。每个组合的均值与样本标准差按八组验证交叉熵计算。`max_rel_norm_error` 为 1200 步、8 个矩阵中实际更新长度相对指定值的最大偏差，含单精度舍入误差。
- [check_matched.py](checks/check_matched.py) 以双精度直接递推两个矩估计，并用奇异值分解独立计算五步多项式的输出。测试覆盖宽矩阵、方阵、长矩阵以及辅助参数，分别比较原方法和固定长度后的更新。

## 环境与资料

矩阵实验使用 Windows、Python 3.12.14、NumPy 2.3.5、单线程双精度。语言模型使用 WSL2 Ubuntu 24.04、Python 3.12.3、PyTorch 2.11.0+cpu、单精度和两个算子线程。计时设备为 AMD Ryzen 9 8945HX。操作系统、线性代数库及硬件会影响末位数字、迭代轨迹和耗时。仓库中的 CSV 保留计算时的原始精度。

- [Jordan 等的 Muon 说明](https://kellerjordan.github.io/posts/muon/)与[参考实现](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)
- [Peng 等关于有限步 Newton–Schulz 与 Nesterov 动量的分析](https://arxiv.org/abs/2609.39595)
- [Li 与 Tan 关于末次驻点的分析](https://arxiv.org/abs/2610.34158v2)
- [Tiny Shakespeare 语料](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)
