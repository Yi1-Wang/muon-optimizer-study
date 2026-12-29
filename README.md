# Muon 优化器仿真

## 1. 环境配置

先安装 64 位 [Python 3.12](https://www.python.org/downloads/)。实验在 CPU 上运行，无需 CUDA。以下命令均在仓库根目录执行。

### 1.1 获取代码

如已安装 [Git](https://git-scm.com/downloads)，可直接克隆仓库。

```bash
git clone https://github.com/Yi1-Wang/muon-optimizer-study.git
cd muon-optimizer-study
```

也可以在 GitHub 选择 **Code → Download ZIP**，解压后进入含有 `requirements.txt` 和 `scripts/` 的目录。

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

**只复算报告中的数值**时，Python 标准库就够用，可直接执行第 3 节的两条复算命令。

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

## 2. 目录与代码入口

| 目录 | 内容 |
| --- | --- |
| [src/muon_study/matrix/](src/muon_study/matrix/) | 算法 1 的[五步近似和精确极因子](src/muon_study/matrix/optimizers.py)、[确定性迭代](src/muon_study/matrix/deterministic.py)与[含噪迭代](src/muon_study/matrix/stochastic.py) |
| [src/muon_study/lm/](src/muon_study/lm/) | 算法 2 的[优化器更新](src/muon_study/lm/optimizers.py)、[模型](src/muon_study/lm/model.py)、[训练流程](src/muon_study/lm/experiment.py)与[超参数](src/muon_study/lm/config.py) |
| [src/muon_study/analysis/](src/muon_study/analysis/) | 统计量复算、对照实验分析与绘图 |
| [scripts/](scripts/) | 训练、分析和绘图入口，各脚本均支持 `--help` |
| [results/matrix/](results/matrix/) · [results/lm/](results/lm/) | 报告使用的原始记录，分别对应矩阵优化和字符预测 |
| [tests/](tests/) | 多项式界、动量递推、优化器实现和更新长度对照的数值测试 |
| [docs/](docs/) | [矩阵实验](docs/matrix.md)与[字符预测](docs/lm.md)的参数、公式和数据字段 |

实验脚本默认把新记录写到 `results/rerun/matrix/` 或 `results/rerun/lm/`。复算和绘图脚本默认读取报告原始记录。两套路径由 [paths.py](src/muon_study/paths.py) 统一设置。使用 `--out` 时，请为新实验选择单独的目录。

## 3. 从原始记录复算和绘图

仓库已附[矩阵实验数据](results/matrix)和[字符预测实验数据](results/lm)。复算和绘图均可离线完成，无需下载语料或训练模型。

```bash
python scripts/verify.py
python scripts/verify_controls.py
```

- [verify.py](scripts/verify.py) 复算收敛曲线的斜率、测试交叉熵、稳定秩和训练用时。在确定性矩阵实验中，五步 Newton–Schulz 迭代对应的双对数回归斜率为 `-0.51874548`。字符预测实验中，八组测试交叉熵的配对差值（AdamW 减 Muon）均值为 `0.1297090` nat/字符。
- [verify_controls.py](scripts/verify_controls.py) 复算矩阵二次函数的下降量、首步更新在主奇异方向上的能量占比、固定更新长度后的验证交叉熵和两种方法的配对用时差。

安装绘图依赖后运行 [plot.py](scripts/plot.py)。

```bash
python scripts/plot.py --png
```

输出位于 `results/figures/`。省略 `--png` 时只生成矢量 PDF。报告采用三幅图。另有两幅补充图，`stochastic.pdf` 比较两种动量系数，`stabilized.pdf` 显示归一化分母加上正数后的一维迭代轨迹。

### 报告图表与数据文件

| 报告位置 | 计算依据 | 取值方法或输出文件 |
| --- | --- | --- |
| 图1 | [figures.py](src/muon_study/analysis/figures.py) 的 `spectral` 函数 | 将归一化后的奇异值分别代入一步和五步多项式，与精确极因子比较。输出 `spectrum.pdf`。 |
| 表1 真实梯度 | [matrix_summary.csv](results/matrix/matrix_summary.csv) | 取 `schedule=budget`，按 `method=ns5` 和 `method=svd` 读取 `grad_mean`。 |
| 表1 随机梯度 | [stochastic_summary.csv](results/matrix/stochastic_summary.csv)、[stochastic_seeds.csv](results/matrix/stochastic_seeds.csv) | 按 `mode=scheduled` 和 `mode=fixed` 读取 `grad_mean`。每格是 16 次运行的均值。 |
| 图2 | [matrix_summary.csv](results/matrix/matrix_summary.csv)、[matrix_trace.csv](results/matrix/matrix_trace.csv) | (a) 取 `budget` 的 `sqrtT_mean`。(b) 取 `fixed` 和 `decay`，每 128 步求平均，不计最后一次更新后的点。输出 `deterministic.pdf`。 |
| 表2 | [tune.csv](results/lm/tune.csv)、[selected.json](results/lm/selected.json)、[paired.csv](results/lm/paired.csv)、[timing.csv](results/lm/timing.csv) | 用验证集选峰值学习率。八组测试交叉熵和准确率取均值及样本标准差，全程用时取中位数。 |
| 图3 | [curves.csv](results/lm/curves.csv)、[paired.csv](results/lm/paired.csv) | (a) 同一步的验证交叉熵均值及上下一个样本标准差。(b) 连接初值和输入相同的 Muon 与 AdamW 测试结果。输出 `language.pdf`。 |
| 表3 | [lengths.csv](results/lm/lengths.csv)、[matched.csv](results/lm/matched.csv) | 取 `donor=fro` 或 `donor=adamw`，比较 `original=1` 与 `direction=muon` 的末步验证交叉熵。后者的 16 条记录还给出更新长度的最大相对误差。 |
| 第 5.3 节 | [initial_direction.csv](results/lm/initial_direction.csv) | 对 8 组共 64 个矩阵，分别取 `e1_fro` 和 `e1_muon` 的中位数，换算为百分比。计入各自的首步学习率后，`muon_to_fro_op` 均小于 1，`muon_to_fro_fro` 均大于 1。 |
| 第 5.4 节 | [curves.csv](results/lm/curves.csv)、[step_times.csv](results/lm/step_times.csv) | 分别取验证交叉熵首次低于 2.0、3.0 的记录，累计第一步至相应步数的用时，逐组比较，并取八组中位数。两个阈值只用于事后分析。 |

表1 的总步数为 256、1024、4096、16384。第 5.1 节的方向界取这四种步数下的五步近似记录，包含 4 次无噪声运行和 128 次含噪运行。将 `matrix_summary.csv` 中 `budget` 下的 `ns5` 行与 `stochastic_seeds.csv` 中两种动量的行合并，取 `min_h_align` 的最小值和 `max_fro` 的最大值，分别为 0.95616 和 4.13837。

## 4. 重做矩阵实验

矩阵和噪声由程序生成，无需联网。[矩阵实验说明](docs/matrix.md)列出了目标函数、步长和各列数据的计算方法。

```bash
python tests/test_theory.py
python scripts/run_matrix.py
python scripts/run_stochastic.py
python scripts/analyze_descent.py
python scripts/run_stabilized.py
python scripts/plot.py --matrix-only --matrix results/rerun/matrix --out results/rerun/figures --png
```

[run_matrix.py](scripts/run_matrix.py) 和 [run_stochastic.py](scripts/run_stochastic.py) 分别完成 20 次确定性实验和 224 次含噪实验。[analyze_descent.py](scripts/analyze_descent.py) 读取这两组数据并显示读取路径。若输出目录里只有一部分输入文件，程序会列出缺失项并停止。[run_stabilized.py](scripts/run_stabilized.py) 另做 8 次一维实验。平均梯度范数只取每步更新前的迭代点，末次更新所得点单独保存。

## 5. 重做字符预测实验

### 5.1 准备语料并试运行

首次运行字符预测测试或训练时，程序会下载 [Tiny Shakespeare 原始文本](https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt)，比对 SHA-256 后保存为 `data/tiny_shakespeare/input.txt`。离线运行时，预先将原文件放在该路径，保留 LF 换行符。原文件共 1,115,394 字节，SHA-256 摘要如下。

```text
86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed
```

```bash
python tests/test_lm.py
python tests/test_matched.py
python scripts/train_lm.py smoke --out results/rerun/smoke
```

前两条命令检验文本划分、因果掩码、损失函数及四种优化器的更新。`smoke` 让 Muon、AdamW、NAG 和 Fro 各运行 40 步。正常结束时，`results/rerun/smoke/smoke.csv` 含四行结果，测试集字段为空。

### 5.2 选择学习率、训练与计时

```bash
python scripts/train_lm.py all --workers 4 --threads 2
python scripts/profile_lm.py --threads 2
python scripts/analyze_directions.py
python scripts/match_updates.py --workers 4 --threads 2
```

[字符预测实验说明](docs/lm.md)列出了模型结构、学习率选择方法、计时范围和方向对照的计算公式。

1. [train_lm.py](scripts/train_lm.py) 的 `all` 先完成 56 次候选学习率实验，将选定值写入 `selected.json`，再做 8 组共 32 次配对训练，生成 `paired.csv` 和 `curves.csv`。
2. [profile_lm.py](scripts/profile_lm.py) 在相同环境中串行重放 32 次训练，记录每步用时和 Muon 在指定步数的稳定秩。计时期间请避免同时运行其他计算任务。
3. [analyze_directions.py](scripts/analyze_directions.py) 读取 `paired.csv`，重现每组的第一批输入，分别求八个隐藏矩阵的首步校正动量的第一右奇异向量，比较四种方法在相应方向上的更新能量占比。
4. [match_updates.py](scripts/match_updates.py) 读取 `selected.json` 和 `paired.csv`，按原方法记录逐步更新长度，再替换更新方向，完成 96 次对照实验。

训练阶段也可拆开执行。`python scripts/train_lm.py tune` 只选择学习率，`python scripts/train_lm.py paired` 读取同一目录下的 `selected.json` 完成正式训练。文件须为四种方法各提供一个正的峰值学习率。若只想重跑表2的测试指标，可将 [selected.json](results/lm/selected.json) 复制到 `results/rerun/lm/` 后执行 `paired`。完整复算还需要调参、计时和方向对照的记录。

`--workers` 控制并行进程数，内存不足时可设为 `1`。`--threads` 控制每个进程的计算线程数，训练、计时和方向对照保持一致。训练中断后，若环境和参数均未变，可在 `train_lm.py all` 命令末尾加 `--resume`，沿用 `runs/` 下已完成的记录。程序会比对训练方法、学习率、实验编号、步数、线程数和 PyTorch 版本，遇到不匹配的记录会停止。更改模型、数据或训练参数后请改用新目录。

### 5.3 复算新结果

完成矩阵与字符预测实验后，用同一批新生成的数据复算统计量并绘图。

```bash
python scripts/verify.py --matrix results/rerun/matrix --lm results/rerun/lm
python scripts/verify_controls.py --matrix results/rerun/matrix --lm results/rerun/lm
python scripts/plot.py --matrix results/rerun/matrix --lm results/rerun/lm --out results/rerun/figures --png
```

两组数据的读取路径分别由 `--matrix` 和 `--lm` 指定。绘图时，`--out` 只决定图片保存在哪里。只重做一组实验时，省略另一组的输入参数，程序会使用相应的仓库数据。硬件和计算库的差异可能改变末位数字、训练轨迹和耗时。若计时程序提示训练轨迹不符，请用相同的 PyTorch 版本和线程数在同一目录重新执行第 5.2 节的训练和计时命令。

## 6. 运行测试

执行以下命令可一次运行全部测试。首次运行字符预测测试时需要下载语料，也可以按第 5.1 节的说明提前准备。

```bash
python -m unittest discover -s tests -v
```

[路径测试](tests/test_scripts.py)从仓库外运行复算脚本，并测试 `--out` 对相对路径的处理。[统计量测试](tests/test_analysis.py)覆盖计时记录的配对关系、曲线数据和首步更新。安装 NumPy 后还可以运行[理论测试](tests/test_theory.py)、[矩阵测试](tests/test_matrix.py)和完整路径测试。没有 PyTorch 时，[字符预测测试](tests/test_lm.py)和[逐步匹配测试](tests/test_matched.py)会显示 `skipped`。

## 7. 代码版本与参考资料

- [生成原始数据的程序及当时的记录（301aef7）](https://github.com/Yi1-Wang/muon-optimizer-study/tree/301aef7824ff00eb361e4e21315feeabdae238ca)
- [Jordan 等的 Muon 说明](https://kellerjordan.github.io/posts/muon/)与[参考实现](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)
- [Peng 等关于有限步 Newton–Schulz 与 Nesterov 动量的分析](https://arxiv.org/abs/2609.39595v1)
- [Li 与 Tan 关于末次驻点的分析](https://arxiv.org/abs/2610.34158v2)
- [Tiny Shakespeare 语料](https://github.com/karpathy/char-rnn/blob/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt)
