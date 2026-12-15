# PK-TH-ML · 点堆动力学、集总热工反馈与机器学习

这个 Python 教学项目研究一个问题：给定新的工况和时刻，小型神经网络能否比“始终保持初值”更准确地预测瞬态变化？

模型用六组缓发中子点堆动力学与两个集总热节点生成合成轨迹。多层感知机（MLP）学习归一化中子密度、燃料温度和冷却剂温度相对各自初值的变化。仓库提供代码、配置和测试，运行时在本机生成数据和图表，无需下载训练集或模型权重。

## 快速开始

在项目根目录创建独立环境。推荐使用 Python 3.12，以下命令使用固定版本的依赖。

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python -m pip install --no-deps --no-build-isolation -e .
& $python -m unittest discover -s tests -v
& $python scripts/reproduce.py
```

### Linux 或 macOS

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m unittest discover -s tests -v
python scripts/reproduce.py
```

如果只想检查安装，运行到单元测试即可。完整流程会再次运行测试，然后依次检查稳态、生成样本、训练模型、评估预测并复核新工况。运行时终端会显示训练和验证误差、最佳轮次及早停计数。

> 完整运行会覆盖本地同名输出。需要保留实验记录时，请先备份 `data/generated/` 和 `results/`。只加载自己生成或来源可信的模型文件。

## 代码和配置

| 任务 | 入口 | 配置或说明 |
| --- | --- | --- |
| 验证稳态 | [run_baseline.py](scripts/run_baseline.py) | [baseline.toml](configs/baseline.toml) 控制物理参数与积分设置 |
| 按工况生成样本 | [generate_dataset.py](scripts/generate_dataset.py) | [dataset.toml](configs/dataset.toml) 控制工况数、抽样范围和时间网格 |
| 训练和评估 | [train_surrogate.py](scripts/train_surrogate.py) | [training.toml](configs/training.toml) 控制网络结构、学习率、轮数与早停 |
| 复现全流程 | [reproduce.py](scripts/reproduce.py) | [audit_dataset.toml](configs/audit_dataset.toml) 使用另一随机种子生成复核工况 |

[核心模块](src/reactor_ml/)实现物理方程、积分、采样、模型训练与评价。[单元测试](tests/)覆盖稳态平衡、数据划分、误差计算和模型选轮。[g4_model.toml](configs/g4_model.toml) 仅保留早期候选配置，当前训练入口读取 `training.toml`。

项目元数据及依赖范围见 [pyproject.toml](pyproject.toml)。[requirements.txt](requirements.txt) 引用 [requirements-lock.txt](requirements-lock.txt) 中的固定版本。

## 如何读本地报告

默认配置生成 200 条轨迹，每条含 101 个时刻。按整条工况划分为 140 条训练、30 条验证、30 条开发测试，避免相邻时刻跨集合。输入和目标的标准化参数只从训练集估计。模型采用两层各 64 个神经元的隐藏层，最多训练 600 轮，保存验证误差最低的权重。

完整流程会另生成 100 条复核轨迹，检查其参数组合与主数据集无重叠。复核数据全部用于评价。若反复根据复核结果调参，最终评价应另留一批未使用的工况。

运行后在本机打开 `results/g4/report.md`。报告对比模型与初值基线的均方根误差，并显示相对初值变化的决定系数、瞬态曲线和残差。比较两次实验时，应使用相同的复核工况，并按工况编号对照曲线。图中不同误差排名对应的工况可能随模型而变化。

## 适用范围与文件管理

这是简化的教学模型，使用合成数据和示例参数。模型忽略空间分布和两相流，代理预测也没有强制满足能量守恒。数值拟合精度不能用于推断真实装置精度或支持运行与安全决策。

仓库的 `.gitignore` 只允许跟踪列出的项目文件。新增源码或配置时，先检查内容，再将文件路径加入清单。数据、训练权重、结果、日志、开发环境和缓存保留在本机。请勿将账号、访问令牌或个人路径写入已跟踪的文件。
