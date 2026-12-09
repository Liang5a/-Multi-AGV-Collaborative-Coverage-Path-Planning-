# **中文：**
# 多农机协同覆盖路径规划

本项目实现了一种双层协同架构的多农机作业路径规划方案。上层基于改进 LS-MCPP 算法完成多收割机全局覆盖路径规划，通过温度机制优化与采样策略改进提升全局探索能力；下层基于 MATS-LP 算法实现多运粮车动态对接路径规划，通过步长触发的预警机制实现运粮车与收割机的时序协同匹配。

## 项目结构

```
.
├── 实验一/                          # 改进 LS-MCPP 性能对比实验
│   ├── 对照组/                      # 原 LS-MCPP 算法
│   ├── 实验组1/                     # 完整改进 LS-MCPP（温度机制 + 采样优化）
│   └── 实验组2/                     # 仅引入温度机制的改进 LS-MCPP
├── 实验二/                          # 协同策略性能对比实验
│   ├── main1_v2(算法完成 主运行文件源文件).py   # 主运行文件，生成收割机全覆盖路径与运粮车对接路径
│   ├── main（运粮车0动画）.py        # 运粮车0 动画可视化（需先运行主文件）
│   ├── main（运粮车1动画）.py        # 运粮车1 动画可视化
│   ├── main（运粮车2动画）.py        # 运粮车2 动画可视化
│   ├── main（运粮车3动画）.py        # 运粮车3 动画可视化
│   ├── core_LSMCPP4/               # LS-MCPP 核心算法模块
│   ├── env/                         # 环境配置
│   ├── mcts_cpp/                    # MCTS C++ 扩展模块
│   └── maps/                        # 地图文件
└── README.md
```

## 实验简介

### 实验一：改进 LS-MCPP 性能对比实验

在 40×40 栅格无障碍标准作业区域中配置 4 台收割机完成农田全覆盖，各农机初始部署于农田四角。

| 组别 | 说明 |
|------|------|
| **对照组** | 原 LS-MCPP 算法 |
| **实验组1** | 完整改进 LS-MCPP（温度机制 + 采样优化）|
| **实验组2** | 仅引入温度机制的改进 LS-MCPP|

**评估指标：** 全覆盖总时间、任务平均成本、负载标准差。

### 实验二：协同策略性能对比实验

在实验一配置基础上新增 4 台运粮车，同样布设于 40×40 栅格地图四角。分别采用传统协同策略（固定满载阈值触发 + 被动响应等待）与改进协同策略（提前启动式步长触发预警）进行对比测试。

**评估指标：** 收割机平均等待时间、任务整体完成时间。

## 运行环境

- **操作系统：** Ubuntu（推荐通过 VirtualBox 虚拟机搭建）
- **Python 版本：** 3.8.10+
- **C/C++ 编译工具：** CMake、g++、build-essential
- **ONNX Runtime：** 1.14.1（Linux x64）
- **编程开发工具：** Trae / Cursor / VS Code

## 安装与配置

### 1. 安装系统依赖

```bash
sudo apt update
sudo apt install cmake g++ build-essential python3 python3-pip
```

### 2. 安装 ONNX Runtime

```bash
wget https://github.com/microsoft/onnxruntime/releases/download/v1.14.1/onnxruntime-linux-x64-1.14.1.tgz \
    && tar -xf onnxruntime-linux-x64-1.14.1.tgz \
    && sudo cp onnxruntime-linux-x64-1.14.1/lib/* /usr/lib/ \
    && sudo cp onnxruntime-linux-x64-1.14.1/include/* /usr/include/
```

### 3. 安装 Python 依赖

各实验目录下提供了 `requirements.txt` / `requirements2.txt`，按需安装：

```bash
# 实验一 - 对照组
pip3 install -r 实验一/对照组/requirements.txt
pip3 install -r 实验一/对照组/requirements2.txt

# 实验一 - 实验组1 / 实验组2
pip3 install -r 实验一/实验组1/requirements2.txt

# 实验二
pip3 install -r 实验二/core_LSMCPP4/requirements.txt
```

主要 Python 依赖包括：`numpy`、`scipy`、`matplotlib`、`networkx`、`torch`、`gurobipy`、`pogema`、`pybind11`、`cppimport` 等。


## 算法参数

| 参数 | 参数值 | 含义 |
|------|--------|------|
| 初始温度 | 7.0 | 模拟退火初始温度 |
| 温度衰减系数 | 0.996 | 温度衰减率 |
| 温度下界 | 0.01 | 防止温度归零的下界 |
| 温度回升触发阈值 | 800 | 连续无改进迭代次数阈值 |
| 最大迭代次数 | 4000 | 算法最大迭代轮数 |
| 收割机数量 | 4 | 参与全覆盖作业的收割机数量 |
| 学习率 | 0.005 | 算子权重更新学习率 |

## 核心模块说明

- **`core_LSMCPP4/`**：LS-MCPP 算法核心实现，包含覆盖路径规划的初始化、迭代优化与结果输出模块。
- **`env/`**：栅格地图环境配置，定义农机作业场景。
- **`mcts_cpp/`**：MATS-LP 算法的 C++ 扩展模块，提供蒙特卡洛树搜索的高效实现。
- **`onnxruntime-linux-x64-1.14.1/`**：ONNX Runtime 运行时，用于加载 CostTracer 预训练模型。
- **`cost-tracer.onnx`**：CostTracer 预训练权重文件，用于多智能体路径代价评估。

## 说明

> **本开源项目未用于任何商业活动。**

- **开源目的：** 本项目仅用于技术交流与学习，展示多农机协同覆盖路径规划方法的代码实现。
- **数据声明：** 本仓库不上传任何实验数据（包括日志文件、路径节点集合、动画渲染输出等），仅包含代码与配置文件。运行代码后将自动在对应目录下生成相关输出。
- **适用场景：** 当前在理想化栅格地图下开展，未考虑农机对接耗时与运粮车往返转运损耗，后续可引入时间窗约束与运粮车容量限制，结合实际转运流程优化调度策略，以增强对真实农田作业场景的适配能力。
- **免责声明：** 本项目基于 LS-MCPP 和 MATS-LP 等开源工作进行二次开发，本项目代码按"现状"提供，不提供任何明示或暗示的担保，使用者需自行承担使用风险。

## 致谢

本项目基于以下开源工作：

- **LS-MCPP**：Tang J, Ma H. *Large-scale multi-robot coverage path planning via local search*. AAAI 2024. [GitHub](https://github.com/Multi-robot-Cooperative-Path-Planning/ls-mcpp)
- **MATS-LP**：Skrynnik A, Andreychuk A, Yakovlev K, et al. *Decentralized Monte Carlo Tree Search for Partially Observable Multi-agent Pathfinding*. [arXiv:2312.15908](https://arxiv.org/abs/2312.15908) | [GitHub](https://github.com/AIRI-Institute/mats-lp)

---

# **ENGLISH:**
# Multi-AGV Collaborative Coverage Path Planning

This project implements a two-layer collaborative architecture for multi-AGV path planning. The upper layer employs the improved LS-MCPP algorithm to complete global coverage path planning for multiple harvesters, enhancing global exploration through temperature mechanism optimization and sampling strategy improvement. The lower layer utilizes the MATS-LP algorithm to implement dynamic docking path planning for multiple grain transport vehicles, achieving temporal collaborative matching between transport vehicles and harvesters through a step-triggered early-warning mechanism.

## Project Structure

```
.
├── Experiment 1/                   # Improved LS-MCPP performance comparison
│   ├── Control Group/              # Original LS-MCPP algorithm
│   ├── Experimental Group 1/       # Full improved LS-MCPP (temperature mechanism + sampling optimization)
│   └── Experimental Group 2/       # Improved LS-MCPP with temperature mechanism only
├── Experiment 2/                   # Collaborative strategy performance comparison
│   ├── main1_v2(algorithm complete, main entry).py   # Main entry, generates harvester coverage paths and transport vehicle docking paths
│   ├── main(grain vehicle 0 animation).py  # Grain vehicle 0 animation (requires main entry to run first)
│   ├── main(grain vehicle 1 animation).py  # Grain vehicle 1 animation
│   ├── main(grain vehicle 2 animation).py  # Grain vehicle 2 animation
│   ├── main(grain vehicle 3 animation).py  # Grain vehicle 3 animation
│   ├── core_LSMCPP4/               # LS-MCPP core algorithm module
│   ├── env/                         # Environment configuration
│   ├── mcts_cpp/                    # MCTS C++ extension module
│   └── maps/                        # Map files
└── README.md
```

## Experiment Overview

### Experiment 1: Improved LS-MCPP Performance Comparison

Four harvesters are deployed in a 40×40 obstacle-free standard grid field, with each vehicle initially positioned at a corner of the field. Each group is run 10 times with different random seeds, and evaluation metrics are averaged.

| Group | Description |
|-------|-------------|
| **Control Group** | Original LS-MCPP algorithm |
| **Experimental Group 1** | Full improved LS-MCPP (temperature mechanism + sampling optimization) |
| **Experimental Group 2** | Improved LS-MCPP with temperature mechanism only |

**Evaluation Metrics:** Total coverage time, average task cost, load standard deviation.

### Experiment 2: Collaborative Strategy Performance Comparison

Four grain transport vehicles are added to the Experiment 1 configuration, also positioned at the four corners of the 40×40 grid. Traditional collaborative strategy (fixed full-load threshold trigger + passive response waiting) and improved collaborative strategy (early-start step-triggered early warning) are compared.

**Evaluation Metrics:** Average harvester waiting time, overall task completion time.

## Runtime Environment

- **OS:** Ubuntu (recommended via VirtualBox VM)
- **Python Version:** 3.8.10+
- **C/C++ Build Tools:** CMake, g++, build-essential
- **ONNX Runtime:** 1.14.1 (Linux x64)
- **Development Tools:** Trae / Cursor / VS Code

## Installation & Configuration

### 1. Install System Dependencies

```bash
sudo apt update
sudo apt install cmake g++ build-essential python3 python3-pip
```

### 2. Install ONNX Runtime

```bash
wget https://github.com/microsoft/onnxruntime/releases/download/v1.14.1/onnxruntime-linux-x64-1.14.1.tgz \
    && tar -xf onnxruntime-linux-x64-1.14.1.tgz \
    && sudo cp onnxruntime-linux-x64-1.14.1/lib/* /usr/lib/ \
    && sudo cp onnxruntime-linux-x64-1.14.1/include/* /usr/include/
```

### 3. Install Python Dependencies

Each experiment directory provides `requirements.txt` / `requirements2.txt`. Install as needed:

```bash
# Experiment 1 - Control Group
pip3 install -r 实验一/对照组/requirements.txt
pip3 install -r 实验一/对照组/requirements2.txt

# Experiment 1 - Experimental Group 1 / Experimental Group 2
pip3 install -r 实验一/实验组1/requirements2.txt

# Experiment 2
pip3 install -r 实验二/core_LSMCPP4/requirements.txt
```

Key Python dependencies include: `numpy`, `scipy`, `matplotlib`, `networkx`, `torch`, `gurobipy`, `pogema`, `pybind11`, `cppimport`, etc.

## Algorithm Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Initial Temperature | 7.0 | Simulated annealing initial temperature |
| Temperature Decay Coefficient | 0.996 | Temperature decay rate |
| Temperature Lower Bound | 0.01 | Lower bound to prevent temperature from reaching zero |
| Temperature Reheat Trigger Threshold | 800 | Consecutive no-improvement iteration threshold |
| Max Iterations | 4000 | Maximum algorithm iterations |
| Number of Harvesters | 4 | Number of harvesters participating in coverage |
| Learning Rate | 0.005 | Operator weight update learning rate |

## Core Modules

- **`core_LSMCPP4/`**: Core implementation of the LS-MCPP algorithm, including initialization, iterative optimization, and result output for coverage path planning.
- **`env/`**: Grid map environment configuration, defining the agricultural operation scenario.
- **`mcts_cpp/`**: C++ extension module for the MATS-LP algorithm, providing an efficient Monte Carlo Tree Search implementation.
- **`onnxruntime-linux-x64-1.14.1/`**: ONNX Runtime, used to load the CostTracer pre-trained model.
- **`cost-tracer.onnx`**: CostTracer pre-trained weight file, used for multi-agent path cost evaluation.

## Notes

> **This open-source project is not used for any commercial activities.**

- **Open-Source Purpose:** This project is intended solely for technical exchange and learning, demonstrating the code implementation of the multi-AGV collaborative coverage path planning method.
- **Data Statement:** This repository does not upload any experimental data (including log files, path node sets, animation rendering outputs, etc.). Only code and configuration files are included. Running the code will automatically generate relevant outputs in the corresponding directories.
- **Applicable Scenarios:** Currently conducted on idealized grid maps without considering AGV docking time and grain transport vehicle round-trip transport losses. Future work may incorporate time-window constraints and transport vehicle capacity limits to optimize scheduling strategies for real-world agricultural scenarios.
- **Disclaimer:** This project is a secondary development based on open-source works such as LS-MCPP and MATS-LP. The code is provided "as is" without any express or implied warranties. Users assume all risks associated with its use.

## Acknowledgments

This project is based on the following open-source works:

- **LS-MCPP**: Tang J, Ma H. *Large-scale multi-robot coverage path planning via local search*. AAAI 2024. [GitHub](https://github.com/Multi-robot-Cooperative-Path-Planning/ls-mcpp)
- **MATS-LP**: Skrynnik A, Andreychuk A, Yakovlev K, et al. *Decentralized Monte Carlo Tree Search for Partially Observable Multi-agent Pathfinding*. [arXiv:2312.15908](https://arxiv.org/abs/2312.15908) | [GitHub](https://github.com/AIRI-Institute/mats-lp)
