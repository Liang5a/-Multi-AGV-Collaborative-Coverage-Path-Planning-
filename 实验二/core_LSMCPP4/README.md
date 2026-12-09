# Core LS-MCPP4

多智能体覆盖路径规划（Multi-Agent Coverage Path Planning）库，基于LS-MCPP（Local Search MCPP）算法。

## 项目概述

Core LS-MCPP4 是一个用于解决大型平原农场"收割机-运粮车"异构机器人团队分层智能决策系统的算法库。该项目包含：

- **顶层**: 全局静态路径规划（基于LS-MCPP算法）
- **底层**: 局部动态调度层（基于多智能体深度强化学习）

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 基础使用

```python
from core_LSMCPP4 import MSTCPlanner, DecGraph, MCPP

# 创建地图实例
map_data = MCPP.read_map_file("path/to/map.txt")

# 创建路径规划器
planner = MSTCPlanner(map_data)

# 执行路径规划
path = planner.plan()

# 使用DecGraph进行图分解
graph = DecGraph(map_data)
decomposed = graph.decompose()
```

## 模块架构

### 核心模块

- **algorithms/**: 核心算法实现
  - `MSTCPlanner`, `MSTCStarPlanner`, `STCPlanner` - 多智能体路径规划器
  - `DecGraph` - 图分解算法
  - `LocalSearchMCPP` - 局部搜索算法

- **LS_MCPP/**: LS-MCPP算法实现
  - `LSMLocalSearchMCPP` - 重命名的LS-MCPP算法
  - `LSDecGraph` - 重命名的DecGraph
  - `Solution`, `Voronoi_sol`, `MFC_sol` - 解决方案类

- **conflict_solver/**: 冲突解决模块
  - `HighLevelPlanner`, `PBS` - 高层规划器
  - `LowLevelPlanner` - 低层规划器
  - `ReservationTable` - 资源预约表

- **MIP_MCPP/**: 混合整数规划实现
  - `MCPPPlanner` - MIP规划器

- **benchmark/**: 基准测试模块
  - `MCPP` - 问题定义类
  - `read_map_file` - 地图文件读取

## API文档

### 主要类

#### MSTCPlanner
多智能体覆盖路径规划器

```python
class MSTCPlanner:
    def __init__(self, map_data: MCPP, num_agents: int = 4):
        """初始化规划器"""
        
    def plan(self) -> List[Path]:
        """执行路径规划"""
        
    def visualize(self, save_path: str = None):
        """可视化规划结果"""
```

#### DecGraph
图分解算法，用于处理复杂地图结构

```python
class DecGraph:
    def __init__(self, graph: nx.Graph):
        """初始化图分解器"""
        
    def decompose(self) -> List[nx.Graph]:
        """分解图为子图"""
        
    def add_pairing_verts(self, v1, v2):
        """添加配对顶点"""
        
    def copy(self) -> 'DecGraph':
        """复制图实例"""
```

#### LocalSearchMCPP
局部搜索MCPP算法

```python
class LocalSearchMCPP:
    def __init__(self, map_data: MCPP, initial_solution: Solution = None):
        """初始化局部搜索器"""
        
    def search(self, max_iterations: int = 1000) -> Solution:
        """执行局部搜索"""
        
    def get_best_solution(self) -> Solution:
        """获取最优解"""
```

### 数据类型

#### MCPP
覆盖路径规划问题定义

```python
class MCPP:
    def __init__(self, width: int, height: int, obstacles: List[Tuple[int, int]]):
        """初始化MCPP问题"""
        
    @staticmethod
    def read_map_file(file_path: str) -> 'MCPP':
        """从文件读取地图数据"""
        
    def get_grid(self) -> np.ndarray:
        """获取网格表示"""
```

#### Solution
解决方案类

```python
class Solution:
    def __init__(self, paths: List[Path], cost: float):
        """初始化解决方案"""
        
    def is_valid(self) -> bool:
        """检查解决方案有效性"""
        
    def get_coverage(self) -> float:
        """获取覆盖率"""
```

## 配置和导入

项目使用模块配置系统管理复杂依赖关系：

```python
from core_LSMCPP4 import config

# 动态导入模块
module = config.get_module('algorithms.graph')
DecGraph = module.DecGraph
```

## 测试

运行测试套件：

```bash
python -m pytest test_simple.py    # 基础功能测试
python -m pytest test_partitioning.py  # 分区算法测试
python -m pytest test_core.py      # 核心模块测试
python -m pytest test_final.py     # 完整功能测试
```

## 依赖关系

### 核心依赖

- **networkx>=2.0,<3.0**: 图数据结构库
- **numpy>=1.20,<1.25**: 数值计算库
- **matplotlib>=3.0,<4.0**: 可视化库

### 开发依赖

- **pytest>=6.0,<8.0**: 测试框架
- **pytest-cov>=2.0,<4.0**: 覆盖率检查

## 版本兼容性

- **Python**: 3.8+
- **操作系统**: Windows/Linux/macOS
- **架构**: 跨平台兼容

## 贡献指南

1. 确保代码符合PEP 8规范
2. 添加适当的单元测试
3. 更新文档和API说明
4. 运行现有测试套件确保兼容性

## 许可证

该项目遵循MIT许可证。