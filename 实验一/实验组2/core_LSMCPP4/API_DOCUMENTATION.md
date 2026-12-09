# Core LS-MCPP4 API 文档

## 目录

1. [核心算法模块 (algorithms/)](#核心算法模块-algorithms)
2. [LS-MCPP模块 (LS_MCPP/)](#ls-mcpp模块-ls_mcpp)
3. [冲突解决模块 (conflict_solver/)](#冲突解决模块-conflict_solver)
4. [MIP-MCPP模块 (MIP_MCPP/)](#mip-mcpp模块-mip_mcpp)
5. [基准测试模块 (benchmark/)](#基准测试模块-benchmark)
6. [配置模块 (config.py)](#配置模块-configpy)

## 核心算法模块 (algorithms/)

### MSTCPlanner 类

多智能体覆盖路径规划器，实现MSTC算法。

```python
class MSTCPlanner:
    """
    多智能体覆盖路径规划器
    
    基于MSTC算法，为多个智能体生成覆盖路径。
    """
    
    def __init__(self, map_data: MCPP, num_agents: int = 4):
        """
        初始化规划器
        
        Args:
            map_data (MCPP): 地图数据
            num_agents (int): 智能体数量，默认4个
        """
        
    def plan(self) -> List[Path]:
        """
        执行路径规划
        
        Returns:
            List[Path]: 每个智能体的路径列表
        """
        
    def visualize(self, save_path: str = None):
        """
        可视化规划结果
        
        Args:
            save_path (str): 保存路径，如果为None则显示
        """
```

### DecGraph 类

图分解算法，用于处理复杂地图结构。

```python
class DecGraph:
    """
    图分解算法
    
    将复杂地图分解为多个子图，便于多智能体路径规划。
    """
    
    def __init__(self, graph: nx.Graph):
        """
        初始化图分解器
        
        Args:
            graph (nx.Graph): NetworkX图对象
        """
        
    def decompose(self) -> List[nx.Graph]:
        """
        分解图为子图
        
        Returns:
            List[nx.Graph]: 分解后的子图列表
        """
        
    def add_pairing_verts(self, v1, v2):
        """
        添加配对顶点
        
        Args:
            v1: 第一个顶点
            v2: 第二个顶点
        """
        
    def del_pairing_verts(self, v1, v2):
        """
        删除配对顶点
        
        Args:
            v1: 第一个顶点
            v2: 第二个顶点
        """
        
    def copy(self) -> 'DecGraph':
        """
        复制图实例
        
        Returns:
            DecGraph: 新的图实例
        """
```

### LocalSearchMCPP 类

局部搜索MCPP算法。

```python
class LocalSearchMCPP:
    """
    局部搜索MCPP算法
    
    通过局部搜索优化覆盖路径规划解决方案。
    """
    
    def __init__(self, map_data: MCPP, initial_solution: Solution = None):
        """
        初始化局部搜索器
        
        Args:
            map_data (MCPP): 地图数据
            initial_solution (Solution): 初始解决方案
        """
        
    def search(self, max_iterations: int = 1000) -> Solution:
        """
        执行局部搜索
        
        Args:
            max_iterations (int): 最大迭代次数
            
        Returns:
            Solution: 优化后的解决方案
        """
        
    def get_best_solution(self) -> Solution:
        """
        获取最优解
        
        Returns:
            Solution: 当前最优解决方案
        """
```

## LS-MCPP模块 (LS_MCPP/)

### LSMLocalSearchMCPP 类

重命名的LS-MCPP算法实现。

```python
class LSMLocalSearchMCPP:
    """
    LS-MCPP算法的重命名实现
    
    继承自core_LSMCPP3的完整实现。
    """
    
    def __init__(self, map_data: MCPP, num_agents: int = 4):
        """
        初始化LS-MCPP规划器
        
        Args:
            map_data (MCPP): 地图数据
            num_agents (int): 智能体数量
        """
```

### Solution 类

解决方案类，存储路径规划结果。

```python
class Solution:
    """
    解决方案类
    
    存储路径规划的结果和相关信息。
    """
    
    def __init__(self, paths: List[Path], cost: float):
        """
        初始化解决方案
        
        Args:
            paths (List[Path]): 路径列表
            cost (float): 解决方案成本
        """
        
    def is_valid(self) -> bool:
        """
        检查解决方案有效性
        
        Returns:
            bool: 是否有效
        """
        
    def get_coverage(self) -> float:
        """
        获取覆盖率
        
        Returns:
            float: 覆盖率百分比
        """
```

## 冲突解决模块 (conflict_solver/)

### HighLevelPlanner 类

高层规划器，处理多智能体冲突。

```python
class HighLevelPlanner:
    """
    高层规划器
    
    处理多智能体之间的冲突检测和解决。
    """
    
    def __init__(self, map_data: MCPP, agents: List[Agent]):
        """
        初始化高层规划器
        
        Args:
            map_data (MCPP): 地图数据
            agents (List[Agent]): 智能体列表
        """
        
    def plan(self) -> Dict[Agent, Path]:
        """
        执行高层规划
        
        Returns:
            Dict[Agent, Path]: 每个智能体的路径
        """
```

### PBS 类

优先级搜索算法。

```python
class PBS:
    """
    优先级搜索算法
    
    用于解决多智能体路径规划中的冲突。
    """
    
    def __init__(self, map_data: MCPP, agents: List[Agent]):
        """
        初始化PBS算法
        
        Args:
            map_data (MCPP): 地图数据
            agents (List[Agent]): 智能体列表
        """
```

## MIP-MCPP模块 (MIP_MCPP/)

### MCPPPlanner 类

混合整数规划MCPP规划器。

```python
class MCPPPlanner:
    """
    混合整数规划MCPP规划器
    
    使用数学规划方法解决覆盖路径规划问题。
    """
    
    def __init__(self, map_data: MCPP, num_agents: int = 4):
        """
        初始化MIP规划器
        
        Args:
            map_data (MCPP): 地图数据
            num_agents (int): 智能体数量
        """
        
    def solve(self) -> Solution:
        """
        求解MIP问题
        
        Returns:
            Solution: 最优解决方案
        """
```

## 基准测试模块 (benchmark/)

### MCPP 类

覆盖路径规划问题定义。

```python
class MCPP:
    """
    覆盖路径规划问题定义
    
    定义MCPP问题的基本属性和方法。
    """
    
    def __init__(self, width: int, height: int, obstacles: List[Tuple[int, int]]):
        """
        初始化MCPP问题
        
        Args:
            width (int): 地图宽度
            height (int): 地图高度
            obstacles (List[Tuple[int, int]]): 障碍物位置列表
        """
        
    @staticmethod
    def read_map_file(file_path: str) -> 'MCPP':
        """
        从文件读取地图数据
        
        Args:
            file_path (str): 地图文件路径
            
        Returns:
            MCPP: 地图数据对象
        """
        
    def get_grid(self) -> np.ndarray:
        """
        获取网格表示
        
        Returns:
            np.ndarray: 网格矩阵
        """
```

## 配置模块 (config.py)

### 配置函数

模块配置和导入管理。

```python
def get_module(module_name: str) -> ModuleType:
    """
    动态获取模块
    
    Args:
        module_name (str): 模块名称
        
    Returns:
        ModuleType: 模块对象
    """
    

def configure_imports():
    """
    配置导入路径
    
    解决循环导入和相对导入问题。
    """
    

def check_dependencies() -> bool:
    """
    检查依赖关系
    
    Returns:
        bool: 依赖是否完整
    """
```

## 数据类型定义

### SampleType 枚举

```python
class SampleType(Enum):
    """样本类型枚举"""
    RANDOM = "random"
    UNIFORM = "uniform"
    STRATIFIED = "stratified"
```

### PoolType 枚举

```python
class PoolType(Enum):
    """池类型枚举"""
    FIXED = "fixed"
    DYNAMIC = "dynamic"
    ADAPTIVE = "adaptive"
```

### PrioType 枚举

```python
class PrioType(Enum):
    """优先级类型枚举"""
    FIFO = "fifo"
    LIFO = "lifo"
    PRIORITY = "priority"
```

## 使用示例

### 基本用法

```python
from core_LSMCPP4 import MSTCPlanner, DecGraph, MCPP

# 创建地图
map_data = MCPP.read_map_file("map.txt")

# 创建规划器
planner = MSTCPlanner(map_data, num_agents=4)

# 执行规划
paths = planner.plan()

# 可视化结果
planner.visualize("result.png")
```

### 高级用法

```python
from core_LSMCPP4 import LSMLocalSearchMCPP, HighLevelPlanner

# 使用LS-MCPP算法
ls_planner = LSMLocalSearchMCPP(map_data)
solution = ls_planner.search(max_iterations=1000)

# 使用冲突解决
high_level_planner = HighLevelPlanner(map_data, agents)
conflict_free_paths = high_level_planner.plan()
```

## 故障排除

### 常见问题

1. **导入错误**: 确保所有依赖库已正确安装
2. **内存不足**: 对于大型地图，考虑使用分块处理
3. **性能问题**: 优化算法参数，减少迭代次数

### 调试技巧

```python
# 启用详细日志
import logging
logging.basicConfig(level=logging.DEBUG)

# 检查依赖
from core_LSMCPP4.config import check_dependencies
if check_dependencies():
    print("所有依赖正常")
```