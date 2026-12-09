# ================================================================================
# 动态环境创建模块 - core_dynamic_project/env/create_env.py
# ================================================================================
# 功能：为多智能体路径规划创建动态仿真环境
# 主要组件：
#   1. DecMAPFConfig - 环境配置类
#   2. ProvideGlobalObstacles - 全局障碍物信息包装器
#   3. create_env_base - 基础环境创建函数
#   4. MultiMapWrapper - 多地图支持包装器（地图注册表匹配）
#   5. ProvideStaticGuidance - 静态路径引导包装器
# ================================================================================

import gymnasium
import numpy as np
from pogema.animation import AnimationConfig, AnimationMonitor

# pogema_v0: 核心多智能体路径规划环境
from pogema import pogema_v0

import re
from copy import deepcopy
from pogema import GridConfig
from pogema.wrappers.metrics import LifeLongAverageThroughputMetric
from pogema.wrappers.multi_time_limit import MultiTimeLimit

# ================================================================================
# 地图注册表导入 - 支持多种导入路径的兼容性处理
# ================================================================================
# MAPS_REGISTRY: 存储预定义地图的字典，键为地图名称，值为地图数据
# 用于MultiMapWrapper进行地图匹配和加载
try:
    from core_dynamic_project.env.custom_maps import MAPS_REGISTRY
except Exception:
    try:
        from env.custom_maps import MAPS_REGISTRY
    except Exception:
        MAPS_REGISTRY = {}  # 如果导入失败，使用空字典作为回退

from pogema.generator import generate_new_target
from typing import Literal

from env.warehouse_wfi import WarehouseWFI


# ================================================================================
# 环境配置类 - DecMAPFConfig
# ================================================================================
# 继承自pogema的GridConfig，专门用于分布式多智能体路径规划(DecMAPF)
# 配置环境的各种参数，包括碰撞系统、观测类型、智能体数量等
class DecMAPFConfig(GridConfig):
    # 碰撞系统类型：'soft'表示软碰撞（智能体可以重叠但有惩罚）
    collision_system: Literal['soft'] = 'soft'
    
    # 到达目标后的行为：'restart'表示重新分配新目标
    on_target: Literal['restart'] = 'restart'
    
    # 观测类型：'POMAPF'表示部分可观测的多智能体路径规划
    observation_type: Literal['POMAPF'] = 'POMAPF'
    
    # 自动重置：False表示需要手动调用reset()
    auto_reset: Literal[False] = False

    # 智能体数量：默认64个智能体
    num_agents: int = 64
    
    # 观测半径：每个智能体能观测到的周围格子数
    obs_radius: int = 5
    
    # 最大回合步数：超过此步数后回合结束
    max_episode_steps: int = 512
    
    # 是否启用动画：True时会生成可视化动画
    with_animation: bool = False


# ================================================================================
# 全局信息提供包装器 - ProvideGlobalObstacles
# ================================================================================
# 为环境添加全局信息访问接口，允许外部代码获取完整的环境状态
# 这对于路径规划算法和分析工具非常重要
class ProvideGlobalObstacles(gymnasium.Wrapper):
    
    def get_global_obstacles(self):
        """获取全局障碍物地图
        
        Returns:
            list: 二维列表，1表示障碍物，0表示空地
                 格式为 obstacles[row][col] 或 obstacles[y][x]
        """
        return self.grid.get_obstacles().astype(int).tolist()

    def get_global_agents_xy(self):
        """获取所有智能体的当前位置
        
        Returns:
            list: 智能体位置列表，每个元素为(x, y)坐标元组
        """
        return self.grid.get_agents_xy()

    def get_global_targets_xy(self):
        """获取所有智能体的当前目标位置
        
        Returns:
            list: 目标位置列表，每个元素为(x, y)坐标元组
        """
        return self.grid.get_targets_xy()

    def get_lifelong_global_targets_xy(self):
        """生成长期目标序列（用于终身学习场景）
        
        为每个智能体生成一系列目标点，总路径长度超过max_episode_steps+100
        这用于需要持续运行的长期任务场景
        
        Returns:
            list: 每个智能体的目标序列，格式为 [[agent0_goals], [agent1_goals], ...]
        """
        all_goals = [[] for _ in range(self.grid_config.num_agents)]
        # all_goals = []
        # cur_goals = self.grid.get_targets_xy()  # 获取当前目标
        # # generators = deepcopy(self.random_generators)  # 复制随机数生成器
        
        # # # 为每个智能体生成目标序列
        # # for agent_idx in range(self.grid_config.num_agents):
        # #     distance = 0  # 累计路径长度
        # #     cur_goal = cur_goals[agent_idx]  # 当前目标
        # #     goals = [cur_goal]  # 目标序列，从当前目标开始
            
        # # 获取自定义目标点列表（从底层WarehouseWFI实例）
        # custom_targets = []
        # if hasattr(self, 'env') and hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, 'possible_locations'):
        #     custom_targets = self.env.unwrapped.possible_locations.get('targets', [])
    
        # # 为每个智能体生成目标序列
        # for agent_idx in range(self.grid_config.num_agents):
        #     distance = 0  # 累计路径长度
        #     cur_goal = cur_goals[agent_idx]  # 当前目标
        #     goals = [cur_goal]  # 目标序列，从当前目标开始
        
        #     # 持续生成新目标直到路径长度足够
        #     target_idx = 0  # 目标点索引，用于轮询
        #     loop_count = 0  # 防止无限循环的计数器
        #     max_loops = 0  # 最大循环次数
            
        #     while distance < self.grid_config.max_episode_steps + 100 and loop_count < max_loops:
        #         loop_count += 1
                
        #         if custom_targets:
        #             # 从自定义目标点中轮询选择
        #             new_goal = custom_targets[target_idx % len(custom_targets)]
        #             target_idx += 1
        #         else:
        #             # 后备方案：如果没有自定义目标点，使用当前目标
        #             new_goal = cur_goal
                
        #         # 计算曼哈顿距离并累加到总路径长度
        #         distance += abs(cur_goal[0] - new_goal[0]) + abs(cur_goal[1] - new_goal[1])
        #         cur_goal = new_goal
        #         goals.append(cur_goal)
            
        #     all_goals.append(goals)
        return all_goals



# ================================================================================
# 基础环境创建函数 - create_env_base
# ================================================================================
# 根据配置创建完整的多智能体路径规划环境
# 包含必要的包装器：全局信息访问、多地图支持、时间限制、性能指标等
def create_env_base(config: DecMAPFConfig, custom_starts=None, custom_targets=None, map_file=None):
    """创建基础的多智能体路径规划环境
    
    Args:
        config (DecMAPFConfig): 环境配置对象
        custom_starts: 自定义起始位置列表 [(x1,y1), (x2,y2), ...] (可选)
        custom_targets: 自定义目标位置列表 [(x1,y1), (x2,y2), ...] (可选)
        map_file: 地图文件路径，如果为 None 则使用默认地图
        
    Returns:
        gymnasium.Env: 包装后的环境对象
        
    环境包装顺序：
        1. 基础环境 (pogema_v0 或 WarehouseWFI)
        2. ProvideGlobalObstacles (全局信息访问)
        3. MultiMapWrapper (多地图支持) 或其他包装器
        4. AnimationMonitor (可选，用于可视化)
    """
    
    # 特殊地图：使用空地图表示自定义仓库环境
    if config.map_name == '':
        # 创建仓库专用环境（支持自定义起始点和目标点）
        env = WarehouseWFI(
            grid_config=config,
            custom_starts=custom_starts,
            custom_targets=custom_targets,
            map_file=map_file
        )
        
        # 添加全局信息访问能力
        env = ProvideGlobalObstacles(env)
        
        # 添加时间限制（防止无限运行）
        env = MultiTimeLimit(env, config.max_episode_steps)
        
        # 添加长期平均吞吐量指标（性能评估）
        env = LifeLongAverageThroughputMetric(env)
    else:
        # 标准pogema环境已被禁用，必须使用空地图
        raise ValueError(f"不支持的地图名称: '{config.map_name}'。请使用空地图名称 '' 来启用自定义位置功能。")

    # 可选：添加动画监控（用于可视化和调试）
    if config.with_animation:
        env = AnimationMonitor(env, AnimationConfig(directory='renders', show_lines=True))
    
    return env


# ================================================================================
# 多地图支持包装器 - MultiMapWrapper
# ================================================================================
# 支持从地图注册表(MAPS_REGISTRY)中动态加载和切换地图
# 使用正则表达式匹配地图名称，支持随机选择匹配的地图
# 注意：这是导致"No map matching"错误的关键组件
class MultiMapWrapper(gymnasium.Wrapper):
    """多地图支持包装器
    
    功能：
    1. 根据map_name模式从MAPS_REGISTRY中查找匹配的地图
    2. 在每次reset时随机选择一个匹配的地图
    3. 动态更新环境的地图配置
    
    潜在问题：
    - 如果MAPS_REGISTRY中没有匹配的地图，会抛出KeyError
    - 这是导致"No map matching: floor_small"错误的根源
    """
    
    def __init__(self, env):
        """初始化多地图包装器
        
        Args:
            env: 被包装的环境对象
            
        Raises:
            KeyError: 当MAPS_REGISTRY中没有匹配的地图时
        """
        super().__init__(env)
        self._configs = []  # 存储匹配的地图配置列表
        self._rnd = np.random.default_rng(self.grid_config.seed)  # 随机数生成器
        
        # 获取地图名称模式（支持正则表达式）
        pattern = self.grid_config.map_name

        # 如果指定了地图名称模式，则进行匹配
        if pattern:
            matched_keys = []  # 存储匹配的地图名称
            
            # 遍历地图注册表，查找匹配的地图
            for map_name in sorted(MAPS_REGISTRY):
                # 使用正则表达式匹配地图名称
                if re.match(pattern, map_name):
                    matched_keys.append(map_name)
                    
                    # 为匹配的地图创建配置
                    cfg = deepcopy(self.grid_config)
                    cfg.map = MAPS_REGISTRY[map_name]  # 设置地图数据
                    cfg.map_name = map_name  # 设置地图名称
                    cfg = GridConfig(**cfg.dict())  # 重新构造配置对象
                    self._configs.append(cfg)
            
            # 调试信息：显示匹配结果
            print(f"DEBUG: MultiMapWrapper matched keys for pattern '{pattern}': {matched_keys}")
            
            # 关键检查：如果没有匹配的地图，抛出错误
            # 这是导致"No map matching: floor_small"错误的地方
            if not self._configs:
                raise KeyError(f"No map matching: {pattern}")

    def reset(self, seed=None, **kwargs):
        """重置环境并随机选择地图
        
        Args:
            seed: 随机种子
            **kwargs: 其他重置参数
            
        Returns:
            环境重置后的观测
        """
        # 更新随机数生成器
        self._rnd = np.random.default_rng(seed)
        
        # 如果有可用的地图配置，随机选择一个
        if self._configs is not None and len(self._configs) >= 1:
            # 随机选择地图索引
            map_idx = self._rnd.integers(0, len(self._configs))
            cfg = deepcopy(self._configs[map_idx])
            
            # 更新环境的地图配置
            self.env.unwrapped.grid_config = cfg
            self.env.unwrapped.grid_config.seed = seed
            
            # 调试信息：显示选择的地图
            print(f"DEBUG: MultiMapWrapper selected map: {cfg.map_name} (index {map_idx})")
        
        # 调用底层环境的reset方法
        return self.env.reset(seed=seed, **kwargs)


# ================================================================================
# 静态路径引导包装器 - ProvideStaticGuidance
# ================================================================================
# 为环境提供静态路径引导功能，支持静态路径的注入和查询
# 这是实现静态-动态结合路径规划的关键组件
# 后面这些不是源头文件内容，先不用管
# class ProvideStaticGuidance(gymnasium.Wrapper):
#     """静态路径引导包装器
    
#     功能：
#     1. 存储和管理每个智能体的静态路径
#     2. 提供路径查询接口（检查点是否在路径上）
#     3. 计算到最近路径点的距离
    
#     用法：
#         env = ProvideStaticGuidance(env)
#         env.set_static_paths(plans)  # 注入静态路径
        
#     静态路径格式：
#         plans: list 或 dict
#         - list: plans[i] 是智能体i的路径，每个路径是(x,y)坐标的可迭代对象
#         - dict: {agent_id: path} 的字典格式
#     """
    
#     def __init__(self, env):
#         """初始化静态路径引导包装器
        
#         Args:
#             env: 被包装的环境对象
#         """
#         super().__init__(env)
        
#         # 存储静态路径：agent_id -> list of (x,y) coordinates
#         self.static_paths = {}
        
#         # 预计算的集合，用于快速成员检测（优化性能）
#         # agent_id -> set of (x,y) tuples
#         self._static_sets = {}

#     def set_static_paths(self, plans):
#         """设置静态路径
        
#         Args:
#             plans: 静态路径数据，支持以下格式：
#                   - list: [path0, path1, ...] 按智能体ID索引
#                   - dict: {agent_id: path, ...} 字典格式
                  
#         每个path应该是(x,y)坐标的可迭代对象
#         """
#         try:
#             # 支持字典格式的路径数据
#             if isinstance(plans, dict):
#                 self.static_paths = {int(k): list(v) for k, v in plans.items()}
#             else:
#                 # 支持列表格式，按索引对应智能体ID
#                 self.static_paths = {i: list(p) for i, p in enumerate(plans)}

#             # 构建集合用于快速查找（将坐标转换为元组）
#             # 这大大提高了is_on_static_path的查询效率
#             self._static_sets = {
#                 i: set(tuple(cell) for cell in path) 
#                 for i, path in self.static_paths.items()
#             }
            
#         except Exception as e:
#             print(f"ProvideStaticGuidance.set_static_paths 错误: {e}")

#     def is_on_static_path(self, agent_id, cell):
#         """检查指定位置是否在智能体的静态路径上
        
#         Args:
#             agent_id (int): 智能体ID
#             cell (tuple): 位置坐标 (x, y)
            
#         Returns:
#             bool: True如果位置在静态路径上，False否则
            
#         这个方法用于验证坐标转换的正确性和路径引导的有效性
#         """
#         try:
#             # 将坐标转换为元组并在对应智能体的路径集合中查找
#             return tuple(cell) in self._static_sets.get(int(agent_id), set())
#         except Exception:
#             return False

#     def nearest_static_distance(self, agent_id, cell):
#         """计算指定位置到智能体静态路径的最近曼哈顿距离
        
#         Args:
#             agent_id (int): 智能体ID
#             cell (tuple): 位置坐标 (x, y)
            
#         Returns:
#             int or None: 最近距离（曼哈顿距离），如果没有路径则返回None
            
#         用途：
#         - 评估智能体偏离静态路径的程度
#         - 实现路径引导的奖励函数
#         """
#         try:
#             px = tuple(cell)  # 确保坐标是元组格式
#             path = self.static_paths.get(int(agent_id), [])
            
#             if not path:
#                 return None  # 没有静态路径
            
#             # 简单线性扫描计算最小曼哈顿距离
#             # 注意：路径通常不长，所以线性扫描是可接受的
#             dmin = min(abs(px[0]-p[0]) + abs(px[1]-p[1]) for p in path)
#             return dmin
            
#         except Exception:
#             return None


# ================================================================================
# 总结：create_env.py 文件结构和功能
# ================================================================================
# 
# 1. 配置类 (DecMAPFConfig):
#    - 继承自GridConfig，定义环境参数
#    - 包括智能体数量、观测半径、碰撞系统等
# 
# 2. 信息提供包装器 (ProvideGlobalObstacles):
#    - 提供全局环境状态访问接口
#    - 获取障碍物、智能体位置、目标位置等
# 
# 3. 环境创建函数 (create_env_base):
#    - 根据配置创建完整环境
#    - 应用必要的包装器链
# 
# 4. 多地图包装器 (MultiMapWrapper):
#    - 支持从MAPS_REGISTRY动态加载地图
#    - 使用正则表达式匹配地图名称
#    - **注意：这是"No map matching"错误的源头**
# 
# 5. 静态引导包装器 (ProvideStaticGuidance):
#    - 注入和管理静态路径
#    - 提供路径查询和距离计算功能
# 
# 关键问题和解决方案：
# - MultiMapWrapper要求地图必须在MAPS_REGISTRY中注册
# - 解决方案1：将地图添加到注册表
# - 解决方案2：绕过MultiMapWrapper，直接注入数据
# - 解决方案3：使用空map_name避免地图匹配
# 
# ================================================================================