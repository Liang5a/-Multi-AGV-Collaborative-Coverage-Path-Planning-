"""
dynamic_obstacle_injector.py

动态障碍物注入器 - 在仿真过程中动态添加新障碍物

支持三种模式：
1. 随机模式：在可通行区域随机生成障碍物
2. 路径阻断模式：专门在静态路径上生成障碍物以测试重规划
3. 预定义模式：按照预定义的时间和位置注入障碍物

使用示例：
    injector = DynamicObstacleInjector(env, mode='random', frequency=10, count=2)
    
    # 在仿真循环中
    if step_count % injector.frequency == 0:
        new_obstacles = injector.inject_obstacles(step_count, static_paths)
        if new_obstacles:
            print(f"注入了 {len(new_obstacles)} 个新障碍物")
"""

import numpy as np
from typing import List, Tuple, Set, Dict, Any, Optional


class DynamicObstacleInjector:
    """动态障碍物注入器"""
    
    def __init__(
        self,
        env,
        mode: str = 'random',
        frequency: int = 10,
        count: int = 1,
        max_obstacles: int = 20,
        seed: Optional[int] = None,
        predefined_schedule: Optional[List[Dict]] = None
    ):
        """
        初始化动态障碍物注入器
        
        Args:
            env: 环境对象（需要支持 get_global_obstacles()）
            mode: 注入模式 ('random', 'block_path', 'predefined')
            frequency: 注入频率（每N步注入一次）
            count: 每次注入的障碍物数量
            max_obstacles: 最大障碍物总数（防止过度注入）
            seed: 随机种子
            predefined_schedule: 预定义的障碍物注入计划
                格式: [{'step': 10, 'positions': [(x1,y1), (x2,y2)]}, ...]
        """
        self.env = env
        self.mode = mode
        self.frequency = frequency
        self.count = count
        self.max_obstacles = max_obstacles
        self.rng = np.random.default_rng(seed)
        self.predefined_schedule = predefined_schedule or []
        
        # 记录已注入的障碍物
        self.injected_obstacles: Set[Tuple[int, int]] = set()
        self.injection_history: List[Dict] = []
        
        # 缓存环境信息
        self._map_shape = None
        self._free_cells = None
        self._update_map_info()
    
    def _update_map_info(self):
        """更新地图信息缓存"""
        try:
            obstacles_map = self.env.get_global_obstacles()
            self._map_shape = (len(obstacles_map), len(obstacles_map[0]) if obstacles_map else 0)
            
            # 获取所有可通行单元格
            self._free_cells = []
            for i in range(self._map_shape[0]):
                for j in range(self._map_shape[1]):
                    if obstacles_map[i][j] == 0:
                        self._free_cells.append((i, j))

            # 移除已注入的位置，保证缓存一致
            try:
                self._free_cells = [c for c in self._free_cells if c not in self.injected_obstacles]
            except Exception:
                pass
        except Exception as e:
            print(f"警告: 无法更新地图信息: {e}")
            self._map_shape = (0, 0)
            self._free_cells = []
    
    def inject_obstacles(
        self,
        current_step: int,
        static_paths: Optional[Any] = None
    ) -> List[Tuple[int, int]]:
        """
        根据当前步数和模式注入障碍物
        
        Args:
            current_step: 当前仿真步数
            static_paths: 静态路径（用于 block_path 模式）
        
        Returns:
            新注入的障碍物位置列表
        """
        # 检查是否达到最大障碍物数量
        if len(self.injected_obstacles) >= self.max_obstacles:
            return []
        
        new_obstacles = []
        
        if self.mode == 'predefined':
            new_obstacles = self._inject_predefined(current_step)
        elif self.mode == 'random':
            new_obstacles = self._inject_random()
        elif self.mode == 'block_path':
            new_obstacles = self._inject_block_path(static_paths)
        else:
            print(f"警告: 未知的注入模式 '{self.mode}'")
        
        # 应用障碍物到环境
        if new_obstacles:
            self._apply_obstacles(new_obstacles, current_step)
        
        return new_obstacles
    
    def _inject_predefined(self, current_step: int) -> List[Tuple[int, int]]:
        """预定义模式：按照预定义计划注入"""
        new_obstacles = []
        for schedule in self.predefined_schedule:
            if schedule.get('step') == current_step:
                positions = schedule.get('positions', [])
                for pos in positions:
                    if self._is_valid_position(pos):
                        new_obstacles.append(tuple(pos))
        return new_obstacles
    
    def _inject_random(self) -> List[Tuple[int, int]]:
        """随机模式：在可通行区域随机选择位置"""
        if not self._free_cells:
            return []
        
        # 过滤掉已经是障碍物的位置
        available_cells = [c for c in self._free_cells if c not in self.injected_obstacles]
        if not available_cells:
            return []
        
        # 随机选择位置
        n = min(self.count, len(available_cells))
        indices = self.rng.choice(len(available_cells), size=n, replace=False)
        return [available_cells[i] for i in indices]
    
    def _inject_block_path(self, static_paths: Optional[Any]) -> List[Tuple[int, int]]:
        """路径阻断模式：在静态路径上选择位置"""
        if static_paths is None:
            print("警告: block_path 模式需要提供 static_paths")
            return self._inject_random()
        
        # 收集所有静态路径上的单元格
        path_cells = set()
        try:
            if isinstance(static_paths, dict):
                for path in static_paths.values():
                    for cell in path:
                        # 确保坐标是整数
                        i, j = int(round(cell[0])), int(round(cell[1]))
                        if self._is_valid_position((i, j)):
                            path_cells.add((i, j))
            else:
                for path in static_paths:
                    for cell in path:
                        # 确保坐标是整数
                        i, j = int(round(cell[0])), int(round(cell[1]))
                        if self._is_valid_position((i, j)):
                            path_cells.add((i, j))
        except Exception as e:
            print(f"警告: 解析静态路径失败: {e}")
            return []
        
        # 过滤掉已注入的位置
        available_cells = list(path_cells - self.injected_obstacles)
        if not available_cells:
            return []
        
        # 随机选择路径上的位置
        n = min(self.count, len(available_cells))
        indices = self.rng.choice(len(available_cells), size=n, replace=False)
        return [available_cells[i] for i in indices]
    
    def _is_valid_position(self, pos: Tuple[int, int]) -> bool:
        """检查位置是否有效"""
        if not self._map_shape:
            return False
        i, j = pos
        return 0 <= i < self._map_shape[0] and 0 <= j < self._map_shape[1]
    
    def _apply_obstacles(self, obstacles: List[Tuple[int, int]], step: int):
        """将障碍物应用到环境中"""
        applied_obstacles = []
        try:
            # 获取当前障碍物地图
            obstacles_map = self.env.get_global_obstacles()
            
            # 更新障碍物
            for i, j in obstacles:
                # 确保坐标是整数且在有效范围内
                i, j = int(i), int(j)
                if 0 <= i < len(obstacles_map) and 0 <= j < len(obstacles_map[0]):
                    obstacles_map[i][j] = 1
                    self.injected_obstacles.add((i, j))
                    applied_obstacles.append((i, j))
            
            # 尝试更新环境的障碍物地图
            write_ok = False
            try:
                if hasattr(self.env, 'grid') and hasattr(self.env.grid, 'obstacles'):
                    self.env.grid.obstacles = np.array(obstacles_map)
                    write_ok = True
            except Exception:
                write_ok = False
            if not write_ok:
                try:
                    if hasattr(self.env, 'unwrapped'):
                        if hasattr(self.env.unwrapped, 'grid') and hasattr(self.env.unwrapped.grid, 'obstacles'):
                            self.env.unwrapped.grid.obstacles = np.array(obstacles_map)
                            write_ok = True
                except Exception:
                    write_ok = False

            # 验证写回是否生效（尝试读取 env.get_global_obstacles 并检查应用位置）
            try:
                post_map = self.env.get_global_obstacles()
                for (ii, jj) in applied_obstacles:
                    try:
                        val = post_map[ii][jj]
                        if int(val) != 1:
                            print(f"警告: 注入后 env.get_global_obstacles 在位置 {(ii,jj)} 的值为 {val}，期望为1")
                    except Exception:
                        print(f"警告: 无法验证注入位置 {(ii,jj)} 是否写回到 env")
            except Exception:
                print("警告: 无法读取 env.get_global_obstacles() 以验证写回")

            # 更新注入器内部的地图缓存，移除已注入的位置
            try:
                self._update_map_info()
            except Exception:
                pass
            
            # 记录注入历史（只记录成功应用的障碍物）
            if applied_obstacles:
                self.injection_history.append({
                    'step': step,
                    'obstacles': applied_obstacles,
                    'mode': self.mode
                })
            
        except Exception as e:
            print(f"警告: 应用障碍物失败: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取注入统计信息"""
        return {
            'total_injected': len(self.injected_obstacles),
            'injection_attempts': len(self.injection_history),
            'successful_injections': sum(len(h.get('obstacles', [])) for h in self.injection_history),
            'mode': self.mode,
            'frequency': self.frequency,
            'history': self.injection_history
        }
    
    def reset(self):
        """重置注入器状态"""
        self.injected_obstacles.clear()
        self.injection_history.clear()
        self._update_map_info()


def create_predefined_schedule(
    steps: List[int],
    positions_per_step: List[List[Tuple[int, int]]]
) -> List[Dict]:
    """
    创建预定义的障碍物注入计划
    
    Args:
        steps: 注入步数列表
        positions_per_step: 每步对应的障碍物位置列表
    
    Returns:
        预定义计划列表
    """
    if len(steps) != len(positions_per_step):
        raise ValueError("steps 和 positions_per_step 长度必须相同")
    
    return [
        {'step': step, 'positions': positions}
        for step, positions in zip(steps, positions_per_step)
    ]
