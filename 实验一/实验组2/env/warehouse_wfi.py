import numpy as np
import os
from copy import deepcopy

from pogema import GridConfig
from pogema.grid import GridLifeLong
from pogema.envs import Pogema


class WarehouseWFI(Pogema):

    def __init__(self, grid_config=GridConfig(num_agents=2), custom_starts=None, custom_targets=None, map_file=None):
        # 强制要求必须提供自定义起始点和目标点
        if custom_starts is None or custom_targets is None:
            raise ValueError("必须提供自定义起始点(custom_starts)和目标点(custom_targets)")
        
        # 使用自定义配置
        grid_config, possible_locations = self.update_config_from_custom(grid_config, custom_starts, custom_targets, map_file)
        assert grid_config.num_agents <= len(possible_locations['starts']), \
            f"Not enough possible locations for agents {grid_config.num_agents} > {len(possible_locations['starts'])}"
        assert grid_config.num_agents <= len(possible_locations['targets']), \
            f"Not enough possible locations for targets {grid_config.num_agents} > {len(possible_locations['targets'])}"
        super().__init__(grid_config)

        # 注释掉随机数生成器，因为_get_new_goal函数已被注释
        # if grid_config.seed is not None:
        #     master_generator = np.random.default_rng(grid_config.seed)
        #     self.random_generators: list = [np.random.default_rng(master_generator.integers(0, 1e6)) for _ in
        #                                     range(grid_config.num_agents)]
        # else:
        #     self.random_generators: list = [np.random.default_rng() for _ in range(grid_config.num_agents)]
        self.possible_locations = possible_locations

    def _generate_starts_goals(self):
        # 直接使用 possible_locations 中的数据（不打乱）
        filled_positions = np.zeros(self.grid.obstacles.shape)

        print("Debug: Custom starts and targets in grid:")
        for agent_idx in range(self.grid_config.num_agents):
            x, y = self.possible_locations['starts'][agent_idx]
            self.grid.positions_xy[agent_idx] = (x, y)
            filled_positions[x, y] = 1
            # 直接使用提供的目标位置（不随机选择）
            self.grid.finishes_xy[agent_idx] = self.possible_locations['targets'][agent_idx]
            
            # 打印每个智能体的起始点和目标点在网格中的位置
            print(f"  Agent {agent_idx}: Start at ({x}, {y}), Target at {self.possible_locations['targets'][agent_idx]}")
            
            # 在网格中标记起始点和目标点
            if hasattr(self, 'grid') and hasattr(self.grid, 'obstacles'):
                grid_shape = self.grid.obstacles.shape
                print(f"  Grid shape: {grid_shape}")
        
        self.grid.positions = filled_positions
        self.grid._initial_xy = deepcopy(self.grid.positions_xy)

    # def _get_new_goal(self, agent_idx):
    #     rng = self.random_generators[agent_idx]
    #     new_finish = rng.choice(self.possible_locations['targets'], 1)[0]
    #     return new_finish[0], new_finish[1]
    # 
    # 注释原因：该函数暂时没有作用，智能体到达目标后不再重新分配新目标

    def _initialize_grid(self):
        self.grid: GridLifeLong = GridLifeLong(grid_config=self.grid_config)
        self._generate_starts_goals()

    def step(self, action: list):
        assert len(action) == self.grid_config.num_agents
        rewards = []

        infos = [dict() for _ in range(self.grid_config.num_agents)]

        self.move_agents(action)
        self.update_was_on_goal()

        for agent_idx in range(self.grid_config.num_agents):
            on_goal = self.grid.on_goal(agent_idx)
            if on_goal and self.grid.is_active[agent_idx]:
                rewards.append(1.0)
            else:
                rewards.append(0.0)

            # if self.grid.on_goal(agent_idx):
            #     self.grid.finishes_xy[agent_idx] = self._get_new_goal(agent_idx)
            # 
            # 注释原因：智能体到达目标后不再重新分配新目标，保持原有目标

        for agent_idx in range(self.grid_config.num_agents):
            infos[agent_idx]['is_active'] = self.grid.is_active[agent_idx]
        obs = self._obs()
        terminated = [False] * self.grid_config.num_agents
        truncated = [False] * self.grid_config.num_agents
        return obs, rewards, terminated, truncated, infos

    def update_config_from_custom(self, grid_config, custom_starts, custom_targets, map_file=None):
        """使用自定义起始点和目标点更新配置"""
        # 验证数据
        assert len(custom_starts) >= grid_config.num_agents, \
            f"起始点数量不足: {len(custom_starts)} < {grid_config.num_agents}"
        assert len(custom_targets) >= grid_config.num_agents, \
            f"目标点数量不足: {len(custom_targets)} < {grid_config.num_agents}"
        
        # 使用默认地图配置或从文件读取
        grid_config, _ = self.update_config(grid_config, map_file)
        
        # 构造自定义的 possible_locations
        possible_locations = {
            'starts': custom_starts[:grid_config.num_agents],
            'targets': custom_targets[:grid_config.num_agents]
        }
        
        # 输出自定义起始点和目标点信息
        print(f"Debug: Setting custom locations for {grid_config.num_agents} agents")
        for i in range(len(possible_locations['starts'])):
            start_pos = possible_locations['starts'][i]
            target_pos = possible_locations['targets'][i]
            print(f"  Agent {i}: Start {start_pos} -> Target {target_pos}")
        
        return grid_config, possible_locations
    
    @staticmethod
    def update_config(grid_config, map_file=None):
        """
        更新配置，支持从文件读取地图
        
        Args:
            grid_config: GridConfig 对象
            map_file: 地图文件路径，如果为 None 则使用默认地图
            
        Returns:
            GridConfig, possible_locations
        """
        obs_radius = grid_config.obs_radius
        
        # 从文件读取地图或使用默认地图
        if map_file:
            # 如果map_file是相对路径，默认从maps文件夹读取
            if not os.path.isabs(map_file):
                map_file = os.path.join('maps', map_file)
            if os.path.exists(map_file):
                print(f"从文件 {map_file} 读取地图")
                with open(map_file, 'r', encoding='utf-8') as f:
                    grid = f.read()
            else:
                print(f"地图文件 {map_file} 不存在，使用默认地图")
                # 默认地图
                grid = """
                        ..............................................
                        ..............................................
                        .......##########.##########.##########.......
                        ..............................................
                        ..............................................
                        ..............................................
                        .......##########.##########.##########.......
                        ..............................................
                        ..............................................
                        ..............................................
                        .......##########.##########.##########.......
                        ..............................................
                        ..............................................
                        ..............................................
                        .......##########.##########.##########.......
                        ..............................................
                        ..............................................
                        ..............................................
                        .......##########.##########.##########.......
                        ..............................................
                        ..............................................
                        ..............................................
                        .......##########.##########.##########.......
                        ..............................................
                        ..............................................
                        ..............................................
                        .......##########.##########.##########.......
                        ..............................................
                        ..............................................
                        ..............................................
                        .......##########.##########.##########.......
                        ..............................................
                        ..............................................
                        ..............................................
                        .......##########.##########.##########.......
                        ..............................................
                        ..............................................
                        """
        else:
            # 默认地图
            grid = """
                    ..............................................
                    ..............................................
                    .......##########.##########.##########.......
                    ..............................................
                    ..............................................
                    ..............................................
                    .......##########.##########.##########.......
                    ..............................................
                    ..............................................
                    ..............................................
                    .......##########.##########.##########.......
                    ..............................................
                    ..............................................
                    ..............................................
                    .......##########.##########.##########.......
                    ..............................................
                    ..............................................
                    ..............................................
                    .......##########.##########.##########.......
                    ..............................................
                    ..............................................
                    ..............................................
                    .......##########.##########.##########.......
                    ..............................................
                    ..............................................
                    ..............................................
                    .......##########.##########.##########.......
                    ..............................................
                    ..............................................
                    ..............................................
                    .......##########.##########.##########.......
                    ..............................................
                    ..............................................
                    ..............................................
                    .......##########.##########.##########.......
                    ..............................................
                    ..............................................
                    """
        
        # 解析地图，计算地图尺寸
        grid_lines = grid.strip().split('\n')
        grid_height = len(grid_lines)
        grid_width = len(grid_lines[0].strip()) if grid_height > 0 else 0
        
        # 生成起始点和目标点
        starts = []
        for i in range(grid_height):
            for j in [1, 2, 4, 5, grid_width-2, grid_width-3, grid_width-5, grid_width-6]:
                if i % 4 == 0:
                    continue
                if 0 <= j < grid_width:
                    starts.append((i + obs_radius, j + obs_radius))
        
        targets = []
        for i in range(1, grid_height, 2):
            for j in range(10):
                if 0 <= j + 7 < grid_width:
                    targets.append((i + obs_radius, j + 7 + obs_radius))
                if 0 <= j + 18 < grid_width:
                    targets.append((i + obs_radius, j + 18 + obs_radius))
                if 0 <= j + 29 < grid_width:
                    targets.append((i + obs_radius, j + 29 + obs_radius))
        
        possible_locations = {'starts': starts, 'targets': targets}
        raw_config = grid_config.dict()
        raw_config['map'] = grid
        return GridConfig(**raw_config), possible_locations