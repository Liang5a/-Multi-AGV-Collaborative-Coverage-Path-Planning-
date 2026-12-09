from typing import Optional, Literal
from pydantic import BaseModel
from pydantic import Extra
import gymnasium
import sys
import os

# 直接导入编译好的模块，避免 cppimport 的编码问题
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcts_cpp.config import Config
from mcts_cpp.environment import Environment
from mcts_cpp.mcts import Decentralized_MCTS

from env.create_env import DecMAPFConfig


class AlgoBase(BaseModel):
    name: str = None
    num_process: int = 3
    device: str = 'cuda'
    parallel_backend: Literal[
        'multiprocessing', 'dask', 'sequential', 'balanced_multiprocessing', 'balanced_dask'] = 'balanced_multiprocessing'
    seed: Optional[int] = 0
    preprocessing: Optional[str] = None


class ProvideMapWrapper(gymnasium.Wrapper):
    def reset(self, **kwargs):
        observations, infos = self.env.reset(seed=self.env.grid_config.seed)
        global_obstacles = self.get_global_obstacles()
        global_agents_xy = self.get_global_agents_xy()
        global_targets_xy = self.get_global_targets_xy()
        global_lifelong_targets_xy = self.get_lifelong_global_targets_xy()
        for idx, obs in enumerate(observations):
            obs['global_obstacles'] = global_obstacles
            obs['global_agent_xy'] = global_agents_xy[idx]
            obs['global_target_xy'] = global_targets_xy[idx]
            obs['global_lifelong_targets_xy'] = global_lifelong_targets_xy[idx]
        return observations, infos


def mcts_preprocessor(env):
    env = ProvideMapWrapper(env)
    return env


class MCTSConfig(AlgoBase, extra=Extra.forbid):
    name: Literal['MCTS'] = 'MCTS'
    num_process: int = 1
    gamma: float = 0.96
    num_expansions: int = 250
    steps_limit: int = 128
    use_move_limits: bool = True
    agents_as_obstacles: bool = False
    render: bool = False
    reward_type: Literal['cost2go'] = 'cost2go'
    obs_radius: int = 5
    random_action_chance: float = 0.6
    ppo_only: bool = False
    use_nn_module: bool = True
    agents_to_plan: int = 3
    path_to_weights: str = './cost-tracer.onnx'
    num_threads: int = 8
    progressed_reward: float = 0.1
    collision_system: Literal['soft'] = 'soft'
    pb_c_init: float = 4.44


class MCTSInference:
    def __init__(self, cfg: MCTSConfig):
        self.cfg = cfg
        self.mcts = Decentralized_MCTS()
        cppconfig = Config()
        cppconfig.gamma = cfg.gamma
        cppconfig.num_expansions = cfg.num_expansions
        cppconfig.steps_limit = cfg.steps_limit
        cppconfig.use_move_limits = cfg.use_move_limits
        cppconfig.agents_as_obstacles = cfg.agents_as_obstacles
        cppconfig.render = cfg.render
        cppconfig.obs_radius = cfg.obs_radius
        cppconfig.random_action_chance = cfg.random_action_chance
        cppconfig.ppo_only = cfg.ppo_only
        cppconfig.use_nn_module = cfg.use_nn_module
        cppconfig.agents_to_plan = cfg.agents_to_plan
        cppconfig.path_to_weights = cfg.path_to_weights
        cppconfig.num_threads = cfg.num_threads
        cppconfig.progressed_reward = cfg.progressed_reward
        cppconfig.pb_c_init = cfg.pb_c_init

        self.cppconfig = cppconfig

    def act(self, observations):
        if not observations:
            raise ValueError("Observations is empty")
        
        if 'global_obstacles' not in observations[0]:
            raise ValueError("Observations doesn't contain global_obstacles")
        
        if 'global_obstacles' in observations[0]:
            print("[MCTSInference.act] Detected global_obstacles in observations")
            gc = DecMAPFConfig(on_target='restart')
            cpp_env = Environment(self.cfg.obs_radius, self.cfg.collision_system, gc.on_target,
                                  self.cfg.progressed_reward)
            print(f"[MCTSInference.act] Creating grid with H={len(observations[0]['global_obstacles'])}, W={len(observations[0]['global_obstacles'][0])}")
            grid_height = len(observations[0]['global_obstacles'])
            grid_width = len(observations[0]['global_obstacles'][0])
            cpp_env.create_grid(grid_height, grid_width)
            print("[MCTSInference.act] Grid created")
            for i in range(len(observations[0]['global_obstacles'])):
                for j in range(len(observations[0]['global_obstacles'][0])):
                    if observations[0]['global_obstacles'][i][j]:
                        cpp_env.add_obstacle(i, j)
            print("[MCTSInference.act] Obstacles added")
            cpp_env.precompute_cost2go()
            print("[MCTSInference.act] precompute_cost2go done")
            
            for agent_idx in range(len(observations)):
                obs = observations[agent_idx]
                
                # 确保智能体位置和目标在网格范围内
                agent_pos = tuple(obs['global_agent_xy'])
                target_pos = tuple(obs['global_target_xy'])
                
                #边界检查 
                if agent_pos[0] < 0 or agent_pos[0] >= grid_height or agent_pos[1] < 0 or agent_pos[1] >= grid_width:
                    print(f"[MCTSInference.act] WARNING: Agent {agent_idx} position {agent_pos} out of bounds, adjusting")
                    agent_pos = (max(0, min(grid_height-1, agent_pos[0])), max(0, min(grid_width-1, agent_pos[1])))
                
                if target_pos[0] < 0 or target_pos[0] >= grid_height or target_pos[1] < 0 or target_pos[1] >= grid_width:
                    print(f"[MCTSInference.act] WARNING: Agent {agent_idx} target {target_pos} out of bounds, adjusting")
                    target_pos = (max(0, min(grid_height-1, target_pos[0])), max(0, min(grid_width-1, target_pos[1])))
                
                # 简化目标处理，只使用当前目标
                targets = [target_pos]
                print(f"[MCTSInference.act] Adding agent {agent_idx} at {agent_pos} with single target {target_pos}")
                
                # 添加额外的验证以避免崩溃
                # 验证位置和目标是否在障碍物上
                if observations[0]['global_obstacles'][agent_pos[0]][agent_pos[1]]:
                    print(f"WARNING: Agent position {agent_pos} is on an obstacle")
                    # 尝试找到一个附近的有效位置
                    found_valid_pos = False
                    for dx in range(-1, 2):
                        for dy in range(-1, 2):
                            new_x, new_y = agent_pos[0] + dx, agent_pos[1] + dy
                            if 0 <= new_x < grid_height and 0 <= new_y < grid_width:
                                if not observations[0]['global_obstacles'][new_x][new_y]:
                                    agent_pos = (new_x, new_y)
                                    print(f"Adjusted agent position to {agent_pos}")
                                    found_valid_pos = True
                                    break
                        if found_valid_pos:
                            break
                
                if observations[0]['global_obstacles'][target_pos[0]][target_pos[1]]:
                    print(f"WARNING: Target position {target_pos} is on an obstacle")
                    # 尝试找到一个附近的有效目标位置
                    found_valid_target = False
                    for dx in range(-1, 2):
                        for dy in range(-1, 2):
                            new_x, new_y = target_pos[0] + dx, target_pos[1] + dy
                            if 0 <= new_x < grid_height and 0 <= new_y < grid_width:
                                if not observations[0]['global_obstacles'][new_x][new_y]:
                                    target_pos = (new_x, new_y)
                                    print(f"Adjusted target position to {target_pos}")
                                    targets = [target_pos]
                                    found_valid_target = True
                                    break
                        if found_valid_target:
                            break
                
                cpp_env.add_agent(agent_pos, targets)
            
            print("[MCTSInference.act] Agents added")
            self.mcts.set_config(self.cppconfig)
            print("[MCTSInference.act] MCTS config set")
            cpp_env.set_seed(1)
            print("[MCTSInference.act] cpp_env seed set")
            self.mcts.set_env(cpp_env, 5)
            print("[MCTSInference.act] MCTS environment set")
        print("[MCTSInference.act] Calling self.mcts.act() ...")
        try:
            print("[MCTSInference.act] About to call mcts.act()")
            action = self.mcts.act()
            print(f"[MCTSInference.act] Successfully received action: {action}")
        except Exception as e:
            print(f"[MCTSInference.act] Error during mcts.act(): {e}")
            raise
        return action