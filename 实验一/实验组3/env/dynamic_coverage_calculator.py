"""
dynamic_coverage_calculator.py - 动态环境覆盖率计算模块

适配 pogema 动态环境的覆盖率计算
"""

from typing import Dict, List, Set, Tuple
import numpy as np
import os
from pathlib import Path


class DynamicCoverageCalculator:
    """动态环境覆盖率计算器"""
    
    def __init__(self, env, map_name: str = None, coarse_traversable: Set[Tuple[int, int]] = None):
        """
        初始化覆盖率计算器
        
        Args:
            env: pogema 环境实例
        """
        self.env = env
        self.visited_cells = set()  # 记录所有访问过的单元格
        self.agent_paths = {}  # 记录每个智能体的路径
        self.total_steps = 0

        # 用于 makespan 统计
        self.current_step = 0
        self.agent_finish_times = {}  # agent_id -> step when first reached target
        # 时间换算因子（每步对应的真实时间单位，默认 1.0）
        try:
            self.time_per_step = float(getattr(env, 'time_per_step', 1.0))
        except Exception:
            self.time_per_step = 1.0
        
        # 保存 map_name（可选）以便尝试读取转换后的 yaml 中声明的原始尺寸
        self.map_name = map_name
        # 调试开关：可通过环境变量 COVERAGE_DEBUG=1/true/yes 打开
        self.debug = str(os.getenv('COVERAGE_DEBUG', '0')).lower() in ('1', 'true', 'yes')
        # 获取地图信息
        self.obstacles = self._get_obstacles()
        # 如果调用方提供了 coarse_traversable（来自静态规划器），优先使用它以保证两端覆盖率定义一致
        if coarse_traversable is not None:
            try:
                self.traversable_cells = set(coarse_traversable)
            except Exception:
                self.traversable_cells = set()
        else:
            self.traversable_cells = self._get_traversable_cells()
        
    def _get_obstacles(self) -> Set[Tuple[int, int]]:
        """获取障碍物位置"""
        try:
            obstacles_map = self.env.get_global_obstacles()
            obstacles = set()
            for i, row in enumerate(obstacles_map):
                for j, cell in enumerate(row):
                    if cell == 1:  # 障碍物
                        obstacles.add((i, j))
            return obstacles
        except Exception as e:
            print(f"获取障碍物失败: {e}")
            return set()
    
    def _get_traversable_cells(self) -> Set[Tuple[int, int]]:
        """获取所有可通行单元格"""
        try:
            obstacles_map = self.env.get_global_obstacles()
            # debug: 打印 obstacles_map 的结构信息，帮助排查维度/嵌套异常
            if hasattr(self, 'debug') and self.debug:
                try:
                    print(f"DEBUG obstacles_map type={type(obstacles_map)}, len={len(obstacles_map)}")
                    if len(obstacles_map) > 0:
                        try:
                            print(f"DEBUG first_row_len={len(obstacles_map[0])}, sample0={obstacles_map[0][:10]}")
                        except Exception:
                            print(f"DEBUG first element sample: {repr(obstacles_map[0])}")
                except Exception:
                    pass

            height = len(obstacles_map)
            width = len(obstacles_map[0]) if height > 0 else 0

            # 尝试读取转换后的 yaml（如果提供 map_name），用于推断原始声明的宽高
            declared_h = None
            declared_w = None
            if self.map_name:
                try:
                    yaml_path = Path(__file__).parent / f"{self.map_name}_converted.yaml"
                    if yaml_path.exists():
                        with open(yaml_path, 'r', encoding='utf-8') as f:
                            # YAML 的 map 内容写为多行字符串，第一行是: map_name: |-
                            # 后续行是两个空格缩进的地图行
                            lines = [ln.rstrip('\n') for ln in f.readlines()]
                        # 找到以 map_name: |- 行
                        content_lines = []
                        started = False
                        for ln in lines:
                            if started:
                                # 去掉可能的前置空格
                                content_lines.append(ln.lstrip())
                            elif ln.strip().endswith(': |-'):
                                started = True
                        if content_lines:
                            declared_h = len(content_lines)
                            declared_w = len(content_lines[0]) if content_lines[0] else 0
                except Exception:
                    pass

            # 如果找到了声明尺寸并且与实际尺寸成整数倍关系，则使用块聚合到粗网格
            row_factor = 1
            col_factor = 1
            if declared_h and declared_w and declared_h > 0 and declared_w > 0:
                if height % declared_h == 0:
                    row_factor = height // declared_h
                if width % declared_w == 0:
                    col_factor = width // declared_w

            traversable = set()
            # 聚合小格为大块（block）并将其映射到粗网格坐标 (i//row_factor, j//col_factor)
            for i in range(height):
                for j in range(width):
                    if obstacles_map[i][j] == 0:  # 可通行
                        coarse = (i // row_factor, j // col_factor) if (row_factor > 1 or col_factor > 1) else (i, j)
                        traversable.add(coarse)
            if self.debug:
                try:
                    print(f"DEBUG traversable coarse size={len(traversable)}, row_factor={row_factor}, col_factor={col_factor}, declared_h={declared_h}, declared_w={declared_w}")
                except Exception:
                    pass

            return traversable
        except Exception as e:
            print(f"获取可通行区域失败: {e}")
            return set()
    
    def update(self, obs=None, infos=None):
        """
        更新覆盖率统计（每步调用）
        
        Args:
            obs: 观察值（可选）
            infos: 信息字典（可选）
        """
        try:
            # 增加步计数（当前步骤索引从1开始）
            self.current_step += 1

            # 获取当前所有智能体位置
            agents_xy = self.env.get_global_agents_xy()
            # 获取当前所有智能体的目标（如果可用）
            try:
                targets_xy = self.env.get_global_targets_xy()
            except Exception:
                targets_xy = None

            for agent_id, pos in enumerate(agents_xy):
                # 记录访问的单元格
                # 不同环境/接口可能使用 (x,y) 或 (row,col) 顺序，
                # 先尝试直接使用整数化的 (int, int)，若无法匹配 traversable 集合则尝试交换分量。
                try:
                    raw = tuple(pos)
                except Exception:
                    # 非可迭代或异常格式，跳过该智能体
                    continue

                # 转为整数坐标以便与 traversable_cells 比较
                try:
                    cand1 = (int(raw[0]), int(raw[1]))
                except Exception:
                    # 不能转为整型，尝试四舍五入再转
                    try:
                        cand1 = (int(round(float(raw[0]))), int(round(float(raw[1]))))
                    except Exception:
                        # 退回为原始 tuple
                        cand1 = raw

                # 优先使用与 traversable_cells 匹配的坐标顺序
                if cand1 in self.traversable_cells:
                    cell = cand1
                    used_swap = False
                else:
                    # 尝试交换分量
                    try:
                        cand2 = (int(raw[1]), int(raw[0]))
                    except Exception:
                        cand2 = None

                    if cand2 is not None and cand2 in self.traversable_cells:
                        cell = cand2
                        used_swap = True
                    else:
                        # 如果都不匹配，仍记录整数化的 cand1（以免丢失轨迹信息）
                        cell = cand1
                        used_swap = False

                # 调试输出：打印前 10 步若干 agent 的坐标映射信息
                if self.debug and (self.total_steps < 10):
                    print(f"DEBUG coverage update step {self.total_steps}: agent {agent_id} raw={raw} -> used={cell} swapped={used_swap}")

                self.visited_cells.add(cell)

                # 记录智能体路径
                if agent_id not in self.agent_paths:
                    self.agent_paths[agent_id] = []
                self.agent_paths[agent_id].append(cell)

                # 记录首次到达目标的时间（如果目标可用并且尚未记录）
                try:
                    if targets_xy is not None and agent_id < len(targets_xy):
                        target = tuple(targets_xy[agent_id])
                        if cell == target and agent_id not in self.agent_finish_times:
                            # 记录为当前步骤索引
                            self.agent_finish_times[agent_id] = self.current_step
                except Exception:
                    # 不要因为无法访问目标信息就中断更新
                    pass

            self.total_steps += 1
            
        except Exception as e:
            print(f"更新覆盖率统计失败: {e}")
    
    def calculate_coverage(self) -> Tuple[float, Dict]:
        """
        计算当前覆盖率
        
        Returns:
            (覆盖率, 详细统计信息)
        """
        total_cells = len(self.traversable_cells)
        covered_cells = len(self.visited_cells)
        coverage_rate = covered_cells / total_cells if total_cells > 0 else 0.0
        
        uncovered_cells = self.traversable_cells - self.visited_cells
        
        return coverage_rate, {
            'total_cells': total_cells,
            'covered_cells': covered_cells,
            'uncovered_cells': len(uncovered_cells),
            'uncovered_areas': list(uncovered_cells),
            'coverage_rate': coverage_rate,
            'total_steps': self.total_steps
        }
    
    def get_coverage_statistics(self) -> Dict:
        """获取详细的覆盖率统计信息"""
        coverage_rate, details = self.calculate_coverage()
        # 计算 makespan（以步为单位）——如果所有智能体都有完工时间，则为最大完工步；否则使用 total_steps 作为近似
        makespan_steps = max(self.agent_finish_times.values()) if self.agent_finish_times else self.total_steps
        makespan_time = makespan_steps * self.time_per_step

        return {
            'coverage_rate': coverage_rate,
            'coverage_percentage': f"{coverage_rate * 100:.2f}%",
            'total_traversable_cells': details['total_cells'],
            'covered_cells': details['covered_cells'],
            'uncovered_cells': details['uncovered_cells'],
            'total_steps': self.total_steps,
            'coverage_efficiency': coverage_rate / self.total_steps if self.total_steps > 0 else 0.0,
            'agent_paths_length': {agent_id: len(path) for agent_id, path in self.agent_paths.items()},
            # makespan 相关
            'agent_finish_steps': dict(self.agent_finish_times),
            'makespan_steps': makespan_steps,
            'makespan_time': makespan_time,
            'time_per_step': self.time_per_step,
        }
    
    def reset(self):
        """重置覆盖率统计"""
        self.visited_cells.clear()
        self.agent_paths.clear()
        self.total_steps = 0
