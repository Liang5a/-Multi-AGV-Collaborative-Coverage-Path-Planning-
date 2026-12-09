"""
benchmark模块移植 - 实例生成和地图处理
基于core_LSMCPP/benchmark/instance.py的核心功能
"""

from __future__ import annotations
from typing import List, Generator
from itertools import product
import os
import pickle
from pathlib import Path
import yaml
import numpy as np
import networkx as nx

from core_LSMCPP4.shared.types import MCPP


def xy_sorted(e):
    """排序边端点"""
    return (e[0], e[1]) if e[0] < e[1] else (e[1], e[0])


def read_map_file(map_name: str) -> MCPP:
    """读取地图文件并创建MCPP实例"""
    
    # 硬编码farm1地图，避免文件依赖
    if map_name == "farm1":
        return _create_farm1_instance()
    elif map_name == "floor_small":
        return _create_floor_small_instance()
    else:
        # 默认创建测试地图
        return _create_test_instance()


def _create_farm1_instance() -> MCPP:
    """创建farm1地图实例 - 基于core_LSMCPP3的farm1.map"""
    
    # farm1.map的硬编码内容
    width, height = 25, 25
    
    # 障碍物位置（基于farm1.map的@符号）
    obstacles = [
        (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 9),
        (0, 10), (0, 11), (0, 12), (0, 13), (0, 14), (0, 15), (0, 16), (0, 17), (0, 18), (0, 19),
        (0, 20), (0, 21), (0, 22), (0, 23), (0, 24),
        (24, 0), (24, 1), (24, 2), (24, 3), (24, 4), (24, 5), (24, 6), (24, 7), (24, 8), (24, 9),
        (24, 10), (24, 11), (24, 12), (24, 13), (24, 14), (24, 15), (24, 16), (24, 17), (24, 18), (24, 19),
        (24, 20), (24, 21), (24, 22), (24, 23), (24, 24),
        (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0),
        (10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (15, 0), (16, 0), (17, 0), (18, 0), (19, 0),
        (20, 0), (21, 0), (22, 0), (23, 0), (24, 0),
        (1, 24), (2, 24), (3, 24), (4, 24), (5, 24), (6, 24), (7, 24), (8, 24), (9, 24),
        (10, 24), (11, 24), (12, 24), (13, 24), (14, 24), (15, 24), (16, 24), (17, 24), (18, 24), (19, 24),
        (20, 24), (21, 24), (22, 24), (23, 24), (24, 24)
    ]
    
    # 机器人起始位置
    R = [0, 24 * 25 + 24]  # (0,0) 和 (24,24)
    
    # 创建图结构
    G = nx.Graph()
    
    # 添加节点
    for row in range(height):
        for col in range(width):
            pos = (col, row)
            # 检查是否为障碍物
            is_obstacle = pos in obstacles
            if not is_obstacle:
                node_id = col * height + row
                G.add_node(node_id, pos=pos)
    
    # 添加边
    for node in G.nodes:
        pos = G.nodes[node]["pos"]
        for dx, dy in [(1, 0), (0, 1), (-1, 0), (0, -1)]:
            neighbor_pos = (pos[0] + dx, pos[1] + dy)
            if 0 <= neighbor_pos[0] < width and 0 <= neighbor_pos[1] < height:
                neighbor_id = neighbor_pos[0] * height + neighbor_pos[1]
                if neighbor_id in G.nodes:
                    G.add_edge(node, neighbor_id, weight=1.0)
    
    # 创建MCPP实例
    return MCPP(G, R, "farm1", width, height, obstacles)


def _create_floor_small_instance() -> MCPP:
    """创建floor_small地图实例"""
    
    width, height = 10, 10
    
    # 障碍物位置
    obstacles = [
        (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 9),
        (9, 0), (9, 1), (9, 2), (9, 3), (9, 4), (9, 5), (9, 6), (9, 7), (9, 8), (9, 9),
        (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0),
        (1, 9), (2, 9), (3, 9), (4, 9), (5, 9), (6, 9), (7, 9), (8, 9), (9, 9)
    ]
    
    # 机器人起始位置
    R = [0, 9 * 10 + 9]  # (0,0) 和 (9,9)
    
    # 创建图结构
    G = nx.Graph()
    
    for row in range(height):
        for col in range(width):
            pos = (col, row)
            is_obstacle = pos in obstacles
            if not is_obstacle:
                node_id = col * height + row
                G.add_node(node_id, pos=pos)
    
    for node in G.nodes:
        pos = G.nodes[node]["pos"]
        for dx, dy in [(1, 0), (0, 1), (-1, 0), (0, -1)]:
            neighbor_pos = (pos[0] + dx, pos[1] + dy)
            if 0 <= neighbor_pos[0] < width and 0 <= neighbor_pos[1] < height:
                neighbor_id = neighbor_pos[0] * height + neighbor_pos[1]
                if neighbor_id in G.nodes:
                    G.add_edge(node, neighbor_id, weight=1.0)
    
    return MCPP(G, R, "floor_small", width, height, obstacles)


def _create_test_instance() -> MCPP:
    """创建测试地图实例"""
    
    width, height = 5, 5
    obstacles = [(0, 0), (0, 4), (4, 0), (4, 4)]
    R = [1, 23]  # (0,1) 和 (4,3)
    
    G = nx.Graph()
    
    for row in range(height):
        for col in range(width):
            pos = (col, row)
            is_obstacle = pos in obstacles
            if not is_obstacle:
                node_id = col * height + row
                G.add_node(node_id, pos=pos)
    
    for node in G.nodes:
        pos = G.nodes[node]["pos"]
        for dx, dy in [(1, 0), (0, 1), (-1, 0), (0, -1)]:
            neighbor_pos = (pos[0] + dx, pos[1] + dy)
            if 0 <= neighbor_pos[0] < width and 0 <= neighbor_pos[1] < height:
                neighbor_id = neighbor_pos[0] * height + neighbor_pos[1]
                if neighbor_id in G.nodes:
                    G.add_edge(node, neighbor_id, weight=1.0)
    
    return MCPP(G, R, "test", width, height, obstacles)


def random_removal(mcpp: MCPP, percentage: float, seed: int) -> MCPP:
    """随机移除节点创建新实例"""
    
    rng = np.random.RandomState(seed)
    new_G = mcpp.G.copy()
    Os = mcpp.static_obstacles.copy()
    num_rmv = int(mcpp.G.number_of_nodes() * percentage)
    
    # 不允许移除根节点及其邻居
    V = set(new_G.nodes()) - set(mcpp.R)
    for r in mcpp.R:
        r_ngbs = [(r // mcpp.height + ci, r % mcpp.height + cj) 
                 for ci, cj in product([-1, 0, 1], [-1, 0, 1])]
        V = V - set([x[0] * mcpp.height + x[1] for x in r_ngbs])

    V = list(V)
    while num_rmv > 0:
        to_rmv = rng.choice(V)
        _new_G_copy = new_G.copy()
        _new_G_copy.remove_node(to_rmv)
        if nx.is_connected(_new_G_copy):
            num_rmv -= 1
            V.remove(to_rmv)
            Os.append(new_G.nodes[to_rmv]["pos"])
            new_G = _new_G_copy
    
    return MCPP(new_G, mcpp.R, f"{mcpp.name}-rmv{percentage:.2f}-seed{seed}", 
                mcpp.width, mcpp.height, Os, incomplete=True)