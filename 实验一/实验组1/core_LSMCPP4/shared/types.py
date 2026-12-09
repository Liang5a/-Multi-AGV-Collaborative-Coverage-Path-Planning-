"""
核心类型定义 - 消除循环导入的关键
将MCPP和Solution类移到这里，作为共享基础类型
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
from matplotlib.colors import rgb2hex


class MCPP:
    """多覆盖路径规划问题实例"""
    
    def __init__(self, G:nx.Graph, R:list, name:str, width:int, height:int, Os:list, incomplete:bool=False, weighted=False) -> None:
        self.G, self.R, self.name, self.width, self.height, self.incomplete, self.weighted = G, R, name, width, height, incomplete, weighted
        self.k = len(R)
        self.n, self.m = G.number_of_nodes(), G.number_of_edges()
        self.I, self.V, self.E = list(range(self.k)), list(self.G.nodes), list(range(self.m))
        self.static_obstacles = Os
        
        # 创建legacy graph用于兼容性
        self._G_legacy = nx.Graph()
        for v in self.G.nodes:
            pos = self.G.nodes[v]["pos"]
            legacy_pos = ((pos[0] - 0.5) / 2, (pos[1] - 0.5) / 2)
            self._G_legacy.add_node(legacy_pos, terrain_weight=0)
        for u, v in self.G.edges:
            u_pos = self.G.nodes[u]["pos"]
            v_pos = self.G.nodes[v]["pos"]
            u_legacy = ((u_pos[0] - 0.5) / 2, (u_pos[1] - 0.5) / 2)
            v_legacy = ((v_pos[0] - 0.5) / 2, (v_pos[1] - 0.5) / 2)
            self._G_legacy.add_edge(u_legacy, v_legacy, weight=self.G[u][v]["weight"])
    
    def legacy_vertex(self, v) -> tuple:
        """获取顶点在legacy图中的位置"""
        pos = self.G.nodes[v]["pos"]
        return ((pos[0] - 0.5) / 2, (pos[1] - 0.5) / 2)
    
    def __str__(self) -> str:
        return f"MCPP Instance ({self.n=}, {self.m=}, {self.k=})"


class Solution:
    """路径规划解决方案"""

    def __init__(self, Pi:list, costs:np.ndarray) -> None:
        self.Pi = Pi
        self.costs = costs

    def copy(self) -> Solution:
        return Solution(self.Pi.copy(), self.costs.copy())
    
    def save(self, filepath:str):
        with open(filepath, 'wb') as f:
            pickle.dump(self, f, pickle.HIGHEST_PROTOCOL)

    def __lt__(self, other: Solution) -> bool:
        return self.tau < other.tau

    def __gt__(self, other: Solution) -> bool:
        return self.tau > other.tau

    def __eq__(self, other: Solution) -> bool:
        return self.tau == other.tau

    @property
    def tau(self) -> float:
        return self.costs.max()

    @property
    def avg_cost(self) -> float:
        return self.costs.mean()

    @property
    def sum_costs(self) -> float:
        return self.costs.sum()

    @property
    def cost_str(self) -> str:
        return f"costs={[round(self.costs[i], 2) for i in range(len(self.costs))]}"

    @staticmethod
    def load(filepath: str) -> Solution:
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    
    @staticmethod
    def path_cost(D:nx.Graph, pi:list) -> float:
        """计算路径成本"""
        if len(pi) <= 1:
            return 0
        return sum([D[pi[i]][pi[i+1]]["weight"] for i in range(len(pi)-1)])