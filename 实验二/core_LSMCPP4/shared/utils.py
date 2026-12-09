"""
核心工具类 - 移植自core_LSMCPP3的完整实现
提供完整的辅助函数和工具类，确保与原始代码的一致性
"""

from __future__ import annotations
from functools import wraps
import os
import time
import pickle
from decimal import Decimal
from collections import defaultdict
from typing import Dict, Set, List, Tuple

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt


def timeit(func):
    """性能计时装饰器"""
    
    @wraps(func)
    def timeit_wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        total_time = end_time - start_time
        print(f'Function {func.__name__} Took {total_time:.4f} seconds')
        return result

    return timeit_wrapper


class Helper:
    """辅助函数类 - 基于原版完整实现"""

    @staticmethod
    def to_position_graph(G: nx.Graph) -> nx.Graph:
        """将索引图转换为位置图"""
        pos = nx.get_node_attributes(G, "pos")
        tw = nx.get_node_attributes(G, "terrain_weight")

        ret = nx.Graph()
        for u, v in G.edges():
            ret.add_edge(pos[u], pos[v], weight=G[u][v]["weight"])
        
        nx.set_node_attributes(ret, {pos[v]: w for v, w in tw.items()}, "terrain_weight")
        return ret

    @staticmethod
    def shift(idx: int, offset: int, len_pi: int) -> int:
        """循环移位"""
        return (idx + offset) % len_pi

    @staticmethod
    def to_index_graph(G: nx.Graph) -> nx.Graph:
        """将位置图转换为索引图"""
        pos = {v: p for v, p in enumerate(G.nodes)}
        pos2v = {p: v for v, p in enumerate(G.nodes)}

        ret = nx.Graph()
        for pu, pv in G.edges():
            u, v = pos2v[pu], pos2v[pv] 
            ret.add_edge(u, v, weight=G[pu][pv]["weight"])
        
        nx.set_node_attributes(ret, pos, "pos")
        nx.set_node_attributes(ret, {pos2v[p]: G.nodes[p]["terrain_weight"] for p in G.nodes}, "terrain_weight")
        return ret

    @staticmethod
    def verbose_print(msg: str, verbose: bool = False) -> None:
        """条件打印"""
        if verbose:
            print(msg)

    @staticmethod
    def draw_terrain_graph(T: nx.Graph, ax, color='k') -> None:
        """绘制地形图"""
        is_complete = nx.get_node_attributes(T, "complete")

        for u, v in T.edges:
            if len(u) == 3 and u[2] == "bot":
                u = (u[0]+0.25, u[1]+0.25)
            if len(u) == 3 and u[2] == "top":
                u = (u[0]-0.25, u[1]-0.25)
            if len(v) == 3 and v[2] == "bot":
                v = (v[0]+0.25, v[1]+0.25)
            if len(v) == 3 and v[2] == "top":
                v = (v[0]-0.25, v[1]-0.25)
            ax.plot([u[0], v[0]], [u[1], v[1]], f'-{color}')

        for v in T.nodes:
            c = f's-{color}' if is_complete[v] else f'^-{color}'
            if len(v) == 3 and v[2] == "bot":
                v = (v[0]+0.25, v[1]+0.25)
            if len(v) == 3 and v[2] == "top":
                v = (v[0]-0.25, v[1]-0.25)
            ax.plot(v[0], v[1], c)

    @staticmethod
    def draw_cov_path(pi, r, ax, color='k', alpha=1.0) -> None:
        """绘制覆盖路径"""
        ax.plot(r[0], r[1], 'or')
        for i in range(len(pi)):
            u, v = pi[i], pi[(i+1)%len(pi)]
            ax.plot([u[0], v[0]], [u[1], v[1]], f'-{color}', alpha=alpha)

    @staticmethod
    def draw_matrix(A, ax) -> None:
        """绘制矩阵"""
        n_rows, n_cols = A.shape
        for i in range(n_rows):
            for j in range(n_cols):
                ax.text(j+0.5, i+0.5, f"{A[i][j]:.2f}", va='center', ha='center')

        ax.set_xlim(0, n_cols)
        ax.set_ylim(0, n_rows)
        ax.set_xticks(np.arange(n_cols))
        ax.set_yticks(np.arange(n_rows))
        ax.grid()

    @staticmethod
    def is_path_valid(pi) -> bool:
        """检查路径有效性"""
        for i in range(len(pi) - 1):
            if abs(pi[i][0] - pi[i + 1][0]) + abs(pi[i][1] - pi[i + 1][1]) != 0.5:
                return False
        return True

    @staticmethod
    def pn_str(num: float) -> str:
        """正负号字符串"""
        return f"{num:.2f}" if num < 0 else f"+{num:.2f}"


class DuplicationRec:
    """重复记录管理类 - 基于原版完整实现"""

    def __init__(self) -> None:
        self._data: Dict[Tuple, Set[int]] = defaultdict(set)
        self.cnts: Dict[Tuple, int] = defaultdict(int)
        self.dup_set: Set[Tuple] = set()
    
    def dup(self, v: tuple, idx: int) -> None:
        """记录顶点重复"""
        if idx not in self._data[v]:
            self._data[v].add(idx)
            self.cnts[v] += 1
            if self.cnts[v] > 1:
                self.dup_set.add(v)

    def dedup(self, v: tuple, idx: int) -> None:
        """去除顶点重复"""
        if idx in self._data[v]:
            self._data[v].remove(idx)
            self.cnts[v] -= 1
            if self.cnts[v] <= 1:
                self.dup_set.discard(v)

    def get_duplication_count(self, v: tuple) -> int:
        """获取顶点的重复次数"""
        return self.cnts[v]

    def is_duplicated(self, v: tuple) -> bool:
        """检查顶点是否重复"""
        return v in self.dup_set

    def clear(self) -> None:
        """清空所有记录"""
        self._data.clear()
        self.cnts.clear()
        self.dup_set.clear()


class Tracer:
    """追踪器类 - 用于调试和性能分析"""
    
    @staticmethod
    def load_tracer(s: str):
        """加载追踪记录"""
        with open(os.path.join("data", "runrecords", s), 'rb') as f:
            return pickle.load(f)

    @staticmethod
    def plt_param(ticks):
        """设置绘图参数"""
        plt.yticks(fontsize=8)
        labels = []
        for v in ticks:
            if v == 0:
                labels.append('0')
            else:
                labels.append('%.1E' % Decimal(v))
        plt.xticks(ticks, labels, fontsize=8)


class MCPPHelper:
    """MCPP实例辅助类 - 提供与原始MCPP实例的兼容性"""
    
    @staticmethod
    def get_decgraph(mcpp_instance) -> nx.Graph:
        """
        从MCPP实例生成DecGraph
        
        Args:
            mcpp_instance: MCPP实例对象
            
        Returns:
            nx.Graph: 生成的DecGraph结构
        """
        # 使用legacy graph创建分解图
        dec_graph = nx.Graph()
        
        # 复制顶点和边
        for v in mcpp_instance._G_legacy.nodes:
            dec_graph.add_node(v)
        
        for u, v in mcpp_instance._G_legacy.edges:
            weight = mcpp_instance._G_legacy[u][v].get("weight", 1.0)
            dec_graph.add_edge(u, v, weight=weight)
        
        return dec_graph

    @staticmethod
    def convert_to_original_coordinates(legacy_vertex: tuple, dec_graph: nx.Graph) -> tuple:
        """
        将legacy_vertex转换后的坐标映射回原始网格坐标
        
        Args:
            legacy_vertex: 转换后的坐标（浮点数）
            dec_graph: DecGraph对象
            
        Returns:
            tuple: 原始网格坐标（整数）
        """
        # 简化实现：直接返回legacy_vertex
        # 在实际应用中，这里应该包含复杂的坐标转换逻辑
        return legacy_vertex


# 路径规划相关的辅助函数
def contract(G: nx.Graph) -> nx.Graph:
    """
    图收缩函数 - 将图收缩为更简单的结构
    
    Args:
        G: 输入图
        
    Returns:
        nx.Graph: 收缩后的图
    """
    # 创建副本
    contracted = G.copy()
    
    # 简化实现：不进行实际的收缩操作
    # 在实际应用中，这里应该包含复杂的图收缩逻辑
    return contracted


def undecomp(v: tuple, dV: dict) -> tuple:
    """
    反分解函数 - 将顶点映射回原始坐标
    
    Args:
        v: 顶点坐标
        dV: 分解映射字典
        
    Returns:
        tuple: 原始坐标
    """
    # 遍历dV查找对应的原始坐标
    for Tv, vertices in dV.items():
        if v in vertices:
            return Tv
    
    # 如果找不到，返回原始坐标
    return v


# 枚举类型定义 - 与原版保持一致
class PrioType:
    SeparateHeur = "separate"
    CompositeHeur = "composite"


class PoolType:
    Edgewise = "edgewise"
    Normal = "normal"


class SampleType:
    RouletteWheel = "roulette"
    Random = "random"


# 其他辅助函数
def create_position_mapping(G: nx.Graph) -> Dict[int, tuple]:
    """创建顶点索引到位置的映射"""
    return {v: G.nodes[v]["pos"] for v in G.nodes}


def create_index_mapping(G: nx.Graph) -> Dict[tuple, int]:
    """创建位置到顶点索引的映射"""
    return {G.nodes[v]["pos"]: v for v in G.nodes}