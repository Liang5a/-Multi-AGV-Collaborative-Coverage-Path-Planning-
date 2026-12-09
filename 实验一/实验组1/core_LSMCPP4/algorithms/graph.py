"""
分解图实现 - 基于core_LSMCPP3的完整DecGraph功能移植
包含完整的分解图数据结构和方法
"""

from __future__ import annotations
from typing import List, Tuple, Dict, Set, Optional, Any, Union
import itertools
import networkx as nx
import numpy as np

from .stc_planner import ExtSTCPlanner as STCPlanner


def get_subnode_coords(node: Tuple[float, float], direction: str) -> Tuple[float, float]:
    """获取子节点坐标
    
    Args:
        node: 父节点坐标 (x, y)
        direction: 方向 ('SE', 'NE', 'SW', 'NW')
        
    Returns:
        子节点坐标 (x, y)
    """
    if direction == 'SE':
        return (node[0]+0.25, node[1]-0.25)
    elif direction == 'NE':
        return (node[0]+0.25, node[1]+0.25)
    elif direction == 'SW':
        return (node[0]-0.25, node[1]-0.25)
    elif direction == 'NW':
        return (node[0]-0.25, node[1]+0.25)
    else:
        raise ValueError(f"未知方向: {direction}")


def get_all_possible_ngb(Tv: Tuple[int, int]) -> List[Tuple[Union[int, str], ...]]:
    """获取所有可能的邻居
    
    Args:
        Tv: 目标顶点坐标 (x, y)
        
    Returns:
        所有可能的邻居坐标列表
    """
    ret: List[Tuple[Union[int, str], ...]] = []
    for cx, cy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
        base = (Tv[0] + cx, Tv[1] + cy)
        ret.append(base)
        for suffix in ["top", "bot"]:
            ret.append(base + (suffix, ))
    return ret


def decomp(Tv: Tuple[int, int]) -> List[Tuple[float, float]]:
    """分解顶点
    
    Args:
        Tv: 目标顶点坐标 (x, y)
        
    Returns:
        分解后的子顶点坐标列表
    """
    return [get_subnode_coords(Tv, d) for d in ["SE", "NE", "NW", "SW"]]


def undecomp(Dv: Tuple[float, float]) -> Tuple[int, int]:
    """还原顶点
    
    Args:
        Dv: 分解后的子顶点坐标 (x, y)
        
    Returns:
        还原后的父顶点坐标 (x, y)
    """
    return (round(Dv[0]), round(Dv[1]))


def contract_single(dv: tuple, T_v: tuple, tw_Tv: float) -> dict:
    """单顶点收缩"""
    ret = {}
    if (not dv[0] and not dv[1] and not dv[2] and not dv[3]):
        return ret
    elif (dv[0] and not dv[1] and dv[2] and not dv[3]):
        ret[T_v + ("bot",)] = {
            "complete": False,
            "dV": [dv[0], None, dv[2], None]
        }
    elif (not dv[0] and dv[1] and not dv[2] and dv[3]):
        ret[T_v + ("top",)] = {
            "complete": False,
            "dV": [None, dv[1], None, dv[3]]
        }
    elif (dv[0] and dv[1] and dv[2] and dv[3]):
        ret[T_v] = {
            "complete": True,
            "dV": [dv[0], dv[1], dv[2], dv[3]]
        }
    elif (dv[0] and dv[1] and not dv[2] and not dv[3]):
        ret[T_v] = {
            "complete": False,
            "dV": [dv[0], dv[1], None, None]
        }
    elif (not dv[0] and not dv[1] and dv[2] and dv[3]):
        ret[T_v] = {
            "complete": False,
            "dV": [None, None, dv[2], dv[3]]
        }
    elif (dv[0] and not dv[1] and not dv[2] and dv[3]):
        ret[T_v] = {
            "complete": False,
            "dV": [dv[0], None, None, dv[3]]
        }
    elif (not dv[0] and dv[1] and dv[2] and not dv[3]):
        ret[T_v] = {
            "complete": False,
            "dV": [None, dv[1], dv[2], None]
        }
    return ret


def terrain_edge_weight(u, v, D: nx.Graph, dV) -> float:
    """计算地形边权重"""
    if u[0] == v[0] and u[1] < v[1]:
        u1, u2 = get_subnode_coords(u, 'NW'), get_subnode_coords(u, 'NE')
        v1, v2 = get_subnode_coords(v, 'SW'), get_subnode_coords(v, 'SE')
    elif u[0] == v[0] and u[1] > v[1]:
        u1, u2 = get_subnode_coords(u, 'SW'), get_subnode_coords(u, 'SE')
        v1, v2 = get_subnode_coords(v, 'NW'), get_subnode_coords(v, 'NE')
    elif u[1] == v[1] and u[0] < v[0]:
        u1, u2 = get_subnode_coords(u, 'NE'), get_subnode_coords(u, 'SE')
        v1, v2 = get_subnode_coords(v, 'NW'), get_subnode_coords(v, 'SW')
    elif u[1] == v[1] and u[0] > v[0]:
        u1, u2 = get_subnode_coords(u, 'NW'), get_subnode_coords(u, 'SW')
        v1, v2 = get_subnode_coords(v, 'NE'), get_subnode_coords(v, 'SE')
    
    # 计算权重
    weight = 0.0
    if u1 in D and v1 in D:
        weight += D[u1][v1].get("weight", 1.0)
    if u2 in D and v2 in D:
        weight += D[u2][v2].get("weight", 1.0)
    
    return weight / 2.0


class DecGraph:
    """分解图类 - 完整版本移植自core_LSMCPP3"""

    def __init__(self, D: nx.Graph, T: nx.Graph = None, dV: dict = None) -> None:
        self.D = D  # 分解图
        self.T = T if T is not None else nx.Graph()  # 地形图
        self.dV = dV if dV is not None else {}  # 分解映射
        self.V = set(D.nodes)  # 顶点集合
        self.B = set()  # 边界顶点

    def copy(self) -> DecGraph:
        """创建副本"""
        return DecGraph(self.D.copy(), self.T.copy(), self.dV.copy())

    def add_pairing_verts(self, dg_full: DecGraph, V_add: list) -> None:
        """添加配对顶点"""
        self.V = self.V.union(V_add)
        
        # 更新子图D：添加边连接
        for D_v in V_add:
            for ngb in dg_full.D.neighbors(D_v):
                if ngb in self.V:
                    weight = dg_full.D[D_v][ngb].get("weight", 1.0)
                    self.D.add_edge(D_v, ngb, weight=weight)
    
        # 更新其他属性
        self._update_others(dg_full, V_add)

    def del_pairing_verts(self, dg_full: DecGraph, V_del: list) -> bool:
        """删除配对顶点"""
        # 临时移除顶点
        self.D.remove_nodes_from(V_del)

        # 检查连通性
        if not nx.is_connected(self.D):
            # 如果不连通，恢复顶点并返回False
            for D_v in V_del:
                for ngb in dg_full.D.neighbors(D_v):
                    if ngb in self.V:
                        weight = dg_full.D[D_v][ngb].get("weight", 1.0)
                        self.D.add_edge(D_v, ngb, weight=weight)
            return False
        
        # 从顶点集合中移除
        self.V -= set(V_del)

        # 更新其他属性
        self._update_others(dg_full, V_del)
        return True

    def _update_others(self, dg_full: DecGraph, V_mod: list) -> None:
        """更新其他属性（T图和dV映射）"""
        if not V_mod:
            return
            
        # 获取地形权重
        D_v_terrain_weight = dg_full.D.nodes[V_mod[0]].get("terrain_weight", 0)
        base = self.undecomp(V_mod[0])
        old_Tvngb = get_all_possible_ngb(base)
        old_Tvs = [v for v in [base, base + ("top", ), base + ("bot", )]]
        dV = [None, None, None, None]
        
        for old_Tv in old_Tvs:
            for i, item in enumerate(self.decomp(old_Tv)):
                if item is not None and item in self.V:
                    dV[i] = item
        
        # 移除旧的T, dV
        for old_Tv in old_Tvs:
            if old_Tv in self.T:
                self.T.remove_node(old_Tv)
                self.dV.pop(old_Tv, None)
        
        # 添加新的T, dV
        for new_Tv, value in contract_single(dV, base[:2], 4*D_v_terrain_weight).items():
            self.T.add_node(new_Tv, complete=value["complete"])
            self.dV[new_Tv] = value["dV"]
            
            for Tu in [item for item in old_Tvngb if item in self.T.nodes]:
                if Tu[1] == new_Tv[1]:  # 水平邻居
                    _u, _v = (Tu, new_Tv) if Tu[0] < new_Tv[0] else (new_Tv, Tu)
                    if (self.dV[_u][0] and self.dV[_v][3]) or (self.dV[_u][1] and self.dV[_v][2]):
                        weight = terrain_edge_weight(Tu, new_Tv, self.D, self.dV)
                        self.T.add_edge(Tu, new_Tv, weight=weight)
                else:  # 垂直邻居
                    _u, _v = (Tu, new_Tv) if Tu[1] < new_Tv[1] else (new_Tv, Tu)
                    if (self.dV[_u][1] and self.dV[_v][0]) or (self.dV[_u][2] and self.dV[_v][3]):
                        weight = terrain_edge_weight(Tu, new_Tv, self.D, self.dV)
                        self.T.add_edge(Tu, new_Tv, weight=weight)
        
        # 更新边界顶点
        V_mod_ngbs = set()
        for v in V_mod:
            V_mod_ngbs = V_mod_ngbs.union([v] + list(dg_full.D.neighbors(v)))
        self._update_boundary_verts(dg_full, V_mod_ngbs)

    def _update_boundary_verts(self, dg_full: DecGraph, V_mod: list) -> None:
        """更新边界顶点"""
        # 移除受影响的边界顶点
        V_mod_ngbs = set()
        for v in V_mod:
            V_mod_ngbs = V_mod_ngbs.union([v] + list(dg_full.D.neighbors(v)))
        
        self.B -= set(V_mod_ngbs)
        
        # 重新计算边界顶点
        for b in V_mod_ngbs:
            if b not in self.V:
                for v in dg_full.D.neighbors(b):
                    if v in self.V:
                        self.B.add(b)

    def undecomp(self, D_v: tuple) -> tuple:
        """从分解顶点恢复原顶点"""
        ret = None
        base = undecomp(D_v)
        for suffix in [None, "top", "bot"]:
            Tv = base + (suffix, ) if suffix else base
            if Tv in self.dV and D_v in self.dV[Tv]:
                assert ret is None
                ret = Tv
        return ret

    def decomp(self, Tv: tuple) -> List[tuple]:
        """将顶点分解为子顶点"""
        return [dv if dv in self.V else None for dv in decomp(Tv)]

    def Tv_ngb(self, Tv: tuple, dir: int) -> tuple:
        """获取Tv指定方向的邻居"""
        offset = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # S, E, N, W
        for ngb in self.T.neighbors(Tv):
            if ngb[0] == Tv[0] + offset[dir][0] and ngb[1] == Tv[1] + offset[dir][1]:
                return ngb
        return None

    def Tv_bot(self, u: tuple, v: tuple, Tv: tuple) -> tuple:
        """获取底部邻居"""
        lr = v[0] % 1 > 0.5
        tb = v[1] % 1 > 0.5
        if lr and tb:
            if u == (v[0]+0.5, v[1]):
                return self.Tv_ngb(Tv, 2)
            if u == (v[0], v[1]+0.5):
                return self.Tv_ngb(Tv, 1)
        elif not lr and tb:
            if u == (v[0]-0.5, v[1]):
                return self.Tv_ngb(Tv, 2)
            if u == (v[0], v[1]+0.5):
                return self.Tv_ngb(Tv, 3)
        elif lr and not tb:
            if u == (v[0]+0.5, v[1]):
                return self.Tv_ngb(Tv, 0)
            if u == (v[0], v[1]-0.5):
                return self.Tv_ngb(Tv, 1)
        elif not lr and not tb:
            if u == (v[0]-0.5, v[1]):
                return self.Tv_ngb(Tv, 0)
            if u == (v[0], v[1]-0.5):
                return self.Tv_ngb(Tv, 3)
        return None

    def common_ngb(self, Tu: tuple, Tv: tuple) -> tuple:
        """获取共同邻居"""
        for ngb in self.T.neighbors(Tu):
            if ngb in self.T.neighbors(Tv):
                return ngb
        return None

    def is_connected(self) -> bool:
        """检查图是否连通"""
        return nx.is_connected(self.D)

    def get_vertices(self) -> set:
        """获取顶点集合"""
        return self.V

    def get_boundary_vertices(self) -> set:
        """获取边界顶点"""
        return self.B

    def draw(self, ax, color='k') -> None:
        """绘制分解图"""
        # 绘制D图顶点
        for v in self.D.nodes:
            ax.plot(v[0], v[1], f'.{color}')
        
        # 绘制D图边
        for u, v in self.D.edges:
            ax.plot([u[0], v[0]], [u[1], v[1]], f'.--{color}')
        
        # 绘制T图顶点
        for v in self.T.nodes:
            ax.plot(v[0], v[1], f's{color}')
        
        # 绘制T图边
        for u, v in self.T.edges:
            ax.plot([u[0], v[0]], [u[1], v[1]], f's-{color}')


# 辅助函数
def create_decgraph_from_path(D: nx.Graph, path: list) -> DecGraph:
    """从路径创建分解图"""
    decgraph = DecGraph(D)
    
    if path:
        # 添加路径中的所有顶点
        decgraph.add_pairing_verts(DecGraph(D), path)
    
    return decgraph


def merge_decgraphs(dg1: DecGraph, dg2: DecGraph, dg_full: DecGraph) -> DecGraph:
    """合并两个分解图"""
    # 创建新的分解图
    merged = DecGraph(dg_full.D)
    
    # 合并顶点
    merged.V = dg1.V.union(dg2.V)
    
    # 重新构建子图
    for v in merged.V:
        merged.D.add_node(v)
        
    # 添加边连接
    for v in merged.V:
        for ngb in dg_full.D.neighbors(v):
            if ngb in merged.V:
                weight = dg_full.D[v][ngb].get("weight", 1.0)
                merged.D.add_edge(v, ngb, weight=weight)
    
    # 更新边界顶点
    merged._update_boundary_verts(dg_full, list(merged.V))
    
    return merged


# 简化版本：用于测试和兼容性
def create_simple_decgraph(D: nx.Graph, vertices: list = None) -> DecGraph:
    """创建简单的分解图"""
    if vertices is None:
        vertices = list(D.nodes)
    
    decgraph = DecGraph(D)
    
    # 添加所有顶点
    for v in vertices:
        decgraph.D.add_node(v)
    
    # 添加边连接
    for i in range(len(vertices)):
        for j in range(i+1, len(vertices)):
            u, v = vertices[i], vertices[j]
            if D.has_edge(u, v):
                weight = D[u][v].get("weight", 1.0)
                decgraph.D.add_edge(u, v, weight=weight)
    
    decgraph.V = set(vertices)
    
    return decgraph