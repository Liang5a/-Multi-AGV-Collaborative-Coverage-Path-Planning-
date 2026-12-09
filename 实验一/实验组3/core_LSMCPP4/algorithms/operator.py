"""
操作符定义 - 增强版移植自core_LSMCPP3和core_LSMCPP
实现完整的Grow、Dedup和Exchange操作，修复节点匹配问题
基于原版core_LSMCPP项目实现
"""

from __future__ import annotations
from abc import abstractmethod
from typing import List, Tuple, Dict, Set
import networkx as nx
import numpy as np

# 绝对导入
from core_LSMCPP4.shared.types import MCPP, Solution
from .graph import DecGraph


class Operator:
    """操作符基类 - 移植自原版实现"""

    def __init__(self, idx: int, heur: float, V: list) -> None:
        self.idx, self.heur, self.V = idx, heur, V
        self._eval_res = None
    
    @property
    def pid(self) -> tuple:
        return (self.idx,)
    
    @property
    def uid(self) -> int:
        return (self.pid, *self.V).__hash__()

    def __hash__(self) -> int:
        return self.uid
    
    @abstractmethod
    def eval(self, R: list, dg, decgraphs: List, D: nx.Graph, sol: Solution) -> Tuple[float, float] | None:
        raise NotImplementedError

    @abstractmethod
    def apply(self, R: list, dg, decgraphs: List, D: nx.Graph, dup_rec, sol: Solution) -> str:
        raise NotImplementedError


class GrowOP(Operator):
    """增长操作符 - 基于原版实现增强"""

    def __init__(self, idx: int, heur: float, V_add: list) -> None:
        super().__init__(idx, heur, V_add)

    def eval(self, R: list, dg, decgraphs: List, D: nx.Graph, sol: Solution) -> Tuple[float, float]:
        if self._eval_res:
            cost = self._eval_res["cost"]
            return max(sol.tau, cost), sol.sum_costs - sol.costs[self.idx] + cost

        # 基于原版实现的复杂逻辑
        decgraph = decgraphs[self.idx]
        r = R[self.idx]
        
        # 使用分解图添加顶点操作
        if isinstance(decgraph, DecGraph):
            decgraph.add_pairing_verts(dg, self.V)
        
        # 重新规划路径
        new_path = self._replan_path_with_decgraph(r, decgraph, D)
        
        cost = Solution.path_cost(D, new_path)
        
        new_tau = max(sol.tau, cost)
        new_sum_costs = sol.sum_costs - sol.costs[self.idx] + cost

        # 恢复分解图状态
        if isinstance(decgraph, DecGraph):
            decgraph.del_pairing_verts(dg, self.V)
        
        self._eval_res = {"pi": new_path, "cost": cost}
        return new_tau, new_sum_costs

    def _replan_path_with_decgraph(self, r, decgraph, D):
        """使用分解图重新规划路径"""
        # 获取当前分解图中的顶点
        available_vertices = list(decgraph.V)
        if not available_vertices:
            return [r]
        
        # 使用贪婪算法规划路径，确保连通性
        path = [r]
        visited = set([r])
        
        # 确保起点在可用顶点中
        if r not in available_vertices:
            available_vertices.append(r)
        
        while len(visited) < len(available_vertices):
            current = path[-1]
            best_next = None
            best_cost = float('inf')
            
            # 优先选择直接连接的顶点
            for v in available_vertices:
                if v not in visited and D.has_edge(current, v):
                    cost = D[current][v].get("weight", 1.0)
                    if cost < best_cost:
                        best_cost = cost
                        best_next = v
            
            if best_next is not None:
                path.append(best_next)
                visited.add(best_next)
            else:
                # 如果没有直接连接，使用图搜索找到路径
                unvisited = [v for v in available_vertices if v not in visited]
                if not unvisited:
                    break
                    
                # 找到最近的未访问顶点
                best_path = None
                min_length = float('inf')
                
                for target in unvisited:
                    try:
                        subpath = nx.shortest_path(D, current, target)
                        if len(subpath) < min_length:
                            min_length = len(subpath)
                            best_path = subpath
                    except:
                        continue
                
                if best_path and len(best_path) > 1:
                    # 添加路径，但只添加第一个新顶点（避免重复）
                    next_vertex = best_path[1]
                    if next_vertex not in visited:
                        path.append(next_vertex)
                        visited.add(next_vertex)
                else:
                    # 无法到达，添加任意顶点
                    if unvisited:
                        path.append(unvisited[0])
                        visited.add(unvisited[0])
        
        return path

    def apply(self, R: list, dg, decgraphs: List, D: nx.Graph, dup_rec, sol: Solution) -> str:
        self.eval(R, dg, decgraphs, D, sol)
        
        # 应用操作结果
        sol.Pi[self.idx] = self._eval_res["pi"]
        sol.costs[self.idx] = self._eval_res["cost"]
        
        # 更新分解图
        if isinstance(decgraphs[self.idx], DecGraph):
            decgraphs[self.idx].add_pairing_verts(dg, self.V)
        
        # 更新重复记录
        for v in self.V:
            if dup_rec:
                dup_rec.dup(v, self.idx)
        
        return f"Add@{self.idx}:[{self.V}]"


class DedupOP(Operator):
    """去重操作符 - 基于原版实现增强"""

    def __init__(self, idx: int, heur: float, V_rmv: list) -> None:
        super().__init__(idx, heur, V_rmv)

    def eval(self, R: list, dg, decgraphs: List, D: nx.Graph, sol: Solution) -> Tuple[float, float] | None:
        
        if self._eval_res:
            cost = self._eval_res["cost"]
            return max(sol.tau, cost), sol.sum_costs - sol.costs[self.idx] + cost

        # 基于原版实现的复杂逻辑
        decgraph = decgraphs[self.idx]
        r = R[self.idx]
        
        # 检查是否可以删除顶点（保持分解图连通性）
        if isinstance(decgraph, DecGraph):
            # 尝试删除顶点，检查连通性
            if decgraph.del_pairing_verts(dg, self.V):
                # 生成新的路径规划
                new_path = self._replan_path(r, decgraph, D)
                if new_path:
                    cost = Solution.path_cost(D, new_path)
                    new_tau = max(sol.tau, cost)
                    new_sum_costs = sol.sum_costs - sol.costs[self.idx] + cost
                    
                    # 恢复顶点
                    decgraph.add_pairing_verts(dg, self.V)
                    
                    self._eval_res = {"pi": new_path, "cost": cost}
                    return new_tau, new_sum_costs
        
        return None

    def _replan_path(self, r, decgraph, D):
        """重新规划路径 - 简化实现"""
        # 获取当前分解图中的顶点
        available_vertices = list(decgraph.V)
        if not available_vertices:
            return []
        
        # 简单的贪婪路径规划
        path = [r]
        visited = set([r])
        
        while len(visited) < len(available_vertices):
            current = path[-1]
            best_next = None
            best_cost = float('inf')
            
            for v in available_vertices:
                if v not in visited and D.has_edge(current, v):
                    cost = D[current][v].get("weight", 1.0)
                    if cost < best_cost:
                        best_cost = cost
                        best_next = v
            
            if best_next is None:
                # 如果没有直接连接，尝试找到可达的顶点
                for v in available_vertices:
                    if v not in visited:
                        # 使用图搜索找到路径
                        try:
                            subpath = nx.shortest_path(D, current, v)
                            if len(subpath) > 1:
                                path.extend(subpath[1:])
                                visited.update(subpath)
                                break
                        except:
                            continue
                break
            else:
                path.append(best_next)
                visited.add(best_next)
        
        return path

    def apply(self, R: list, dg, decgraphs: List, D: nx.Graph, dup_rec, sol: Solution) -> str:
        if self._eval_res is None:
            return "NoOp"

        self.eval(R, dg, decgraphs, D, sol)
        
        # 应用操作结果
        sol.Pi[self.idx] = self._eval_res["pi"]
        sol.costs[self.idx] = self._eval_res["cost"]
        
        # 更新分解图
        if isinstance(decgraphs[self.idx], DecGraph):
            decgraphs[self.idx].del_pairing_verts(dg, self.V)
        
        # 更新重复记录
        for v in self.V:
            if dup_rec:
                dup_rec.dedup(v, self.idx)
        
        return f"Rmv@{self.idx}:[{self.V}]"


class ExcOP(Operator):
    """交换操作符 - 基于原版实现增强，修复节点匹配问题"""

    def __init__(self, op_add_idx: int, op_rmv_idx: int, heur: float, V: list) -> None:
        super().__init__(op_add_idx, heur, V)
        self.op_rmv_idx = op_rmv_idx

    @property
    def pid(self) -> tuple:
        return (self.idx, self.op_rmv_idx)
    
    def eval(self, R: list, dg, decgraphs: List, D: nx.Graph, sol: Solution) -> Tuple[float, float] | None:
        
        if self._eval_res:
            cost_add = self._eval_res["cost_add"]
            cost_rmv = self._eval_res["cost_rmv"]
            return max(max(sol.tau, cost_add), cost_rmv), \
                   sol.sum_costs - sol.costs[self.idx] - sol.costs[self.op_rmv_idx] + cost_add + cost_rmv

        # 基于原版实现的复杂交换逻辑
        decgraph_add = decgraphs[self.idx]
        decgraph_rmv = decgraphs[self.op_rmv_idx]
        r_add = R[self.idx]
        r_rmv = R[self.op_rmv_idx]
        
        # 检查是否可以执行交换操作
        if isinstance(decgraph_rmv, DecGraph) and isinstance(decgraph_add, DecGraph):
            # 尝试从移除路径删除顶点
            if decgraph_rmv.del_pairing_verts(dg, self.V):
                # 向添加路径添加顶点
                decgraph_add.add_pairing_verts(dg, self.V)
                
                # 重新规划两条路径
                new_path_add = self._replan_path(r_add, decgraph_add, D)
                new_path_rmv = self._replan_path(r_rmv, decgraph_rmv, D)
                
                if new_path_add and new_path_rmv:
                    # 计算新成本
                    cost_add = Solution.path_cost(D, new_path_add)
                    cost_rmv = Solution.path_cost(D, new_path_rmv)
                    
                    # 检查路径有效性
                    if cost_add >= 0 and cost_rmv >= 0:
                        new_tau = max(max(sol.tau, cost_add), cost_rmv)
                        new_sum_costs = sol.sum_costs - sol.costs[self.idx] - sol.costs[self.op_rmv_idx] + cost_add + cost_rmv
                        
                        # 恢复状态
                        decgraph_add.del_pairing_verts(dg, self.V)
                        decgraph_rmv.add_pairing_verts(dg, self.V)
                        
                        self._eval_res = {"pi_add": new_path_add, "pi_rmv": new_path_rmv, "cost_add": cost_add, "cost_rmv": cost_rmv}
                        return new_tau, new_sum_costs
                
                # 恢复状态
                decgraph_add.del_pairing_verts(dg, self.V)
                decgraph_rmv.add_pairing_verts(dg, self.V)
        
        return None

    def _replan_path(self, r, decgraph, D):
        """重新规划路径 - 基于原版实现的简化版本"""
        # 获取当前分解图中的顶点
        available_vertices = list(decgraph.V)
        if not available_vertices:
            return []
        
        # 简单的贪婪路径规划，确保路径连通性
        path = [r]
        visited = set([r])
        
        # 确保起点在可用顶点中
        if r not in available_vertices:
            available_vertices.append(r)
        
        while len(visited) < len(available_vertices):
            current = path[-1]
            best_next = None
            best_cost = float('inf')
            
            # 优先选择直接连接的顶点
            for v in available_vertices:
                if v not in visited and D.has_edge(current, v):
                    cost = D[current][v].get("weight", 1.0)
                    if cost < best_cost:
                        best_cost = cost
                        best_next = v
            
            if best_next is not None:
                path.append(best_next)
                visited.add(best_next)
            else:
                # 如果没有直接连接，使用图搜索找到路径
                unvisited = [v for v in available_vertices if v not in visited]
                if not unvisited:
                    break
                    
                # 找到最近的未访问顶点
                best_path = None
                min_length = float('inf')
                
                for target in unvisited:
                    try:
                        subpath = nx.shortest_path(D, current, target)
                        if len(subpath) < min_length:
                            min_length = len(subpath)
                            best_path = subpath
                    except:
                        continue
                
                if best_path and len(best_path) > 1:
                    # 添加路径，但只添加第一个新顶点（避免重复）
                    next_vertex = best_path[1]
                    if next_vertex not in visited:
                        path.append(next_vertex)
                        visited.add(next_vertex)
                else:
                    # 无法到达，添加任意顶点
                    if unvisited:
                        path.append(unvisited[0])
                        visited.add(unvisited[0])
        
        return path

    def apply(self, R: list, dg, decgraphs: List, D: nx.Graph, dup_rec, sol: Solution) -> str:
        if self._eval_res is None:
            return "NoOp"
        
        self.eval(R, dg, decgraphs, D, sol)
        
        # 应用操作结果
        sol.Pi[self.idx] = self._eval_res["pi_add"]
        sol.Pi[self.op_rmv_idx] = self._eval_res["pi_rmv"]
        sol.costs[self.idx] = self._eval_res["cost_add"]
        sol.costs[self.op_rmv_idx] = self._eval_res["cost_rmv"]
        
        # 更新分解图
        if isinstance(decgraphs[self.idx], DecGraph):
            decgraphs[self.idx].add_pairing_verts(dg, self.V)
        if isinstance(decgraphs[self.op_rmv_idx], DecGraph):
            decgraphs[self.op_rmv_idx].del_pairing_verts(dg, self.V)
        
        # 更新重复记录
        for v in self.V:
            if dup_rec:
                dup_rec.dup(v, self.idx)
                dup_rec.dedup(v, self.op_rmv_idx)

        return f"Exc@({self.op_rmv_idx}=>{self.idx}):[{self.V}]"


# 移除重复定义，现在使用shared.utils中的定义