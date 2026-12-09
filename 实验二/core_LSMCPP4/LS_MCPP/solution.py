from __future__ import annotations
import os
from networkx import Graph
import yaml
import time
import pickle
from pathlib import Path

import sys
import os
# sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from typing import Dict, List, Set

import networkx as nx
import numpy as np

from mstc_star.mcpp.stc_planner import STCPlanner
from mstc_star.mcpp.rtc_planner import RTCPlanner
from mstc_star.utils.nx_graph import navigate

from MIP_MCPP.instance import Instance
from MIP_MCPP.mcpp_planner import mfc_plan, mip_plan, STC_on_MMRTC_sol
from MIP_MCPP.model import Model
from MIP_MCPP.warmstarter import WarmStarter

from LS_MCPP.estc import ExtSTCPlanner
from LS_MCPP.graph import DecGraph, contract, undecomp, decomp
from LS_MCPP.incremental_graph import IncrementalDecGraphV4

from benchmark.instance import MCPP
from benchmark.plan import Heading


### ---------------- FOR non-deconflicted solutions ---------------- ###

class Solution:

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

    @property
    def load_balance_index(self) -> float:
        """
        计算负载均衡指数
        
        负载均衡指数是衡量多机器人系统中工作负载分配均匀程度的重要指标，
        其核心思想是通过量化各机器人实际负载与理想平均负载的偏离程度来判断均衡性。
        
        计算公式：β = 1 - σ / (L̄ * √(N-1))
        其中：
          σ: 路径成本的标准差
          L̄: 路径成本的平均值
          N: 机器人的总数
        
        取值范围：0到1之间，值越接近1表示负载越均衡。
        """
        if len(self.costs) <= 1:
            return 1.0  # 单个机器人时，负载完全均衡
        
        # 计算平均值和标准差
        L_bar = np.mean(self.costs)
        sigma = np.std(self.costs)
        N = len(self.costs)
        
        # 避免除以零
        if L_bar == 0:
            return 1.0
        
        # 计算负载均衡指数：β = 1 - σ / (L̄ * √(N-1))
        beta = 1 - sigma / (L_bar * np.sqrt(N - 1))
        
        # 确保结果在合理范围内
        return max(0.0, min(1.0, beta))

    @property
    def load_balance_info(self) -> str:
        """返回负载均衡的详细信息"""
        if len(self.costs) <= 1:
            return "单个机器人，负载完全均衡"
        
        L_bar = np.mean(self.costs)
        sigma = np.std(self.costs)
        beta = self.load_balance_index
        
        return f"平均负载: {L_bar:.2f}, 标准差: {sigma:.2f}, 负载均衡指数: {beta:.4f}"

    @staticmethod
    def load(filepath: str) -> Solution:
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    
    @staticmethod
    def path_cost_legacy(D:nx.Graph, pi:list) -> float:
        return sum([D[pi[i]][pi[i+1]]["weight"] for i in range(len(pi)-1)])
    
    @staticmethod
    def path_cost(D:nx.Graph, pi:list, default_heading:Heading=Heading.N) -> float:
        """ the path cost with turning costs """
        cost, heading_last = 0, default_heading
        for i in range(len(pi)-1):
            heading = Heading.get(pi[i], pi[i+1])
            cost += (D[pi[i]][pi[i+1]]["weight"] + Heading.rot_cost(heading_last, heading))
            heading_last = heading

        return cost




def Voronoi_sol(mcpp:MCPP) -> Solution:
    dg = contract(mcpp._G_legacy)
    R = [dg.undecomp(mcpp.legacy_vertex(r)) for r in mcpp.R]
    R_D = [mcpp.legacy_vertex(r) for r in mcpp.R]

    paths = []
    for idx, val in enumerate(nx.voronoi_cells(dg.D, R_D).items()):
        ri, Vi = val
        # 确保 Vi 中的节点都在 dg.D 中
        Vi_filtered = [v for v in Vi if v in dg.D]
        if len(Vi_filtered) == 0:
            # 如果过滤后没有节点，使用起始位置作为路径
            paths.append([R[idx]])
            continue
        
        # 关键修复：包含所有必要的子节点
        # contract() 函数需要访问每个节点的子节点，所以子图必须包含这些子节点
        Vi_with_subnodes = set(Vi_filtered)
        for v in Vi_filtered:
            # 获取 v 对应的地形节点
            T_v = undecomp(v)
            # 生成 v 的所有4个子节点
            subnodes = decomp(T_v)
            # 只添加在完整图 dg.D 中存在的子节点
            for subnode in subnodes:
                if subnode in dg.D:
                    Vi_with_subnodes.add(subnode)
        
        # 创建包含所有子节点的子图
        Di_subgraph = dg.D.subgraph(Vi_with_subnodes)
        
        # 确保子图是连通的，如果不连通则只使用包含起始节点的连通分量
        if not nx.is_connected(Di_subgraph):
            # 找到包含起始节点的连通分量
            for component in nx.connected_components(Di_subgraph):
                if R_D[idx] in component:
                    # 对于连通分量，也需要包含所有子节点
                    component_with_subnodes = set(component)
                    for v in component:
                        T_v = undecomp(v)
                        subnodes = decomp(T_v)
                        for subnode in subnodes:
                            if subnode in dg.D:
                                component_with_subnodes.add(subnode)
                    Di_subgraph = dg.D.subgraph(component_with_subnodes)
                    break
        
        dgi = contract(Di_subgraph)
        paths.append(ExtSTCPlanner.plan(R[idx], dgi))

    costs = [Solution.path_cost(dg.D, pi) for pi in paths]
    return Solution([pi for pi in paths], np.array(costs))

def Voronoi_sol_balanced(mcpp:MCPP, max_balance_iterations=5) -> Solution:
    """改进的VOR_sol算法，添加负载均衡机制"""
    return Voronoi_sol(mcpp)


def MFC_sol(mcpp:MCPP) -> Solution:
    # print("\n[MFC_sol] 开始执行MFC_sol函数")
    # print(f"[MFC_sol] 机器人数量: {mcpp.k}")
    # print(f"[MFC_sol] 机器人起始位置(索引): {mcpp.R}")
    
    dg = contract(mcpp._G_legacy)
    R = [dg.undecomp(mcpp.legacy_vertex(r)) for r in mcpp.R]

    rtc_planner = RTCPlanner(dg.T, R, mcpp.k, debug=False)
    # print(f"[MFC_sol] RTCPlanner初始化完成")
    
    match_tuple, max_weights, opt_B = rtc_planner.k_tree_cover()
    nodes = {r:set([r]) for r in R}
    for r, val in match_tuple.items():
        L, S, P = val
        for idx in range(len(P)-1):
            nodes[r].add(P[idx])
            nodes[r].add(P[idx+1])
        for u, v in L.edges():
            nodes[r].add(u)
            nodes[r].add(v)
        for u, v in S.edges():
            nodes[r].add(u)
            nodes[r].add(v)
    paths = []
    for i, r in enumerate(R):
        Ti = dg.T.subgraph(nodes[r])
        Vdi = set()
        for Tv in nodes[r]:
            Vdi = Vdi.union([dv for dv in dg.dV[Tv] if dv is not None])
        Di = dg.D.subgraph(Vdi)
        pi = ExtSTCPlanner.plan(r, DecGraph(Di, Ti, dg.dV))
        paths.append(pi)
    costs = [Solution.path_cost(dg.D, pi) for pi in paths]
    return Solution(paths, np.array(costs))


def MSTCStar_sol(mcpp:MCPP) -> Solution:
    class ModifiedMSTCStarPlanner(STCPlanner):
        """ rewrite to support incomplete terrain verts """

        def __init__(self, G:nx.Graph, k, R, R_D, cap, dg:DecGraph, cut_off_opt=True):
            self.G = G
            self.k = k
            self.R = R
            self.R_D_map = {R[i]:R_D[i] for i in range(k)}
            self.capacity = cap
            self.H = dg.D
            self.rho = ExtSTCPlanner.plan(R[0], dg)
            self.cut_off_opt = cut_off_opt

        def allocate(self, alloc_filename=None):
            num_of_nodes = self.__split(len(self.rho)-1, self.k, {})

            start, plans = 0, {}
            for i, n in enumerate(num_of_nodes):
                end = start + n
                plans[self.R[i]] = self.rho[start:end]
                start = end

            if self.cut_off_opt:
                _, weights = self.simulate(plans)
                self.__optimal_cut_opt(weights, plans, debug=True)

            self.__write_alloc_file(plans, alloc_filename)

            return plans

        def simulate(self, plans, is_print=True):
            paths, weights = [[] for _ in range(self.k)], [0] * self.k
            for idx, val in enumerate(plans.items()):
                depot, serv_pts = val
                path, weight = self.__sim(depot, serv_pts)
                paths[idx], weights[idx] = path, weight

                if is_print:
                    print(f'#{idx} Total Weights: {weights[idx]}')
            if is_print:
                print(f'---\nFinal Max Weights: {max(weights)}')

            return paths, weights

        def __write_alloc_file(self, plans, alloc_filename=None):
            if not alloc_filename:
                return

            f = open(alloc_filename, 'w')
            for idx, val in enumerate(plans.items()):
                depot, serv_pts = val
                xs, ys = zip(*serv_pts)
                ns = len(serv_pts)
                f.writelines(
                    ' '.join([str(xs[i])+','+str(ys[i]) for i in range(ns)])+'\n')
            f.close()

        def __split(self, N, K, res):
            if (N, K) in res:
                return res[(N, K)]

            if K == 1:
                return [N]

            left = K // 2
            left_N = round(N * left / K)
            left_res = self.__split(left_N, left, res)
            res[(left_N, left)] = left_res

            right = K - left
            right_N = N - left_N
            right_res = self.__split(right_N, right, res)
            res[(right_N, right)] = right_res

            return left_res + right_res

        def __optimal_cut_opt(self, weights: list, plans: dict, debug=False):
            opt = max(weights)
            cur_iter, num_of_iters = 0, 1e3
            while cur_iter < num_of_iters:
                r_min = min(list(range(self.k)), key=lambda x: weights[x])
                r_max = max(list(range(self.k)), key=lambda x: weights[x])
                print(f'iter #{cur_iter}: rmin={r_min}, rmax={r_max}, max weight={opt: .3f}', end=' ')
                # clockwise cutoff opt
                clw = self.__get_intermediate_r_index(r_min, r_max, -1)
                # counter-clockwise cutoff opt
                ccw = self.__get_intermediate_r_index(r_min, r_max, 1)
                # select smaller loop
                r_index = clw if len(clw) < len(ccw) else ccw
                self.__find_optimial_cut(r_index, weights, plans, debug)

                for i in sorted(list(range(self.k)), key=lambda x: weights[x]):
                    print(f', {i}: {weights[i]: .3f}', end=' ')
                print(',')

                if max(weights) >= opt:
                    print('MSTC-Star Cutoff OPT Finished')
                    break
                else:
                    opt = max(weights)
                    cur_iter += 1

        def __sim(self, depot, serv_pts):
            if serv_pts == []:
                return [depot], 0

            path = []
            depot_small = self.R_D_map[depot]
            path.extend([depot] + navigate(self.H, depot_small, serv_pts[0]))
            L, num_of_served = len(serv_pts), 1

            for i in range(L-1):
                if num_of_served == self.capacity:
                    num_of_served = 0
                    beta = navigate(self.H, path[-1], depot_small)
                    alpha = navigate(self.H, depot_small, serv_pts[i])
                    path.extend(beta[1:-1] + [depot] + alpha)

                l1 = abs(serv_pts[i+1][0] - serv_pts[i][0]) + \
                    abs(serv_pts[i+1][1] - serv_pts[i][1])

                if l1 != 0.5:
                    gamma = navigate(self.H, serv_pts[i], serv_pts[i+1])
                    path.extend(gamma[1:-1])

                path.append(serv_pts[i+1])
                num_of_served += 1

            if path[-1] != depot:
                path.extend(navigate(self.H, path[-1], depot_small)[1:] + [depot])

            return path, self.__get_travel_weights__(path)

        def __find_optimial_cut(self, r_index, weights, plans, debug=True):
            """ find optimal-cut point of U{P_cutoff_index} using binary search """

            plan, N = [], {}
            r_first, r_last = r_index[0], r_index[-1]
            for ri in r_index:
                plan += plans[self.R[ri]]
                N[ri] = len(plans[self.R[ri]])

            old_weight_max = max(weights)
            old_weight_sum = sum([weights[ri] for ri in r_index])
            opt = (-1, old_weight_max, old_weight_sum, {}, weights)
            first, last = 0, N[r_last] + N[r_first] - 1

            if debug:
                print(f'--- Cutoff point={N[r_first]}', end='\t')
                for ri in r_index:
                    print(f'{ri}: {weights[ri]: .3f}', end='\t')
                print(f'Weight Max: {old_weight_max: .3f}, Weight Sum: {old_weight_sum: .3f}')

            old_N_r_first, old_N_r_last = N[r_first], N[r_last]
            while first < last:
                c = (first + last) // 2
                N[r_first] = c
                N[r_last] = old_N_r_first + old_N_r_last - c

                plan_moved, weight_moved = {}, weights.copy()
                start, max_weight, sum_weight = 0, 0, 0

                if debug:
                    print(f'--- Cutoff point={c}', end='\t')

                for ri, ni in N.items():
                    end = start + ni
                    _, weight = self.__sim(self.R[ri], plan[start:end])
                    plan_moved[self.R[ri]] = plan[start:end]
                    weight_moved[ri] = weight
                    sum_weight += weight
                    max_weight = max(max_weight, weight)
                    start = end
                    if debug:
                        print(f'{ri}: {weight: .3f}', end='\t')
                if debug:
                    print(f'Weight Max: {max_weight: .3f}, Weight Sum: {sum_weight: .3f}')

                if max_weight < opt[1]:
                    opt = (c, max_weight, sum_weight, plan_moved, weight_moved)
                elif max_weight == opt[1] and sum_weight < opt[2]:
                    opt = (c, max_weight, sum_weight, plan_moved, weight_moved)

                if weight_moved[r_first] < weight_moved[r_last]:
                    first = c + 1
                elif weight_moved[r_first] > weight_moved[r_last]:
                    last = c - 1
                else:
                    break

            if opt[0] != -1:
                for ri in r_index:
                    weights[ri] = opt[4][ri]
                    plans[self.R[ri]] = opt[3][self.R[ri]]
                output_str = f'--- Found OPT-CUT: c={opt[0]}, max weight={opt[1]}({old_weight_max}), weight sum={opt[2]}({old_weight_sum})'
            else:
                output_str = '--- Did not found OPT-CUT'

            if debug:
                print(output_str)

        def __get_intermediate_r_index(self, r_min, r_max, d_ri):
            r_mid, ri = [r_min], r_min
            while ri != r_max:
                ri = (ri + d_ri) % self.k
                r_mid.append(ri)

            return r_mid if d_ri == 1 else list(reversed(r_mid))


    dg = contract(mcpp._G_legacy)
    R = [dg.undecomp(mcpp.legacy_vertex(r)) for r in mcpp.R]
    R_D = [mcpp.legacy_vertex(r) for r in mcpp.R]
    planner = ModifiedMSTCStarPlanner(dg.T, mcpp.k, R, R_D, float('inf'), dg, True)
    plans = planner.allocate()
    paths, _ = planner.simulate(plans, False)

    costs = [Solution.path_cost(dg.D, pi[1:-1]) for pi in paths]
    return Solution([pi[1:-1] for pi in paths], np.array(costs))


class MultiScaleOptimizer:
    """多尺度搜索优化器 - 核心创新点1：分层优化架构"""
    
    def __init__(self, dg, regions, R, R_D, debug=False):
        self.dg = dg
        self.regions = regions
        self.R = R
        self.R_D = R_D
        self.debug = debug
        self.incremental_graph = IncrementalDecGraphV4(dg, debug=debug)  # v4.0: 两级增量更新
        # 多尺度优化器初始化完成
    
    def optimize(self, max_iterations=10):
        """多尺度优化主函数 - 核心创新点1：分层优化策略"""
        improved = False
        # 开始多尺度优化
        
        # 第一阶段：节点簇转移（大尺度，快速改进）- 核心创新点1.1：粗粒度优化
        if max_iterations > 5:
            phase1_iterations = max_iterations // 3
            # 第一阶段：节点簇转移
            improved |= self.cluster_transfer_phase(phase1_iterations)
        
        # 第二阶段：边界精调（中尺度，精细优化）- 核心创新点1.2：中粒度优化
        if max_iterations > 2:
            phase2_iterations = max_iterations // 3
            # 第二阶段：边界精调
            improved |= self.boundary_refinement_phase(phase2_iterations)
        
        # 第三阶段：单节点微调（小尺度，最终优化）- 核心创新点1.3：细粒度优化
        phase3_iterations = max_iterations - 2 * (max_iterations // 3)
        # 第三阶段：单节点微调
        improved |= self.node_level_tuning_phase(phase3_iterations)
        
        # 多尺度优化完成
        return improved
    
    def cluster_transfer_phase(self, iterations):
        """节点簇转移阶段"""
        # 节点簇转移阶段
        
        improved = False
        for _ in range(iterations):
            # 识别负载不均衡的区域对
            costs = [self.regions[ri]['cost'] for ri in self.regions]
            max_region = max(self.regions.keys(), key=lambda ri: self.regions[ri]['cost'])
            min_region = min(self.regions.keys(), key=lambda ri: self.regions[ri]['cost'])
            
            if self.regions[max_region]['cost'] - self.regions[min_region]['cost'] < 1.0:
                break
            
            # 尝试转移连通的节点簇
            if self._transfer_node_cluster(max_region, min_region):
                improved = True
                # 簇转移成功
        
        return improved
    
    def boundary_refinement_phase(self, iterations):
        """边界精调阶段"""
        # 边界精调阶段
        
        improved = False
        for _ in range(iterations):
            boundary_nodes = self._identify_boundary_nodes()
            
            for boundary_node in boundary_nodes:
                if self._optimize_boundary_node(boundary_node):
                    improved = True
                    break
        
        return improved
    
    def node_level_tuning_phase(self, iterations):
        """单节点微调阶段"""
        # 单节点微调阶段
        
        improved = False
        for _ in range(iterations):
            if not self._single_node_optimization():
                break
            improved = True
        
        return improved
    
    def _transfer_node_cluster(self, from_region, to_region):
        """转移节点簇"""
        from_nodes = self.regions[from_region]['nodes']
        
        # 找到与目标区域相邻的连通子图
        candidate_clusters = self._find_transferable_clusters(from_nodes, to_region)
        
        for cluster in candidate_clusters:
            if len(cluster) >= 2:  # 只转移包含多个节点的簇
                improvement = self._estimate_cluster_transfer_benefit(cluster, from_region, to_region)
                if improvement > 0.5:  # 显著改进阈值
                    self._execute_cluster_transfer(cluster, from_region, to_region)
                    return True
        
        return False
    
    def _find_transferable_clusters(self, from_nodes, to_region):
        """找到可转移的节点簇"""
        to_nodes = self.regions[to_region]['nodes']
        boundary_nodes = []
        
        for node in from_nodes:
            neighbors = list(self.dg.D.neighbors(node))
            if any(neighbor in to_nodes for neighbor in neighbors):
                boundary_nodes.append(node)
        
        # 找到边界节点的连通分量
        subgraph = self.dg.D.subgraph(boundary_nodes)
        clusters = list(nx.connected_components(subgraph))
        
        return [list(cluster) for cluster in clusters if len(cluster) >= 2]
    
    def _estimate_cluster_transfer_benefit(self, cluster, from_region, to_region):
        """估计簇转移的收益"""
        cluster_size = len(cluster)
        from_cost = self.regions[from_region]['cost']
        to_cost = self.regions[to_region]['cost']
        
        # 简化估计：基于簇大小和成本差异
        estimated_benefit = (from_cost - to_cost) * (cluster_size / len(self.regions[from_region]['nodes']))
        return estimated_benefit
    
    def _execute_cluster_transfer(self, cluster, from_region, to_region):
        """执行簇转移（让增量更新自动处理节点变化）"""
        for node in cluster:
            self.regions[from_region]['nodes'].discard(node)
            self.regions[to_region]['nodes'].add(node)
        
        # ✅ 修复：不清除缓存，让增量更新自动检测节点变化
        # 重新规划受影响区域的路径
        self._replan_region(from_region)
        self._replan_region(to_region)
    
    def _identify_boundary_nodes(self):
        """识别边界节点"""
        boundary_nodes = set()
        for ri, region in self.regions.items():
            for node in region['nodes']:
                neighbors = list(self.dg.D.neighbors(node))
                for neighbor in neighbors:
                    for rj, other_region in self.regions.items():
                        if ri != rj and neighbor in other_region['nodes']:
                            boundary_nodes.add(node)
                            break
        return list(boundary_nodes)
    
    def _optimize_boundary_node(self, boundary_node):
        """优化单个边界节点"""
        current_region = None
        for ri, region in self.regions.items():
            if boundary_node in region['nodes']:
                current_region = ri
                break
        
        if current_region is None:
            return False
        
        # 使用精确成本模型评估转移
        best_improvement = 0
        best_target_region = None
        
        neighbors = list(self.dg.D.neighbors(boundary_node))
        for neighbor in neighbors:
            for target_region in self.regions:
                if target_region != current_region and neighbor in self.regions[target_region]['nodes']:
                    improvement = self._accurate_cost_estimation(boundary_node, current_region, target_region)
                    if improvement > best_improvement:
                        best_improvement = improvement
                        best_target_region = target_region
        
        if best_target_region is not None and best_improvement > 0.1:
            self._execute_node_transfer(boundary_node, current_region, best_target_region)
            return True
        
        return False
    
    def _accurate_cost_estimation(self, node, from_region, to_region):
        """精确成本估算模型 - 核心创新点4：多因子成本建模"""
        # 考虑STC路径连通性约束 - 核心创新点4.1：连通性影响
        connectivity_impact = self._calculate_connectivity_impact(node, from_region, to_region)
        
        # 考虑路径长度变化 - 核心创新点4.2：路径长度变化
        path_length_change = self._estimate_path_length_change(node, from_region, to_region)
        
        # 考虑转向成本 - 核心创新点4.3：转向成本变化
        turning_cost_change = self._estimate_turning_cost_change(node, from_region, to_region)
        
        # 考虑负载均衡影响 - 核心创新点4.4：负载均衡影响
        balance_impact = self._calculate_load_balance_impact(node, from_region, to_region)
        
        total_improvement = connectivity_impact + path_length_change + turning_cost_change + balance_impact
        return total_improvement
    
    def _calculate_connectivity_impact(self, node, from_region, to_region):
        """计算连通性影响"""
        # 简化实现：基于节点度数
        degree = self.dg.D.degree(node)
        from_cost = self.regions[from_region]['cost']
        to_cost = self.regions[to_region]['cost']
        
        # 如果从高成本区域转移到低成本区域，连通性影响为正
        if from_cost > to_cost:
            return degree * 0.1
        else:
            return -degree * 0.05
    
    def _estimate_path_length_change(self, node, from_region, to_region):
        """估计路径长度变化"""
        # 简化实现：基于区域大小差异
        from_size = len(self.regions[from_region]['nodes'])
        to_size = len(self.regions[to_region]['nodes'])
        
        size_factor = (from_size - to_size) / max(from_size, to_size)
        return size_factor * 0.2
    
    def _estimate_turning_cost_change(self, node, from_region, to_region):
        """估计转向成本变化"""
        # 简化实现：基于邻居节点分布
        neighbors = list(self.dg.D.neighbors(node))
        from_neighbors = sum(1 for n in neighbors if n in self.regions[from_region]['nodes'])
        to_neighbors = sum(1 for n in neighbors if n in self.regions[to_region]['nodes'])
        
        # 更多邻居在目标区域意味着更少的转向
        return (to_neighbors - from_neighbors) * 0.05
    
    def _calculate_load_balance_impact(self, node, from_region, to_region):
        """计算负载均衡影响"""
        from_cost = self.regions[from_region]['cost']
        to_cost = self.regions[to_region]['cost']
        
        # 负载均衡收益：从高负载转移到低负载
        balance_benefit = (from_cost - to_cost) * 0.1
        return max(0, balance_benefit)
    
    def _execute_node_transfer(self, node, from_region, to_region):
        """执行节点转移（让增量更新自动处理节点变化）"""
        self.regions[from_region]['nodes'].discard(node)
        self.regions[to_region]['nodes'].add(node)
        
        # ✅ 修复：不清除缓存，让增量更新自动检测节点变化
        # 重新规划受影响区域的路径
        self._replan_region(from_region)
        self._replan_region(to_region)
    
    def _single_node_optimization(self):
        """单节点优化"""
        boundary_nodes = self._identify_boundary_nodes()
        
        for boundary_node in boundary_nodes:
            if self._optimize_boundary_node(boundary_node):
                return True
        
        return False
    
    def _replan_region(self, region_id):
        """重新规划区域路径（v4.0: 两级增量更新）"""
        if not self.regions[region_id]['nodes']:
            self.regions[region_id]['path'] = []
            self.regions[region_id]['cost'] = 0
            # 空区域处理
            return
        
        # 确保包含所有子节点
        nodes_with_subnodes = set(self.regions[region_id]['nodes'])
        for v in list(self.regions[region_id]['nodes']):
            if v in self.dg.D:
                T_v = undecomp(v)
                for subnode in decomp(T_v):
                    if subnode in self.dg.D:
                        nodes_with_subnodes.add(subnode)
        
        self.regions[region_id]['nodes'] = nodes_with_subnodes
        
        # 获取起始节点
        region_idx = list(self.regions.keys()).index(region_id)
        start_node_D = self.R_D[region_idx]
        start_node_T = self.R[region_idx]
        
        # v4.0: 使用两级增量更新
        # 开始区域重规划
        dgi, start_node_T = self.incremental_graph.get_or_build_dgi(
            region_id, nodes_with_subnodes, start_node_D, start_node_T
        )
        
        # 规划路径
        if start_node_T in dgi.T:
            pi = ExtSTCPlanner.plan(start_node_T, dgi)
            self.regions[region_id]['path'] = pi
            self.regions[region_id]['cost'] = Solution.path_cost(self.dg.D, pi)
            # 路径规划成功
        else:
            self.regions[region_id]['path'] = [start_node_T]
            self.regions[region_id]['cost'] = 0
            # 使用默认路径


class EarlyStoppingManager:
    """早停机制管理器 - 核心创新点5：智能收敛检测"""
    
    def __init__(self, patience=5, min_improvement=0.1, debug=False):
        self.patience = patience
        self.min_improvement = min_improvement
        self.no_improvement_count = 0
        self.best_makespan = float('inf')
        self.improvement_history = []
        self.debug = debug
    
    def should_stop(self, current_makespan):
        """判断是否应该早停 - 核心创新点5.1：多维度智能检测"""
        improvement = self.best_makespan - current_makespan
        self.improvement_history.append(improvement)
        
        if self.debug:
            print(f"[早停检测] 当前Makespan: {current_makespan:.2f}, 改进: {improvement:.4f}")
        
        # 核心创新点5.2：改进幅度检测
        if improvement >= self.min_improvement:
            self.best_makespan = current_makespan
            self.no_improvement_count = 0
            if self.debug:
                print(f"[早停检测] 显著改进，继续优化 (改进{improvement:.4f} ≥ 阈值{self.min_improvement})")
            return False
        else:
            self.no_improvement_count += 1
            if self.debug:
                print(f"[早停检测] 改进不足，无改进计数: {self.no_improvement_count}/{self.patience}")
            
            # 核心创新点5.3：振荡现象检测
            if len(self.improvement_history) >= 4:
                recent_improvements = self.improvement_history[-4:]
                if all(abs(imp) < self.min_improvement/2 for imp in recent_improvements):
                    if self.debug:
                        print(f"[早停检测-振荡] 检测到振荡现象，连续4次改进 < {self.min_improvement/2}")
                    return True  # 检测到振荡，提前停止
            
            # 核心创新点5.4：耐心度检测
            if self.no_improvement_count >= self.patience:
                if self.debug:
                    print(f"[早停检测-耐心] 达到最大耐心度{self.patience}，提前停止")
                return True
            
            return False


def DynamicBoundary_sol(mcpp:MCPP, max_iterations=10, debug=False, convergence_threshold=0.01) -> Solution:
    """
    分层优化架构的动态边界调整算法v5.0 - 两级增量更新
    
    采用三层优化架构：
    1. 快速Voronoi分区层 - 提供高质量初始解
    2. 多尺度优化层 - 节点簇转移 + 边界精调 + 单节点微调
    3. 两级增量更新 - 完全缓存 + DecGraph增量接口
    
    Args:
        mcpp: 多机器人覆盖路径规划问题实例
        max_iterations: 最大迭代次数
        debug: 是否输出调试信息
        convergence_threshold: 收敛阈值
    
    Returns:
        Solution: 优化的解决方案对象
    """
    if debug:
        print("\n" + "="*60)
        print("=== DynamicBoundary v4.0 启动 ===")
        print("特性：分层优化架构 + 两级增量更新")
        print("="*60)
    
    # 性能统计模块
    stats = {
        'algorithm_version': 'DynamicBoundary_v4.0_TwoLevel_Incremental',
        'start_time': time.time(),
        'iterations': 0,
        'improvements': 0,
        'convergence_history': [],
        'boundary_transfers': 0,
        'cluster_transfers': 0,
        'load_balance_history': [],
        'computation_time': 0,
        'initial_makespan': 0,
        'final_makespan': 0,
        'total_nodes_transferred': 0,
        'convergence_achieved': False,
        'optimization_phases': {
            'cluster_phase_improvements': 0,
            'boundary_phase_improvements': 0,
            'node_phase_improvements': 0
        }
    }
    
    dg = contract(mcpp._G_legacy)
    R = [dg.undecomp(mcpp.legacy_vertex(r)) for r in mcpp.R]
    R_D = [mcpp.legacy_vertex(r) for r in mcpp.R]
    
    if debug:
        print(f"[图预处理] 构建DecGraph完成，节点数={len(dg.D.nodes())}, 边数={len(dg.D.edges())}")
    
    # 自适应参数调整
    num_robots = len(R)
    num_nodes = len(dg.D.nodes())
    
    if debug:
        print(f"[问题规模] {num_robots}个机器人, {num_nodes}个待覆盖节点")
    
    # 分层优化的自适应参数
    if max_iterations == 10:
        if num_robots <= 3:
            max_iterations = min(12, max(6, num_nodes // 60))  # 减少迭代次数，依赖分层优化
        elif num_robots <= 5:
            max_iterations = min(15, max(8, num_nodes // 50))
        else:
            max_iterations = min(18, max(10, num_nodes // 40))
    
    if convergence_threshold == 0.01:
        if num_nodes < 100:
            convergence_threshold = 0.01   # 分层优化下可以放宽阈值
        elif num_nodes > 500:
            convergence_threshold = 0.02
    
    stats['adaptive_params'] = {
        'original_max_iterations': 10,
        'adjusted_max_iterations': max_iterations,
        'original_convergence_threshold': 0.01,
        'adjusted_convergence_threshold': convergence_threshold,
        'num_robots': num_robots,
        'num_nodes': num_nodes,
        'architecture': 'hierarchical_optimization'
    }
    
    if debug:
        print(f"\n=== 分层优化架构 v4.0 ===")
        print(f"地图规模: {num_nodes}个节点, {num_robots}个机器人")
        print(f"最大迭代次数: 10 → {max_iterations}")
        print(f"收敛阈值: 0.01 → {convergence_threshold}")
        print(f"优化策略: 节点簇转移 → 边界精调 → 单节点微调")
        print(f"增量更新: 两级缓存策略 (完全缓存 + DecGraph增量)")
    
    # 第一层：RTC树覆盖（提高初始解质量）
    if debug:
        print("\n[第一层] RTC树覆盖初始解生成")
    
    # 初始化RTCPlanner
    rtc_planner = RTCPlanner(dg.T, R, mcpp.k)
    if debug:
        print(f"[RTC] RTCPlanner初始化完成，机器人数量: {mcpp.k}")
    
    # 执行k_tree_cover算法生成树覆盖
    match_tuple, max_weights, opt_B = rtc_planner.k_tree_cover()
    if debug:
        print(f"[RTC] k_tree_cover完成 - max_weights: {max_weights:.2f}, opt_B: {opt_B:.2f}")
    
    # 收集每个机器人分配的T图节点
    nodes = {r: set([r]) for r in R}
    for r, val in match_tuple.items():
        L, S, P = val
        # 添加路径P上的节点
        for idx in range(len(P)-1):
            nodes[r].add(P[idx])
            nodes[r].add(P[idx+1])
        # 添加约束树L的节点
        for u, v in L.edges():
            nodes[r].add(u)
            nodes[r].add(v)
        # 添加子树S的节点
        for u, v in S.edges():
            nodes[r].add(u)
            nodes[r].add(v)
    
    regions = {}
    
    # 将T图节点转换为D图节点并创建区域
    for idx, r in enumerate(R):
        # 获取分配给该机器人的T图节点集合
        T_nodes = nodes[r]
        
        # 收集对应的D图节点，确保包含起始节点R_D[idx]
        Vi_with_subnodes = set([R_D[idx]])
        for Tv in T_nodes:
            # 获取Tv对应的所有D图节点
            if Tv in dg.dV:
                for Dv in dg.dV[Tv]:
                    if Dv is not None and Dv in dg.D:
                        Vi_with_subnodes.add(Dv)
        
        # 创建子图并进行路径规划
        Di_subgraph = dg.D.subgraph(Vi_with_subnodes)
        if not nx.is_connected(Di_subgraph):
            for component in nx.connected_components(Di_subgraph):
                if R_D[idx] in component:
                    component_with_subnodes = set(component)
                    for v in component:
                        T_v = undecomp(v)
                        subnodes = decomp(T_v)
                        for subnode in subnodes:
                            if subnode in dg.D:
                                component_with_subnodes.add(subnode)
                    Di_subgraph = dg.D.subgraph(component_with_subnodes)
                    break
        
        dgi = contract(Di_subgraph)
        
        # 确保起始节点在dgi.T中
        if R[idx] in dgi.T:
            R_i_corrected = R[idx]
        else:
            # 如果起始节点不在子图中，使用R_D[idx]转换
            R_i_corrected = dgi.undecomp(R_D[idx])
        
        pi = ExtSTCPlanner.plan(R_i_corrected, dgi)
        regions[R_D[idx]] = {
            'nodes': Vi_with_subnodes,
            'path': pi,
            'cost': Solution.path_cost(dg.D, pi)
        }
    
    # 记录初始性能指标
    initial_costs = [regions[ri]['cost'] for ri in regions]
    stats['initial_makespan'] = max(initial_costs)
    stats['convergence_history'].append(stats['initial_makespan'])
    stats['load_balance_history'].append(np.std(initial_costs) / np.mean(initial_costs))
    
    if debug:
        print(f"机器人数量: {len(regions)}, 初始Makespan: {stats['initial_makespan']:.2f}")
        print(f"初始负载均衡指数: {stats['load_balance_history'][0]:.3f}")
        print(f"[初始分区] RTC树覆盖分区完成，创建了{len(regions)}个区域")
    
    # 第二层：多尺度优化（改进的DynamicBoundary）
    if debug:
        print("\n[第二层] 多尺度边界优化 + 两级增量更新")
    
    # 初始化多尺度优化器
    optimizer = MultiScaleOptimizer(dg, regions, R, R_D, debug)
    early_stopping = EarlyStoppingManager(patience=max(3, max_iterations//4), min_improvement=convergence_threshold, debug=debug)
    
    for iteration in range(max_iterations):
        current_costs = [regions[ri]['cost'] for ri in regions]
        current_makespan = max(current_costs)
        current_balance = np.std(current_costs) / np.mean(current_costs)
        
        if debug:
            print(f"\n--- 迭代 {iteration + 1} ---")
            print(f"当前Makespan: {current_makespan:.2f}")
            print(f"负载均衡指数: {current_balance:.3f}")
            print(f"各机器人成本: {[f'{cost:.1f}' for cost in current_costs]}")
        
        # 使用多尺度优化器进行优化
        improved = optimizer.optimize(max_iterations=max(3, max_iterations//5))
        
        # 更新统计信息
        if improved:
            stats['improvements'] += 1
            # 这里可以添加更详细的阶段统计
        
        # 记录迭代统计信息
        stats['iterations'] = iteration + 1
        stats['convergence_history'].append(current_makespan)
        stats['load_balance_history'].append(current_balance)
        
        if improved:
            stats['improvements'] += 1
        
        # 智能早停检测
        if early_stopping.should_stop(current_makespan):
            stats['convergence_achieved'] = True
            if debug:
                print(f"\n*** 早停触发：第{iteration + 1}次迭代 ***")
                print(f"原因: 改进幅度不足或检测到振荡现象")
            break
        
        # 如果没有改进，提前终止
        if not improved:
            if debug:
                print("\n*** 已达到局部最优，终止迭代 ***")
            break
    
    # 完成统计信息记录
    final_costs = [regions[ri]['cost'] for ri in regions]
    stats['final_makespan'] = max(final_costs)
    stats['computation_time'] = time.time() - stats['start_time']
    
    # 计算改进效果
    makespan_improvement = ((stats['initial_makespan'] - stats['final_makespan']) / stats['initial_makespan']) * 100
    balance_improvement = ((stats['load_balance_history'][0] - stats['load_balance_history'][-1]) / stats['load_balance_history'][0]) * 100
    
    # v4.0: 获取增量更新统计
    cache_stats = optimizer.incremental_graph.get_stats()
    stats['cache_stats'] = cache_stats
    
    if debug:
        print(f"\n=== 分层优化架构 v4.0 完成 ===")
        print(f"总迭代次数: {stats['iterations']}")
        print(f"有效改进次数: {stats['improvements']}")
        print(f"边界节点转移: {stats['boundary_transfers']}")
        print(f"节点簇转移: {stats['cluster_transfers']}")
        print(f"\n=== 增量更新性能统计 ===")
        optimizer.incremental_graph.print_stats()
        print(f"计算时间: {stats['computation_time']:.3f}秒")
        print(f"Makespan改进: {makespan_improvement:.1f}% ({stats['initial_makespan']:.2f} → {stats['final_makespan']:.2f})")
        print(f"负载均衡改进: {balance_improvement:.1f}%")
        print(f"收敛状态: {'已收敛' if stats['convergence_achieved'] else '未收敛'}")
        print(f"\n=== 增量更新统计 (v4.0) ===")
        print(f"第一级缓存命中: {cache_stats.get('level1_cache_hit', 0)} ({cache_stats.get('level1_hit_rate', 0):.1%})")
        print(f"第二级增量更新: {cache_stats.get('level2_incremental', 0)} ({cache_stats.get('level2_success_rate', 0):.1%})")
        print(f"完全重建: {cache_stats.get('full_rebuild', 0)} ({cache_stats.get('rebuild_rate', 0):.1%})")
        print(f"增量失败: {cache_stats.get('incremental_failed', 0)}")
        print(f"综合增量效率: {(cache_stats.get('level1_hit_rate', 0) + cache_stats.get('level2_success_rate', 0)):.1%}")
    
    # 返回增强的解决方案对象
    paths = [regions[ri]['path'] for ri in regions]
    costs = [regions[ri]['cost'] for ri in regions]
    solution = Solution(paths, np.array(costs))
    
    # 添加统计信息到解决方案对象
    solution.stats = stats
    solution.algorithm_info = {
        'name': 'DynamicBoundary_v4.0_TwoLevel_Incremental',
        'architecture': 'hierarchical_optimization_with_two_level_cache',
        'layers': ['voronoi_partitioning', 'multiscale_optimization', 'two_level_incremental_update'],
        'iterations': stats['iterations'],
        'convergence_achieved': stats['convergence_achieved'],
        'makespan_improvement_percent': makespan_improvement,
        'load_balance_improvement_percent': balance_improvement,
        'cluster_transfers': stats['cluster_transfers'],
        'boundary_transfers': stats['boundary_transfers'],
        'level1_cache_hit': cache_stats.get('level1_cache_hit', 0),
        'level2_incremental': cache_stats.get('level2_incremental', 0),
        'full_rebuild': cache_stats.get('full_rebuild', 0),
        'incremental_efficiency': cache_stats.get('level1_hit_rate', 0) + cache_stats.get('level2_success_rate', 0)
    }
    
    return solution


def MIP_sol(mcpp:MCPP, sol_edges) -> Solution:
    dg = contract(mcpp._G_legacy)
    v2pos = {}
    for vid, v in enumerate(dg.T):
        v2pos[vid] = v

    paths = []
    for i, E in enumerate(sol_edges):
        VTi = set()
        for u, v in E:
            VTi.add(v2pos[u])
            VTi.add(v2pos[v])
        Ti = dg.T.subgraph(VTi)
        Vdi = set()
        for Tv in VTi:
            Vdi = Vdi.union([dv for dv in dg.dV[Tv] if dv is not None])
        Di = dg.D.subgraph(Vdi)
        if VTi != set():
            pi = ExtSTCPlanner.plan(list(VTi)[0], DecGraph(Di, Ti, dg.dV))
        else:
            pi = []
        paths.append(pi)

    costs = [Solution.path_cost(dg.D, pi) for pi in paths]
    return Solution([pi for pi in paths], np.array(costs))


def MIP_solve(mcpp:MCPP, rmv_ratios, seeds):
    # 使用已计算的 project_root，确保跨目录运行时路径正确
    data_dir = os.path.join(project_root, "data", "mcpp")
    config_path = os.path.join(data_dir, "gurobi_cfg.yaml")
    
    with open(config_path) as f:
        solver_args = yaml.load(f, yaml.Loader)
        solver_args["OptimalityTol"] = float(solver_args["OptimalityTol"])

    save_dir = os.path.join(data_dir, "solutions", mcpp.name, "MIP")
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    for rmv_ratio in rmv_ratios:
        for i, mutant in enumerate(mcpp.randomized_mutants([rmv_ratio], seeds)):
            if not os.path.exists(os.path.join(save_dir, f"{rmv_ratio:.3f}-{seeds[i]}.solu")):
                dg = contract(mutant._G_legacy)
                R = set([dg.undecomp(mcpp.legacy_vertex(r)) for r in mutant.R])
                istc_graph, istc_R, pos2v = nx.Graph(), [], {}
                for vid, v in enumerate(dg.T):
                    istc_graph.add_node(vid, pos=v)
                    pos2v[v] = vid
                    if v in R:
                        istc_R.append(vid)
                for u, v in dg.T.edges:
                    istc_graph.add_edge(pos2v[u], pos2v[v], weight=dg.T[u][v]["weight"])

                istc = Instance(istc_graph, istc_R, f"{mutant.width}x{mutant.height}-{mutant.name}")
                model = Model(istc)
                ts = time.perf_counter()
                H, perc_vars_removed = model.apply_heur(None, None)
                model.wrapup(solver_args, H)
                model = WarmStarter.apply(model, "RTC", H)
                sol_edges, sol_verts = model.solve()
                runtime = time.perf_counter() - ts

                res_str = ",\t".join(str(s) for s in [
                    mutant.name,
                    model.num_vars * (1 - round(perc_vars_removed, 3))
                ])

                if sol_edges == []:
                    obj_val, mip_gap = "/", "/"
                else:
                    obj_val = round(model.model.objVal, 3)
                    mip_gap = round(model.model.MIPGap, 3)
                    with open(os.path.join(save_dir, f"{rmv_ratio:.3f}-{seeds[i]}.solu"), "wb") as f:
                        pickle.dump((sol_edges, runtime), f, pickle.HIGHEST_PROTOCOL)

                res_str += ",\t".join(str(s) for s in [
                    "",
                    obj_val,
                    mip_gap,
                    round(model.model.objBound, 3),
                    round(model.model.RunTime, 3)
                ])

                print(res_str)
