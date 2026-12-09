"""
MSTC-Star规划器 - 完整移植自core_LSMCPP/MSTC_Star/mcpp/mstc_star_planner.py
MSTC-Star算法，支持多智能体协同全覆盖路径规划
"""

import time
import networkx as nx

from .stc_planner import ExtSTCPlanner
from ..utils.nx_graph import navigate


class MSTCStarPlanner(ExtSTCPlanner):
    """MSTC-Star规划器"""
    
    def __init__(self, G: nx.Graph, k, R, cap, cut_off_opt=True):
        """
        初始化MSTC-Star规划器
        
        Args:
            G: 输入图
            k: 机器人数量
            R: 机器人起始位置列表
            cap: 机器人容量
            cut_off_opt: 是否启用截断优化
        """
        self.G = G
        self.k = k
        self.R = R
        self.capacity = cap
        self.cut_off_opt = cut_off_opt

        self.H = self.generate_decomposed_graph(self.G, self.R)
        self.rho = self.generate_cover_trajectory(R[0], self.mst(G))

    def allocate(self, alloc_filename=None):
        """
        递归分割以保持平衡
        基于MSP算法：多机器人巡逻基于平衡图分割的领域分配
        
        Args:
            alloc_filename: 分配文件名
            
        Returns:
            机器人路径字典
        """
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
        """模拟路径执行"""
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
        """写入分配文件"""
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
        """递归分割算法"""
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
        """最优截断优化"""
        opt = max(weights)
        cur_iter, num_of_iters = 0, 1000
        while cur_iter < num_of_iters:
            r_min = min(list(range(self.k)), key=lambda x: weights[x])
            r_max = max(list(range(self.k)), key=lambda x: weights[x])
            
            if debug:
                print(f'iter #{cur_iter}: rmin={r_min}, rmax={r_max}, max weight={opt: .3f}', end=' ')
            
            # 顺时针截断优化
            clw = self.__get_intermediate_r_index(r_min, r_max, -1)
            # 逆时针截断优化
            ccw = self.__get_intermediate_r_index(r_min, r_max, 1)
            # 选择较小的循环
            r_index = clw if len(clw) < len(ccw) else ccw
            self.__find_optimal_cut(r_index, weights, plans, debug)

            if debug:
                for i in sorted(list(range(self.k)), key=lambda x: weights[x]):
                    print(f', {i}: {weights[i]: .3f}', end=' ')
                print(',')

            if max(weights) >= opt:
                if debug:
                    print('MSTC-Star Cutoff OPT Finished')
                break
            else:
                opt = max(weights)
                cur_iter += 1

    def __find_optimal_cut(self, r_index, weights, plans, debug=True):
        """使用二分查找找到最优截断点"""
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
        """获取中间机器人索引"""
        r_mid, ri = [r_min], r_min
        while ri != r_max:
            ri = (ri + d_ri) % self.k
            r_mid.append(ri)

        return r_mid if d_ri == 1 else list(reversed(r_mid))


def test_MSTC_STAR(prefix, R, cap, obs_graph=nx.Graph(), is_write=False, is_show=False):
    """测试MSTC-Star算法"""
    k = len(R)
    print(f'==== {test_MSTC_STAR.__name__} on {prefix}, k={k}, cap={cap} ====')

    ts = time.time()
    planner = MSTCStarPlanner(nx.grid_2d_graph(5, 10), k, R, cap, False)
    plans = planner.allocate()
    paths, weights = planner.simulate(plans)
    print(f'MSTC-STAR planning time elapsed: {time.time()-ts}')
    
    return paths, weights


def test_MSTC_STAR_CUT_OPT(prefix, R, cap, obs_graph=nx.Graph(), is_write=False, is_show=False):
    """测试带截断优化的MSTC-Star算法"""
    k = len(R)
    print(f'==== {test_MSTC_STAR_CUT_OPT.__name__} on {prefix}, k={k}, cap={cap} ====')

    ts = time.time()
    planner = MSTCStarPlanner(nx.grid_2d_graph(5, 10), k, R, cap, True)
    plans = planner.allocate()
    paths, weights = planner.simulate(plans)
    print(f'MSTC-STAR-CUT-OPT planning time elapsed: {time.time()-ts}')
    
    return paths, weights