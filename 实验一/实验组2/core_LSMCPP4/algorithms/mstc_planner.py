"""
MSTC规划器 - 完整移植自core_LSMCPP/MSTC_Star/mcpp/mstc_planner.py
多智能体STC路径规划器，支持多机器人协同全覆盖路径规划
"""

import time
import math
import networkx as nx

from .stc_planner import ExtSTCPlanner


class MSTCPlanner(ExtSTCPlanner):
    """多智能体STC路径规划器"""
    
    def __init__(self, G: nx.Graph, k, R, cap, is_backtracking_opt=False):
        """
        初始化MSTC规划器
        
        Args:
            G: 输入图
            k: 机器人数量
            R: 机器人起始位置列表
            cap: 机器人容量
            is_backtracking_opt: 是否启用回溯优化
        """
        self.G = G
        self.k = k
        self.R = R
        self.capacity = cap

        # 生成分解图
        self.H = self.generate_decomposed_graph(self.G, self.R)
        # 生成覆盖轨迹
        self.rho = self.generate_cover_trajectory(R[0], self.mst(G))

        self.is_backtracking_opt = is_backtracking_opt

    def allocate(self):
        """
        为每个机器人分配路径
        每个机器人沿着STC路径移动，直到到达下一个机器人的起始位置
        
        Returns:
            机器人路径字典
        """
        res = {}
        start_pos = {r: self.__get_subnode_coords__(r, 'NW') for r in self.R}

        # 最后一个点与第一个点相同，所以在[0, -1)范围内查找
        p_idx = {pos: self.rho.index(pos, 0, -1) for pos in start_pos.values()}
        num_of_pts = len(self.rho) - 1

        # 按STC路径中的索引排序起始位置，实现无缝连接
        sorted_s_pos = sorted(start_pos.items(), key=lambda x: p_idx[x[1]])

        h = -1
        for idx, val in enumerate(sorted_s_pos):
            trajectory = []
            r, s_pos = val
            _, t_pos = sorted_s_pos[(idx+1) % self.k]

            cur_pos_idx = p_idx[s_pos]
            tar_pos_idx = (p_idx[t_pos]) % num_of_pts
            while cur_pos_idx != tar_pos_idx:
                trajectory.append(self.rho[cur_pos_idx])
                cur_pos_idx = (cur_pos_idx + 1) % num_of_pts
            res[r] = trajectory

            if len(trajectory) > num_of_pts / 2:
                h = idx

        if self.is_backtracking_opt and h != -1:
            return self.__backtracking_opt(h, res)

        return res

    def simulate(self):
        """模拟路径执行"""
        plans = self.allocate()
        paths, weights = [[] for _ in range(self.k)], [0] * self.k
        for idx, val in enumerate(plans.items()):
            depot, serv_pts = val
            path, weight = self.__sim(depot, serv_pts)
            paths[idx], weights[idx] = path, weight

        for idx in range(len(plans)):
            print(f'#{idx} Total Weights: {weights[idx]}')
        print(f'---\nFinal Max Weights: {max(weights)}')

        return paths, weights

    def __sim(self, depot, serv_pts):
        """单个机器人路径模拟"""
        path = []
        depot_small = self.__get_subnode_coords__(depot, "SE")
        path.extend([depot] + self.navigate(self.H, depot_small, serv_pts[0]))
        L, num_of_served = len(serv_pts), 1

        for i in range(L-1):
            if num_of_served == self.capacity:
                num_of_served = 0
                beta = self.navigate(self.H, path[-1], depot_small)
                alpha = self.navigate(self.H, depot_small, serv_pts[i])
                path.extend(beta[1:-1] + [depot] + alpha)

            l1 = abs(serv_pts[i+1][0] - serv_pts[i][0]) + \
                abs(serv_pts[i+1][1] - serv_pts[i][1])

            if l1 != 0.5:
                gamma = self.navigate(self.H, serv_pts[i], serv_pts[i+1])
                path.extend(gamma[1:-1])

            path.append(serv_pts[i+1])
            num_of_served += 1

        if path[-1] != depot:
            path.extend(self.navigate(self.H, path[-1], depot_small)[1:] + [depot])

        return path, self.__get_travel_weights__(path)

    def __backtracking_opt(self, h, sec):
        """回溯优化"""
        i = (h + 1) % self.k
        j = (i + 1) % self.k
        f = (j + 1) % self.k

        s_list = list(sec.items())
        st_h, sec_h = s_list[h]
        st_i, sec_i = s_list[i]
        st_j, sec_j = s_list[j]
        st_f, sec_f = s_list[f]

        sec_h_sep = math.ceil((len(sec_h) - len(sec_i)) / 2)
        sec_i_sep = math.ceil(len(sec_i) / 2)
        sec_j_sep = math.ceil(len(sec_j) / 2)
        if len(sec_i) < len(sec_j):
            sec[st_h] = sec_h[:sec_h_sep]
            sec[st_i] = sec_i[:sec_i_sep] + sec_h[sec_h_sep:][::-1]
            sec[st_j] = sec_j + sec_i[sec_i_sep:][::-1]
        elif h == f:
            sec[st_h] = sec_h[:sec_h_sep] + sec_j[sec_j_sep:][::-1]
            sec[st_i] = sec_h[sec_h_sep:][::-1]
            sec[st_j] = sec_j[:sec_j_sep] + sec_i[::-1]
        else:
            sec[st_h] = sec_h[:sec_h_sep]
            sec[st_i] = sec_h[sec_h_sep:][::-1]
            sec[st_j] = sec_j[:sec_j_sep] + sec_i[::-1]
            sec[st_f] = sec_f + sec_j[sec_j_sep:][::-1]

        return sec

    def mst(self, G):
        """最小生成树"""
        return nx.minimum_spanning_tree(G)

    def __get_subnode_coords__(self, node, direction):
        """获取子节点坐标"""
        x, y = node
        if direction == "NW":
            return (x - 0.25, y + 0.25)
        elif direction == "NE":
            return (x + 0.25, y + 0.25)
        elif direction == "SW":
            return (x - 0.25, y - 0.25)
        elif direction == "SE":
            return (x + 0.25, y - 0.25)
        return node

    def navigate(self, graph, start, end):
        """路径导航"""
        try:
            return nx.shortest_path(graph, start, end, weight='weight')
        except:
            return [start, end]

    def __get_travel_weights__(self, path):
        """计算路径权重"""
        if len(path) < 2:
            return 0
        
        total_weight = 0
        for i in range(len(path)-1):
            try:
                total_weight += self.H[path[i]][path[i+1]]['weight']
            except:
                # 使用欧几里得距离作为默认权重
                dx = path[i+1][0] - path[i][0]
                dy = path[i+1][1] - path[i][1]
                total_weight += (dx**2 + dy**2)**0.5
        
        return total_weight


def test_MSTC(prefix, R, cap, obs_graph=nx.Graph(), is_write=False, is_show=False):
    """测试MSTC算法"""
    k = len(R)
    print(f'==== {test_MSTC.__name__} on {prefix}, k={k}, cap={cap} ====')

    ts = time.time()
    planner = MSTCPlanner(nx.grid_2d_graph(5, 10), k, R, cap)
    paths, weights = planner.simulate()
    print(f'MSTC planning time elapsed: {time.time()-ts}')
    
    return paths, weights


def test_MSTC_BT_OPT(prefix, R, cap, obs_graph=nx.Graph(), is_write=False, is_show=False):
    """测试带回溯优化的MSTC算法"""
    k = len(R)
    print(f'==== {test_MSTC_BT_OPT.__name__} on {prefix}, k={k}, cap={cap} ====')

    ts = time.time()
    planner = MSTCPlanner(nx.grid_2d_graph(5, 10), k, R, cap, True)
    paths, weights = planner.simulate()
    print(f'MSTC planning time elapsed: {time.time()-ts}')
    
    return paths, weights