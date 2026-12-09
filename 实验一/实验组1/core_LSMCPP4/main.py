"""
core_LSMCPP4 项目主程序 - 重构版本
使用统一的模块配置系统，解决导入问题
测试完整的多覆盖路径规划系统
"""

import networkx as nx
import numpy as np
import sys
import os

# 添加模块路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 使用新的模块配置系统
from config import module_config, import_module

# 导入核心模块
shared_modules = import_module("shared")
MCPP = shared_modules.get("MCPP")
Solution = shared_modules.get("Solution")

# 导入算法模块
algo_modules = import_module("algorithms")
DecGraph = algo_modules.get("DecGraph")
LocalSearchMCPP = algo_modules.get("LocalSearchMCPP")
ExtSTCPlanner = algo_modules.get("ExtSTCPlanner")

# 导入分区算法
partitioning_modules = import_module("partitioning")
VoronoiPartitioner = partitioning_modules.get("VoronoiPartitioner")
MFCPartitioner = partitioning_modules.get("MFCPartitioner")


def create_test_mcpp():
    """创建测试用的MCPP实例"""
    # 创建一个简单的网格图
    G = nx.grid_2d_graph(4, 4)
    
    # 添加权重
    for u, v in G.edges():
        G[u][v]['weight'] = 1.0
    
    # 添加位置信息
    for node in G.nodes():
        G.nodes[node]['pos'] = (node[0], node[1])
    
    # 设置起点
    R = [(0, 0), (3, 3)]
    
    # 创建MCPP实例
    mcpp = MCPP(G, R, "test_grid", 4, 4, [], False, False)
    
    return mcpp


def create_initial_solution(mcpp):
    """创建初始解决方案"""
    # 为每个路径创建简单的初始路径
    Pi = []
    costs = []
    
    for i, start in enumerate(mcpp.R):
        # 使用STC规划器创建路径
        decgraph = DecGraph(mcpp._G_legacy)
        
        # 添加一些顶点到分解图
        available_nodes = list(mcpp._G_legacy.nodes())[:6]
        decgraph.add_pairing_verts(mcpp._G_legacy, available_nodes)
        
        # 规划路径
        path = ExtSTCPlanner.plan(start, decgraph)
        
        Pi.append(path)
        
        # 计算路径成本
        cost = Solution.path_cost(mcpp._G_legacy, path)
        costs.append(cost)
    
    costs_array = np.array(costs)
    return Solution(Pi, costs_array)


def test_decgraph():
    """测试分解图功能"""
    print("=== 测试分解图功能 ===")
    
    # 创建一个简单的图
    G = nx.Graph()
    G.add_nodes_from([(0, 0), (1, 0), (0, 1), (1, 1)])
    G.add_edges_from([((0, 0), (1, 0)), ((0, 0), (0, 1)), ((1, 0), (1, 1)), ((0, 1), (1, 1))])
    
    # 创建分解图
    decgraph = DecGraph(G)
    
    # 测试添加顶点
    vertices_to_add = [(0, 0), (1, 0)]
    decgraph.add_pairing_verts(G, vertices_to_add)
    
    print(f"分解图顶点: {list(decgraph.V)}")
    print(f"分解图边: {list(decgraph.E)}")
    
    # 测试删除顶点
    vertices_to_remove = [(1, 0)]
    result = decgraph.del_pairing_verts(G, vertices_to_remove)
    
    print(f"删除顶点结果: {result}")
    print(f"删除后顶点: {list(decgraph.V)}")
    
    print("分解图测试完成!\n")


def test_stc_planner():
    """测试STC规划器"""
    print("=== 测试STC规划器 ===")
    
    # 创建一个简单的图
    G = nx.Graph()
    G.add_nodes_from([(0, 0), (1, 0), (0, 1), (1, 1)])
    G.add_edges_from([((0, 0), (1, 0)), ((0, 0), (0, 1)), ((1, 0), (1, 1)), ((0, 1), (1, 1))])
    
    # 创建分解图
    decgraph = DecGraph(G)
    decgraph.add_pairing_verts(G, list(G.nodes()))
    
    # 测试路径规划
    start = (0, 0)
    path = ExtSTCPlanner.plan(start, decgraph)
    
    print(f"起点: {start}")
    print(f"规划路径: {path}")
    
    # 测试Kruskal算法
    tree = ExtSTCPlanner.modified_kruskal(G)
    print(f"生成树边数: {tree.number_of_edges()}")
    
    print("STC规划器测试完成!\n")


def test_local_search():
    """测试局部搜索算法"""
    print("=== 测试局部搜索算法 ===")
    
    # 创建测试实例
    mcpp = create_test_mcpp()
    sol = create_initial_solution(mcpp)
    
    print(f"初始解决方案:")
    print(f"  路径数量: {len(sol.Pi)}")
    print(f"  总成本: {sol.sum_costs:.2f}")
    print(f"  最大时间: {sol.tau:.2f}")
    
    # 创建局部搜索实例
    ls = LocalSearchMCPP(
        mcpp=mcpp,
        sol=sol,
        prio_type=PrioType.CompositeHeur,
        pool_type=PoolType.Normal,
        verbose=True
    )
    
    # 运行少量迭代进行测试
    print("\n运行局部搜索 (5次迭代)...")
    sol_opt, runtime = ls.run(M=5, S=2, alpha=0.95, gamma=0.01, seed=42)
    
    print(f"\n优化后解决方案:")
    print(f"  运行时间: {runtime:.3f}秒")
    print(f"  总成本: {sol_opt.sum_costs:.2f}")
    print(f"  最大时间: {sol_opt.tau:.2f}")
    
    print("局部搜索测试完成!\n")


def main():
    """主测试函数"""
    print("=" * 60)
    print("core_LSMCPP4 项目测试")
    print("=" * 60)
    
    try:
        # 测试分解图
        test_decgraph()
        
        # 测试STC规划器
        test_stc_planner()
        
        # 测试局部搜索
        test_local_search()
        
        print("=" * 60)
        print("所有测试完成! 系统功能正常。")
        print("=" * 60)
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()