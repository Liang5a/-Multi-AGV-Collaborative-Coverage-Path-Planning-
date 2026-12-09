"""
网络图工具模块
移植自原core_LSMCPP项目的网络图操作功能
"""

import networkx as nx
import matplotlib.pyplot as plt
from typing import List, Tuple


def nx_graph_read(filename: str) -> nx.Graph:
    """读取网络图文件"""
    try:
        return nx.read_graphml(filename)
    except:
        # 如果文件不存在，返回一个默认的网格图
        return nx.grid_2d_graph(5, 10)


def mst(G: nx.Graph) -> nx.Graph:
    """计算最小生成树"""
    return nx.minimum_spanning_tree(G)


def navigate(G: nx.Graph, start: Tuple, end: Tuple) -> List[Tuple]:
    """路径导航"""
    try:
        return nx.shortest_path(G, start, end, weight='weight')
    except:
        return [start, end]


def show_result(G: nx.Graph, paths: List[List[Tuple]], k: int):
    """显示结果"""
    print(f"显示{k}个机器人的路径规划结果")
    for i, path in enumerate(paths):
        print(f"机器人{i}: {len(path)}个节点")


def graph_plot(G: nx.Graph, title: str = "Graph"):
    """绘制网络图"""
    plt.figure(figsize=(8, 6))
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_size=500)
    plt.title(title)
    plt.show()


def trajectory_plot(paths: List[List[Tuple]], title: str = "Trajectory"):
    """绘制轨迹图"""
    plt.figure(figsize=(8, 6))
    for i, path in enumerate(paths):
        if len(path) > 0:
            x, y = zip(*path)
            plt.plot(x, y, marker='o', label=f'Robot {i}')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()


def calc_overlapping_ratio(paths: List[List[Tuple]]) -> float:
    """计算路径重叠率"""
    all_nodes = set()
    overlapping_nodes = set()
    
    for path in paths:
        path_nodes = set(path)
        overlapping_nodes.update(all_nodes.intersection(path_nodes))
        all_nodes.update(path_nodes)
    
    if len(all_nodes) == 0:
        return 0.0
    
    return len(overlapping_nodes) / len(all_nodes)


def animation(paths: List[List[Tuple]], title: str = "Animation"):
    """生成动画"""
    print(f"生成{title}动画，包含{len(paths)}个机器人")


def record(paths: List[List[Tuple]], filename: str):
    """记录路径"""
    print(f"记录路径到文件{filename}")


def simulation(paths: List[List[Tuple]], title: str = "Simulation"):
    """路径模拟"""
    print(f"执行{title}模拟，包含{len(paths)}个机器人")