"""
Voronoi Partitioning Algorithm for Multi-Agent Coverage Path Planning
"""

import numpy as np
import networkx as nx
from typing import List, Tuple


class VoronoiPartitioner:
    """Voronoi分区器"""
    
    def __init__(self):
        self.name = "VoronoiPartitioner"
    
    def partition(self, decgraph, robot_positions: List[int]) -> List[List[int]]:
        """
        执行Voronoi分区
        
        Args:
            decgraph: 分解图
            robot_positions: 机器人起始位置列表
            
        Returns:
            List[List[int]]: 每个机器人的区域顶点列表
        """
        
        # 获取图结构
        G = decgraph.D
        
        # 获取所有顶点
        all_vertices = list(G.nodes())
        
        # 计算每个顶点到每个机器人的距离
        regions = [[] for _ in robot_positions]
        
        for vertex in all_vertices:
            # 计算到每个机器人的距离
            distances = []
            for robot_pos in robot_positions:
                try:
                    # 使用最短路径距离
                    distance = nx.shortest_path_length(G, source=robot_pos, target=vertex, weight='weight')
                    distances.append(distance)
                except nx.NetworkXNoPath:
                    # 如果不可达，使用极大值
                    distances.append(float('inf'))
            
            # 找到最近的机器人
            if distances and min(distances) < float('inf'):
                closest_robot = distances.index(min(distances))
                regions[closest_robot].append(vertex)
        
        return regions
    
    def partition_with_weights(self, decgraph, robot_positions: List[int], weights: List[float] = None):
        """
        带权重的Voronoi分区
        
        Args:
            decgraph: 分解图
            robot_positions: 机器人起始位置列表
            weights: 权重列表
            
        Returns:
            List[List[int]]: 每个机器人的区域顶点列表
        """
        
        if weights is None:
            weights = [1.0] * len(robot_positions)
        
        G = decgraph.D
        all_vertices = list(G.nodes())
        regions = [[] for _ in robot_positions]
        
        for vertex in all_vertices:
            distances = []
            for i, robot_pos in enumerate(robot_positions):
                try:
                    distance = nx.shortest_path_length(G, source=robot_pos, target=vertex, weight='weight')
                    # 应用权重
                    weighted_distance = distance / weights[i]
                    distances.append(weighted_distance)
                except nx.NetworkXNoPath:
                    distances.append(float('inf'))
            
            if distances and min(distances) < float('inf'):
                closest_robot = distances.index(min(distances))
                regions[closest_robot].append(vertex)
        
        return regions