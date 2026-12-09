"""
env_obstacle_detection.py

环境障碍物检测模块 - 检测智能体周围的障碍物

功能：检测智能体当前位置周围（上下左右及对角线）是否存在障碍物

使用示例：
    result = detect_obstacles_around_agent(
        current_position=(2, 2),
        detection_scope=[(1,2), (2,1), (2,2), (2,3), (3,2)],
        practical_and_feasible_path=[(1,2), (2,3), (3,2)]
    )
"""

from typing import List, Tuple, Set, Optional, Union
import math


def detect_obstacles_around_agent(
    current_position: Tuple[int, int],
    detection_scope: List[Tuple[int, int]],
    practical_and_feasible_path: Set[Tuple[int, int]]
) -> Union[
    Tuple[bool, Tuple[int, int], None, None],
    Tuple[bool, Tuple[int, int], List[Tuple[int, int]], Tuple[int, int]]
]:
    """
    检测智能体周围的障碍物
    
    Args:
        current_position: 智能体当前坐标 (x, y)
        detection_scope: 检测范围（路径节点坐标列表，有序）
                        注意：这是注入障碍物函数调用之前的坐标
                        特别注明：这是一个有序列表，包含一系列路径节点
        practical_and_feasible_path: 实际可行路径坐标集合
                                    注意：这是注入障碍物函数调用之后的可通行路径
    
    Returns:
        情况1 - 未检测到障碍物:
            (False, current_position, None, None)
        情况2 - 检测到障碍物:
            (True, current_position, latest_detection_obstacle_scope, goal_position)
            
        其中：
        - obstacle_detected: 是否检测到障碍物 (bool)
        - current_position: 当前位置坐标
        - latest_detection_obstacle_scope: 检测到的障碍物坐标列表或None
        - goal_position: 目标位置（仅在检测到障碍物时返回）
    
    检测逻辑：
        1. 扫描范围 scan_scope = 当前位置的上下左右及对角线8个方格
           例如：当前位置(2,2) -> 扫描范围[(2,1), (2,3), (1,2), (3,2), (1,1), (1,3), (3,1), (3,3)]
        2. 计算交集：scan_scope ∩ detection_scope
        3. 检测标准：交集中的点是否不在 practical_and_feasible_path 中
        4. 如果intersection中所有点都在practical_and_feasible_path中：
           返回 (False, current_position, None, None)
        5. 如果intersection中有点不在practical_and_feasible_path中：
           - 计算goal_position：detection_scope中current_position之后的首个
             与latest_detection_obstacle_scope欧式距离>0的坐标节点
           - 返回 (True, current_position, 障碍物坐标列表, goal_position)
    """
    x, y = current_position
    
    # 生成扫描范围：当前位置的上下左右及对角线
    scan_scope = [
        (x, y - 1),      # 左
        (x, y + 1),      # 右
        (x - 1, y),      # 上
        (x + 1, y),      # 下
        (x - 1, y - 1),  # 左上
        (x - 1, y + 1),  # 右上
        (x + 1, y - 1),  # 左下
        (x + 1, y + 1)   # 右下
    ]
    
    # 计算 scan_scope 与 detection_scope 的交集
    detection_scope_set = set(detection_scope)
    intersection = set(scan_scope) & detection_scope_set
    
    # 检测障碍物：交集中不在 practical_and_feasible_path 中的点
    latest_detection_obstacle_scope = [
        pos for pos in intersection 
        if pos not in practical_and_feasible_path
    ]
    
    # 根据检测结果返回
    if latest_detection_obstacle_scope:
        # 有障碍物，需要计算goal_position
        obstacle_detected = True
        
        # 找到current_position在detection_scope中的位置
        try:
            current_index = detection_scope.index(current_position)
        except ValueError:
            # 如果current_position不在detection_scope中，从头开始搜索
            print("错误！current_position不在detection_scope中，从头开始搜索")
            current_index = -1
        
        # 在detection_scope中搜索current_position之后的节点
        goal_position = None
        for i in range(current_index + 1, len(detection_scope)):
            candidate = detection_scope[i]
            # 计算与所有障碍物的欧式距离
            min_distance = float('inf')
            for obstacle in latest_detection_obstacle_scope:
                distance = math.sqrt(
                    (candidate[0] - obstacle[0]) ** 2 + 
                    (candidate[1] - obstacle[1]) ** 2
                )
                min_distance = min(min_distance, distance)
            
            # 如果与所有障碍物的最小距离 > 0，则为目标位置
            if min_distance > 0:
                goal_position = candidate
                break
        
        # 如果没有找到合适的goal_position，使用detection_scope的最后一个点
        if goal_position is None and len(detection_scope) > 0:
            print("警告！错误！没有找到合适的goal_position，使用detection_scope的最后一个点")
            goal_position = detection_scope[-1]
        
        return obstacle_detected, current_position, latest_detection_obstacle_scope, goal_position
    else:
        # 无障碍物
        obstacle_detected = False
        return obstacle_detected, current_position, None, None
