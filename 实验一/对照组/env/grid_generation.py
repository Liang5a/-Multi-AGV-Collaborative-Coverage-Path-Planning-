"""
节点集合到栅格地图转换模块

功能：
    1. 将节点集合（可通行节点、障碍物节点）转换为栅格地图矩阵
    2. 支持多种输入格式（节点集合、栅格矩阵）
    3. 提供数据验证功能
    4. 支持性能优化（向量化操作）

使用场景：
    - 从另一个项目导入节点集合数据
    - 将节点集合转换为 warehouse_wfi.py 需要的栅格地图格式
    - 支持终端输入、文件加载等多种数据来源
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Union


def nodes_to_matrix(free_nodes: Optional[List[Tuple[int, int]]] = None,
                   obstacle_nodes: Optional[List[Tuple[int, int]]] = None,
                   map_size: Optional[Tuple[int, int]] = None,
                   default_value: int = 0) -> np.ndarray:
    """将节点集合转换为障碍物矩阵

    Args:
        free_nodes: 可通行节点集合 [(x,y), ...] (可选)
        obstacle_nodes: 障碍物节点集合 [(x,y), ...] (可选)
        map_size: 地图尺寸 (height, width)，如果为None则自动计算
        default_value: 默认值，0=空地，1=障碍物

    Returns:
        obstacles_matrix: 2D numpy array (1=障碍, 0=空地)

    使用场景：
        场景1：只提供障碍物节点（推荐）
            matrix = nodes_to_matrix(obstacle_nodes=obstacles)

        场景2：只提供可通行节点
            matrix = nodes_to_matrix(free_nodes=free_nodes, default_value=1)

        场景3：同时提供两者（用于验证）
            matrix = nodes_to_matrix(free_nodes=free_nodes,
                                    obstacle_nodes=obstacles)
    """

    # 1. 确定地图尺寸
    if map_size is None:
        # 从节点集合中自动计算地图边界
        all_nodes = []
        if free_nodes:
            all_nodes.extend(free_nodes)
        if obstacle_nodes:
            all_nodes.extend(obstacle_nodes)

        if not all_nodes:
            raise ValueError("必须提供 free_nodes 或 obstacle_nodes 或 map_size")

        # 找出最大坐标（+1是因为索引从0开始）
        max_x = max(node[0] for node in all_nodes) + 1
        max_y = max(node[1] for node in all_nodes) + 1
        height, width = max_x, max_y
    else:
        height, width = map_size

    # 2. 创建矩阵（默认值为 default_value）
    matrix = np.full((height, width), default_value, dtype=int)

    # 3. 填充可通行节点（设为0）
    if free_nodes:
        for x, y in free_nodes:
            if 0 <= x < height and 0 <= y < width:
                matrix[x, y] = 0

    # 4. 填充障碍物节点（设为1）
    if obstacle_nodes:
        for x, y in obstacle_nodes:
            if 0 <= x < height and 0 <= y < width:
                matrix[x, y] = 1

    return matrix


def nodes_to_matrix_fast(obstacle_nodes: List[Tuple[int, int]],
                        map_size: Tuple[int, int]) -> np.ndarray:
    """快速转换（向量化版本）

    适用于大规模节点集合（>10000个节点）

    Args:
        obstacle_nodes: 障碍物节点集合 [(x,y), ...]
        map_size: 地图尺寸 (height, width)

    Returns:
        obstacles_matrix: 2D numpy array (1=障碍, 0=空地)
    """
    height, width = map_size
    matrix = np.zeros((height, width), dtype=int)

    # 向量化操作
    if obstacle_nodes:
        obstacles_array = np.array(obstacle_nodes)
        matrix[obstacles_array[:, 0], obstacles_array[:, 1]] = 1

    return matrix


def matrix_to_map_string(matrix: np.ndarray) -> str:
    """将障碍物矩阵转换为 pogema 格式的地图字符串

    Args:
        matrix: 2D numpy array (1=障碍, 0=空地)

    Returns:
        map_str: 地图字符串，'.' 表示空地，'#' 表示障碍物
    """
    lines = []
    for row in matrix:
        line = ''.join(['#' if cell else '.' for cell in row])
        lines.append(line)
    return '\n'.join(lines)


def validate_conversion(external_data: Dict[str, Union[List[Tuple[int, int]], np.ndarray]],
                      obstacles_matrix: np.ndarray) -> None:
    """验证转换正确性

    Args:
        external_data: 外部项目数据，格式：
            {
                'free_nodes': [(x,y), ...],          # 可选
                'obstacle_nodes': [(x,y), ...],      # 可选
                'agent_starts': [(x,y), ...],
                'agent_targets': [(x,y), ...]
            }
        obstacles_matrix: 转换后的障碍物矩阵

    Raises:
        AssertionError: 如果验证失败
    """
    # 1. 检查障碍物节点
    if 'obstacle_nodes' in external_data:
        for x, y in external_data['obstacle_nodes']:
            assert obstacles_matrix[x, y] == 1, \
                f"障碍物节点 ({x},{y}) 未正确标记"

    # 2. 检查可通行节点
    if 'free_nodes' in external_data:
        for x, y in external_data['free_nodes']:
            assert obstacles_matrix[x, y] == 0, \
                f"可通行节点 ({x},{y}) 被错误标记为障碍物"

    # 3. 检查起始位置不在障碍物上
    if 'agent_starts' in external_data:
        for x, y in external_data['agent_starts']:
            assert obstacles_matrix[x, y] == 0, \
                f"起始位置 ({x},{y}) 是障碍物"

    # 4. 检查目标位置不在障碍物上
    if 'agent_targets' in external_data:
        for x, y in external_data['agent_targets']:
            assert obstacles_matrix[x, y] == 0, \
                f"目标位置 ({x},{y}) 是障碍物"

    print("✓ 数据验证通过")


def convert_external_data_to_custom_data(external_data: Dict[str, Union[List[Tuple[int, int]], np.ndarray]],
                                       map_size: Optional[Tuple[int, int]] = None) -> Dict[str, Union[np.ndarray, List[Tuple[int, int]]]]:
    """将外部项目数据转换为 custom_data 格式

    Args:
        external_data: 外部项目输出，格式：
            {
                'free_nodes': [(x,y), ...],          # 可选
                'obstacle_nodes': [(x,y), ...],      # 可选
                'agent_starts': [(x,y), ...],
                'agent_targets': [(x,y), ...]
            }
        map_size: 地图尺寸 (height, width)，如果为None则自动计算

    Returns:
        custom_data: warehouse_wfi.py 需要的格式
            {
                'obstacles_matrix': np.ndarray,
                'starts': List[Tuple[int, int]],
                'targets': List[Tuple[int, int]]
            }
    """
    # 转换障碍物矩阵
    obstacles_matrix = nodes_to_matrix(
        free_nodes=external_data.get('free_nodes'),
        obstacle_nodes=external_data.get('obstacle_nodes'),
        map_size=map_size
    )

    # 构造 custom_data
    custom_data = {
        'obstacles_matrix': obstacles_matrix,
        'starts': external_data['agent_starts'],
        'targets': external_data['agent_targets']
    }

    return custom_data


def create_custom_data_from_terminal() -> Dict[str, Union[np.ndarray, List[Tuple[int, int]]]]:
    """从终端输入创建 custom_data

    Returns:
        custom_data: 包含障碍物矩阵、起始位置、目标位置的字典
    """
    print("="*70)
    print("从终端输入创建环境数据")
    print("="*70)

    # 1. 输入地图尺寸
    height = int(input("地图高度: "))
    width = int(input("地图宽度: "))
    num_agents = int(input("智能体数量: "))

    # 2. 输入起始位置
    starts = []
    for i in range(num_agents):
        x, y = map(int, input(f"智能体{i}起始位置(x y): ").split())
        starts.append((x, y))

    # 3. 输入目标位置
    targets = []
    for i in range(num_agents):
        x, y = map(int, input(f"智能体{i}目标位置(x y): ").split())
        targets.append((x, y))

    # 4. 输入障碍物
    obstacles_matrix = np.zeros((height, width), dtype=int)
    num_obstacles = int(input("障碍物数量: "))
    for i in range(num_obstacles):
        x, y = map(int, input(f"障碍物{i}位置(x y): ").split())
        obstacles_matrix[x, y] = 1

    # 5. 构造 custom_data
    custom_data = {
        'obstacles_matrix': obstacles_matrix,
        'starts': starts,
        'targets': targets
    }

    print("\n✓ 数据创建完成")
    print(f"  地图尺寸: {height}x{width}")
    print(f"  智能体数量: {num_agents}")
    print(f"  障碍物数量: {num_obstacles}")

    return custom_data


def load_custom_data_from_json(file_path: str) -> Dict[str, Union[np.ndarray, List[Tuple[int, int]]]]:
    """从JSON文件加载 custom_data

    Args:
        file_path: JSON文件路径

    Returns:
        custom_data: 包含障碍物矩阵、起始位置、目标位置的字典
    """
    import json

    with open(file_path, 'r') as f:
        data = json.load(f)

    custom_data = {
        'obstacles_matrix': np.array(data['obstacles_matrix']),
        'starts': [tuple(s) for s in data['starts']],
        'targets': [tuple(t) for t in data['targets']]
    }

    return custom_data


def save_custom_data_to_json(custom_data: Dict[str, Union[np.ndarray, List[Tuple[int, int]]]],
                           file_path: str) -> None:
    """将 custom_data 保存到JSON文件

    Args:
        custom_data: 包含障碍物矩阵、起始位置、目标位置的字典
        file_path: JSON文件路径
    """
    import json

    data = {
        'obstacles_matrix': custom_data['obstacles_matrix'].tolist(),
        'starts': [list(s) for s in custom_data['starts']],
        'targets': [list(t) for t in custom_data['targets']]
    }

    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"✓ 数据已保存到 {file_path}")


# ========== 示例和测试 ==========

def example_with_node_sets():
    """示例：使用节点集合数据"""

    # 模拟另一个项目的输出
    external_data = {
        # 可通行节点（10x10地图，除了中间一排都是空地）
        'free_nodes': [
            (i, j) for i in range(10) for j in range(10)
            if not (i == 5 and 3 <= j <= 7)  # 排除中间障碍物
        ],

        # 障碍物节点（中间一排）
        'obstacle_nodes': [
            (5, j) for j in range(3, 8)
        ],

        # 智能体起始位置
        'agent_starts': [(1, 1), (8, 8)],

        # 智能体目标位置
        'agent_targets': [(8, 1), (1, 8)]
    }

    # 转换数据
    custom_data = convert_external_data_to_custom_data(external_data)

    # 验证转换
    validate_conversion(external_data, custom_data['obstacles_matrix'])

    # 打印结果
    print("\n" + "="*70)
    print("转换结果:")
    print("="*70)
    print(f"地图尺寸: {custom_data['obstacles_matrix'].shape}")
    print(f"智能体数量: {len(custom_data['starts'])}")
    print(f"障碍物数量: {np.sum(custom_data['obstacles_matrix'])}")
    print("\n障碍物矩阵:")
    print(custom_data['obstacles_matrix'])
    print("\n地图字符串:")
    print(matrix_to_map_string(custom_data['obstacles_matrix']))
    print("="*70)


if __name__ == '__main__':
    example_with_node_sets()
