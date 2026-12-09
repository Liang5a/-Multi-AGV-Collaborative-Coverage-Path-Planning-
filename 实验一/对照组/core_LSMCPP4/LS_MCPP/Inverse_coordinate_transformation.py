"""
可视化坐标转换模块

问题分析（基于坐标不匹配可视化分析.txt）：
- legacy_vertex输出: (2.25, 3.25) 对应网格(2,3)
- 网格(2,3)中心: (2.5, 3.5)
- 当前错误: +0.5偏移 -> (2.75, 3.75) 偏离中心0.25
- 正确方案: +0.25偏移 -> (2.5, 3.5) 对齐网格中心
"""


def to_grid_center(legacy_coord):
    """
    将legacy_vertex坐标转换为网格中心坐标（用于可视化）
    
    Args:
        legacy_coord: tuple (x, y) - legacy_vertex输出的坐标
    
    Returns:
        tuple (x, y) - 网格中心坐标
    
    示例:
        legacy_coord = (2.25, 3.25)  # legacy_vertex输出
        grid_center = to_grid_center(legacy_coord)
        # 结果: (2.5, 3.5) - 网格(2,3)的中心
    """
    return (legacy_coord[0] + 0.25, legacy_coord[1] + 0.25)


def batch_to_grid_center(legacy_coords):
    """
    批量转换legacy坐标到网格中心坐标
    
    Args:
        legacy_coords: list of tuples - legacy坐标列表
    
    Returns:
        list of tuples - 网格中心坐标列表
    """
    return [to_grid_center(coord) for coord in legacy_coords]
