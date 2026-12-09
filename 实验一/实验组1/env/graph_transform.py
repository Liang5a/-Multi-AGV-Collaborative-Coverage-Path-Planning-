#!/usr/bin/env python3
"""
地图格式转换工具
将core_LSMCPP4格式的地图文件(.map和.mcpp)转换为core_dynamic_project格式的.yaml文件

=== 坐标转换系统详细说明 ===

1. 坐标系统对比：
   core_LSMCPP4:                    core_dynamic_project:
   - 使用复杂的三层图结构           - 使用简单的网格坐标系
   - T图 → D图 → G图的转换         - 直接的(row, col)网格索引
   - 需要legacy_vertex转换函数      - 无需复杂的坐标数学变换
   - 坐标恢复需要"乘以2"           - 坐标位置直接对应

2. 本文件的转换特点：
   - 这里的"坐标转换"实际上是"格式转换"
   - 不涉及坐标位置的数学变换
   - 只进行字符映射：'@' → '#', '.' → '.'
   - 网格位置(i,j)在转换前后完全一致

3. 坐标系统保持不变：
   输入(.map):  网格(i,j) + '@'字符 → 障碍物在位置(i,j)
   输出(.yaml): 网格(i,j) + '#'字符 → 障碍物在位置(i,j)
   
   坐标原点：(0,0)位于左上角
   X轴方向：向右递增（列索引）
   Y轴方向：向下递增（行索引）

4. 与core_LSMCPP4坐标转换的区别：
   - core_LSMCPP4需要复杂的legacy_vertex()函数进行坐标数学变换
   - 本文件只需要简单的字符替换，无坐标位置变化
   - core_LSMCPP4需要"乘以2恢复"来保持可视化比例
   - 本文件输出的坐标直接用于dynamic_project环境

格式分析：

1. core_dynamic_project/env/mazes-maps.yaml 格式：
   - 每个地图以键值对形式存储，键为地图名称
   - 地图数据使用YAML的多行字符串格式(|-)存储
   - 地图数据包含网格字符：'.'表示可通行，'#'表示障碍物
   - 不包含显式的宽度和高度信息，通过行数和每行字符数推断

2. core_LSMCPP4/benchmark/gridmaps/farm4.map 格式：
   - 包含显式的类型、高度、宽度信息
   - 使用'type octile'声明地图类型
   - 使用'height'和'width'声明尺寸
   - 地图数据以'@'表示障碍物，'.'表示可通行区域

3. core_LSMCPP4/benchmark/instances/farm4.mcpp 格式：
   - 包含地图名称、根节点、权重配置等信息
   - 使用YAML格式存储任务配置
   - 包含road_areas等特殊区域配置

转换规则：
1. 将'.map'文件中的'@'转换为'.yaml'中的'#'（障碍物）
2. 将'.map'文件中的'.'转换为'.yaml'中的'.'（可通行）
3. 根据.mcpp文件中的配置添加相应的任务信息
"""

import yaml
import re
from pathlib import Path


def parse_map_file(map_file_path):
    """解析.map地图文件
    
    坐标系统说明：
    - .map文件使用标准网格坐标系统
    - 坐标原点(0,0)位于左上角
    - X轴向右递增，Y轴向下递增
    - 每个字符代表一个网格单元：'@'=障碍物，'.'=可通行
    
    文件格式：
    type octile
    height 32
    width 32
    map
    @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
    @..............................@
    @..............................@
    ...
    """
    with open(map_file_path, 'r') as f:
        lines = f.readlines()
    
    # 解析头部信息 - 提取地图的基本属性
    map_type = None    # 地图类型（通常为'octile'）
    height = None      # 地图高度（行数）
    width = None       # 地图宽度（列数）
    map_data_start = 0 # 地图数据开始的行号
    
    # 逐行解析头部信息
    for i, line in enumerate(lines):
        line = line.strip()
        if line.startswith('type'):
            map_type = line.split()[1]  # 提取地图类型
        elif line.startswith('height'):
            height = int(line.split()[1])  # 提取地图高度
        elif line.startswith('width'):
            width = int(line.split()[1])   # 提取地图宽度
        elif line == 'map':
            map_data_start = i + 1  # 标记地图数据开始位置
            break
    
    # 提取地图数据 - 每行代表地图的一行网格
    map_data_lines = []
    for i in range(map_data_start, len(lines)):
        line = lines[i].strip()
        # 跳过空行和注释行，保留有效的地图数据
        if line and not line.startswith('#'):
            map_data_lines.append(line)
    
    # 坐标系统验证 - 确保地图数据与声明的尺寸一致
    if height and len(map_data_lines) != height:
        print(f"警告: 实际高度({len(map_data_lines)})与声明高度({height})不符")
    
    if width and any(len(line) != width for line in map_data_lines):
        print(f"警告: 某些行宽度与声明宽度({width})不符")
    
    return {
        'type': map_type,
        'height': height or len(map_data_lines),  # 使用实际高度作为备选
        'width': width or (len(map_data_lines[0]) if map_data_lines else 0),  # 使用实际宽度作为备选
        'map_data': map_data_lines  # 原始地图数据，每个元素是一行字符串
    }


def parse_mcpp_file(mcpp_file_path):
    """解析.mcpp配置文件"""
    with open(mcpp_file_path, 'r') as f:
        content = f.read()
    
    # 简单的YAML解析（由于文件较小，直接使用yaml库）
    try:
        config = yaml.safe_load(content)
        return config
    except yaml.YAMLError as e:
        print(f"解析.mcpp文件时出错: {e}")
        # 手动解析简单格式
        config = {}
        for line in content.split('\n'):
            line = line.strip()
            if line and ':' in line:
                key, value = line.split(':', 1)
                key = key.strip()
                value = value.strip()
                
                # 处理列表值
                if value.startswith('[['):
                    # 解析嵌套列表
                    value = eval(value)
                elif value.startswith('['):
                    # 解析简单列表
                    value = eval(value)
                elif value.lower() in ['true', 'false']:
                    value = value.lower() == 'true'
                elif value.isdigit():
                    value = int(value)
                elif value.replace('.', '').isdigit():
                    value = float(value)
                
                config[key] = value
        return config


def convert_map_data(map_data_lines):
    """将.map格式的地图数据转换为.yaml格式
    
    坐标转换逻辑：
    1. 字符映射转换（非坐标位置转换）：
       - '@' (LSMCPP4障碍物) → '#' (dynamic_project障碍物)
       - '.' (可通行区域) → '.' (保持不变)
    
    2. 坐标系统保持不变：
       - 输入：网格坐标系 (row, col)，原点在左上角
       - 输出：相同的网格坐标系 (row, col)，原点在左上角
       - 每个字符的位置(i,j)在转换前后保持一致
    
    注意：这里只是字符替换，不涉及坐标位置的数学变换
    """
    converted_lines = []
    
    # 逐行处理地图数据
    for line in map_data_lines:
        # 字符映射转换：将LSMCPP4格式的障碍物标记转换为dynamic_project格式
        # '@' → '#': 障碍物字符转换
        # '.': 可通行区域保持不变
        converted_line = line.replace('@', '#')
        converted_lines.append(converted_line)
    
    return converted_lines


def create_yaml_content(map_name, map_data_lines, mcpp_config=None):
    """创建YAML格式的地图配置
    
    坐标系统输出格式：
    - 输出为YAML多行字符串格式
    - 保持原始的网格坐标系统：(row, col)，原点在左上角
    - 每行字符串代表地图的一行，字符位置对应网格坐标
    
    YAML格式示例：
    farm4: |-
      ############################
      #..........................#
      #..........................#
      ############################
    """
    
    # 执行字符映射转换（'@' → '#'）
    converted_data = convert_map_data(map_data_lines)
    
    # 构建YAML内容字典
    yaml_content = {}
    
    # 将转换后的地图数据合并为单个多行字符串
    # 坐标对应关系：字符串中第i行第j个字符 → 网格坐标(i, j)
    map_data_str = '\n'.join(converted_data)
    yaml_content[map_name] = map_data_str
    
    # 不再添加任务信息（根据需求移除）
    
    return yaml_content


def convert_to_yaml(map_file_path, mcpp_file_path, output_file_path):
    """主转换函数 - 完整的坐标系统转换流程
    
    转换流程说明：
    1. 输入：LSMCPP4格式 (.map + .mcpp)
       - 坐标系：网格坐标(row, col)，原点左上角
       - 障碍物：'@'字符
       - 可通行：'.'字符
    
    2. 输出：dynamic_project格式 (.yaml)
       - 坐标系：相同的网格坐标(row, col)，原点左上角
       - 障碍物：'#'字符
       - 可通行：'.'字符
    
    3. 坐标转换特点：
       - 只进行字符映射，不改变坐标位置
       - 网格(i,j)在转换前后位置完全一致
       - 地图尺寸保持不变
    """
    
    # 第一步：解析输入文件，提取原始坐标数据
    print(f"正在解析地图文件: {map_file_path}")
    map_info = parse_map_file(map_file_path)  # 获取网格数据和尺寸信息
    
    print(f"正在解析配置文件: {mcpp_file_path}")
    mcpp_config = parse_mcpp_file(mcpp_file_path)  # 获取地图配置信息
    
    # 第二步：确定输出地图名称
    map_name = mcpp_config.get('map', Path(map_file_path).stem)
    
    # 第三步：执行坐标系统转换（字符映射）
    yaml_content = create_yaml_content(map_name, map_info['map_data'], mcpp_config)
    
    # 第四步：写入转换后的YAML格式文件
    with open(output_file_path, 'w', encoding='utf-8') as f:
        # 手动写入多行字符串格式，保持坐标对应关系
        for key, value in yaml_content.items():
            if isinstance(value, str) and '\n' in value:
                # YAML多行字符串格式：每行对应原始地图的一行
                f.write(f"{key}: |-\n")
                for line in value.split('\n'):
                    f.write(f"  {line}\n")  # 保持行内字符顺序，维持列坐标对应
            else:
                # 普通键值对
                f.write(f"{key}: {value}\n")
        
    # 输出转换结果信息
    print(f"转换完成! 输出文件: {output_file_path}")
    print(f"地图尺寸: {map_info['width']}x{map_info['height']} (坐标范围: 0-{map_info['width']-1} x 0-{map_info['height']-1})")
    print(f"地图名称: {map_name}")
    print(f"坐标系统: 网格坐标，原点(0,0)位于左上角，X轴向右，Y轴向下")
    
    return yaml_content


def main():
    """主函数 - 转换farm4地图"""
    import sys

    # 当前脚本所在目录
    base_dir = Path(__file__).parent

    # 向上查找包含 core_LSMCPP4 的工作区根目录（兼容不同调用路径）
    workspace_root = base_dir
    while (workspace_root / 'core_LSMCPP4').exists() is False and workspace_root != workspace_root.parent:
        workspace_root = workspace_root.parent

    # 如果未找到，则退回到当前工作目录
    if not (workspace_root / 'core_LSMCPP4').exists():
        workspace_root = Path.cwd()

    # 将 workspace 根目录加入 sys.path，方便后续按需导入工作区内模块
    sys.path.insert(0, str(workspace_root))

    # 使用找到的 workspace_root 定位源地图与配置文件；输出仍写入本脚本所在的 env 目录
    map_file_path = workspace_root / "core_LSMCPP4" / "benchmark" / "gridmaps" / "farm4.map"
    mcpp_file_path = workspace_root / "core_LSMCPP4" / "benchmark" / "instances" / "farm4.mcpp"
    output_file_path = base_dir / "farm4_converted.yaml"

    print(f"workspace_root: {workspace_root}")
    print(f"尝试读取地图文件: {map_file_path}")
    print(f"尝试读取配置文件: {mcpp_file_path}")

    # 检查文件是否存在
    if not map_file_path.exists():
        print(f"错误: 地图文件不存在 - {map_file_path}")
        return

    if not mcpp_file_path.exists():
        print(f"错误: 配置文件不存在 - {mcpp_file_path}")
        return

    # 执行转换
    try:
        convert_to_yaml(map_file_path, mcpp_file_path, output_file_path)
    except Exception as e:
        print(f"转换过程中出错: {e}")


if __name__ == "__main__":
    main()