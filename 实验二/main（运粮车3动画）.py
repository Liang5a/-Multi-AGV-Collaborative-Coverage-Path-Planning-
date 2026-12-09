#!/usr/bin/env python3
"""
main（运粮车3动画）.py - 运粮车3动画生成

动画描述：
1. 地图初始全部为黑色（障碍物）
2. 收割机3（橙色圆点）每0.2s走一步，走完后格子变白色
3. 走10步后，收割机3停在原地
4. 触发运粮车3（橙色方块）的第一次运动，地图切换为map1.txt
5. 运粮车完成第1次对接路径后，收割机3继续走10步
6. 依次类推
"""

import os
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
from datetime import datetime

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 基础路径
current_dir = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(current_dir, 'results(运粮车0动画演示 farm)')
map_harvester_dir = os.path.join(current_dir, 'map_harvester33')
output_dir = os.path.join(current_dir, '运粮车3动画')

# 创建输出目录
os.makedirs(output_dir, exist_ok=True)


def parse_time_position_table(filepath):
    """解析time_position_table.txt，提取收割机3的路径"""
    positions = []
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        # 跳过表头
        for line in lines[2:]:
            parts = line.strip().split('|')
            if len(parts) >= 5:
                # 提取智能体3的位置
                pos_str = parts[4].strip()
                match = re.match(r'\((\d+\.\d+),(\d+\.\d+)\)', pos_str)
                if match:
                    x = float(match.group(1))
                    y = float(match.group(2))
                    positions.append((x, y))
    return positions


def parse_harvester_sequence(filepath):
    """解析harverster_seque3.txt，提取所有对接路径"""
    sequences = []
    current_sequence = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    for line in lines:
        line = line.strip()
        if line.startswith('第') and '次对接路径:' in line:
            if current_sequence:
                sequences.append(current_sequence)
                current_sequence = []
        elif line.startswith('步骤'):
            # 提取坐标
            match = re.search(r'\((\d+\.\d+),\s*(\d+\.\d+)\)', line)
            if match:
                x = float(match.group(1))
                y = float(match.group(2))
                current_sequence.append((x, y))
    
    # 添加最后一个序列
    if current_sequence:
        sequences.append(current_sequence)
    
    return sequences


def load_map_file(filepath):
    """加载地图文件，返回二维数组"""
    grid = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            row = list(line.strip())
            if row:
                grid.append(row)
    return np.array(grid)


def create_animation():
    """创建运粮车3动画"""
    print("🎬 开始生成运粮车3动画...")
    
    # 读取数据
    time_table_path = os.path.join(results_dir, 'simulation', 'time_position_table.txt')
    harvester_seq_path = os.path.join(results_dir, 'harverster_seque3.txt')
    
    harvester_positions = parse_time_position_table(time_table_path)
    grain_cart_sequences = parse_harvester_sequence(harvester_seq_path)
    
    print(f"📊 收割机3路径点数: {len(harvester_positions)}")
    print(f"📊 运粮车对接次数: {len(grain_cart_sequences)}")
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 40)
    ax.set_aspect('equal')
    # 不需要invert_yaxis，因为extent已经设置为[0, 40, 40, 0]
    ax.set_title('运粮车3动画 - 收割机与运粮车协同作业', fontsize=14, fontweight='bold')
    
    # 初始化地图（全部为黑色）
    map_size = 40
    # 创建背景网格 - 使用1表示黑色，确保初始显示为全黑
    background = np.ones((map_size, map_size))
    im = ax.imshow(background, cmap='gray_r', vmin=0, vmax=1, 
                   extent=[0, 40, 40, 0], alpha=0.3)
    
    # 绘制网格线，使整数坐标正对网格线
    for i in range(map_size + 1):
        ax.axhline(y=i, color='gray', linewidth=0.5, alpha=0.3)
        ax.axvline(x=i, color='gray', linewidth=0.5, alpha=0.3)
    
    # 初始化收割机位置（橙色圆点）
    harvester_dot, = ax.plot([], [], 'yo', markersize=12, label='收割机3', zorder=5)
    
    # 初始化运粮车位置（橙色方块）
    grain_cart_rect = Rectangle((0, 0), 1, 1, facecolor='orange', edgecolor='darkorange', 
                                 linewidth=2, alpha=0.8, zorder=6)
    ax.add_patch(grain_cart_rect)
    grain_cart_rect.set_visible(False)
    
    # 存储已访问的格子（用于显示白色路径）
    visited_cells = set()
    visited_patches = []
    
    # 状态文本
    status_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, fontsize=12,
                          verticalalignment='top', bbox=dict(boxstyle='round', 
                          facecolor='wheat', alpha=0.8))
    
    # 构建动画帧序列
    frames = []
    
    # 收割机步数计数器
    harvester_step = 0
    # 对接次数计数器
    docking_count = 0
    # 当前使用的地图
    current_map = None
    
    # 加载第一次对接触发之前的地图（map_harvester33/map0.txt）
    initial_map_file = os.path.join(current_dir, 'map_harvester33', 'map0.txt')
    initial_map = None
    if os.path.exists(initial_map_file):
        initial_map = load_map_file(initial_map_file)
        print(f"📄 加载初始地图: map_harvester33/map0.txt")
    else:
        print(f"⚠️ 初始地图文件不存在: {initial_map_file}")
    
    # 阶段1：收割机先走10步（使用map_harvester33/map0.txt）
    # 走到t=10的位置，对应索引10
    target_step = 10
    steps_to_walk = min(target_step, len(harvester_positions) - 1)
    for i in range(steps_to_walk + 1):
        idx = i  # 从t=0开始，i=0对应t=0，i=10对应t=10
        frames.append({
            'type': 'harvester',
            'harvester_pos': harvester_positions[idx],
            'grain_cart_pos': None,
            'visited': set(visited_cells),
            'step': i + 1,
            'docking': 0,
            'map': initial_map.copy() if initial_map is not None else None
        })
        # 将当前格子标记为已访问（转换为网格坐标）
        x, y = harvester_positions[idx]
        grid_x, grid_y = int(x), int(y)
        visited_cells.add((grid_x, grid_y))
    
    harvester_step = target_step
    
    # 阶段2-...：交替进行运粮车对接和收割机行走
    while docking_count < len(grain_cart_sequences) and harvester_step < len(harvester_positions):
        # 运粮车对接阶段 - 加载新地图
        grain_cart_path = grain_cart_sequences[docking_count]
        
        # 加载对应的地图
        map_file = os.path.join(map_harvester_dir, f'map{docking_count + 1}.txt')
        if os.path.exists(map_file):
            current_map = load_map_file(map_file)
            print(f"📄 加载地图: map{docking_count + 1}.txt")
        else:
            print(f"⚠️ 地图文件不存在: {map_file}")
            current_map = None
        
        # 运粮车移动
        for j, pos in enumerate(grain_cart_path):
            frames.append({
                'type': 'grain_cart',
                'harvester_pos': harvester_positions[harvester_step],  # 收割机停在t=10*n的位置
                'grain_cart_pos': pos,
                'visited': set(visited_cells),
                'step': harvester_step,
                'docking': docking_count + 1,
                'map': current_map.copy() if current_map is not None else None,
                'grain_cart_step': j + 1,
                'grain_cart_total': len(grain_cart_path)
            })
        
        # 运粮车完成后，添加一个静止帧（使用相同地图）
        frames.append({
            'type': 'grain_cart',
            'harvester_pos': harvester_positions[harvester_step],  # 收割机停在t=10*n的位置
            'grain_cart_pos': grain_cart_path[-1],  # 运粮车停在终点
            'visited': set(visited_cells),
            'step': harvester_step,
            'docking': docking_count + 1,
            'map': current_map.copy() if current_map is not None else None,
            'grain_cart_step': len(grain_cart_path),
            'grain_cart_total': len(grain_cart_path)
        })
        
        docking_count += 1
        
        # 收割机继续走10步（使用当前地图）
        target_step = harvester_step + 10
        steps_to_walk = min(10, len(harvester_positions) - harvester_step - 1)
        # 运粮车停在终点位置
        grain_cart_end_pos = grain_cart_path[-1]
        for i in range(steps_to_walk + 1):
            idx = harvester_step + i  # 从harvester_step开始，i=0对应harvester_step，i=10对应harvester_step+10
            frames.append({
                'type': 'harvester',
                'harvester_pos': harvester_positions[idx],
                'grain_cart_pos': grain_cart_end_pos,  # 运粮车停在终点不动
                'visited': set(visited_cells),
                'step': idx + 1,
                'docking': docking_count,
                'map': current_map.copy() if current_map is not None else None
            })
            # 标记已访问格子
            x, y = harvester_positions[idx]
            grid_x, grid_y = int(x), int(y)
            visited_cells.add((grid_x, grid_y))
        
        harvester_step = target_step
    
    print(f"📊 总动画帧数: {len(frames)}")
    
    def init():
        """初始化动画"""
        harvester_dot.set_data([], [])
        grain_cart_rect.set_visible(False)
        status_text.set_text('准备开始')
        # 清除已访问的格子显示
        for patch in visited_patches:
            patch.remove()
        visited_patches.clear()
        return harvester_dot, grain_cart_rect, status_text, im
    
    def update(frame_idx):
        """更新动画帧"""
        frame = frames[frame_idx]
        
        # 更新收割机位置
        if frame['harvester_pos']:
            x, y = frame['harvester_pos']
            harvester_dot.set_data([x], [y])
        
        # 更新运粮车位置
        if frame['grain_cart_pos']:
            x, y = frame['grain_cart_pos']
            grain_cart_rect.set_xy((x - 0.4, y - 0.4))
            grain_cart_rect.set_visible(True)
        else:
            grain_cart_rect.set_visible(False)
        
        # 更新地图显示
        if 'map' in frame and frame['map'] is not None:
            # 将地图转换为显示格式 - 使用gray_r颜色映射，0表示白色，1表示黑色
            map_display = np.ones((map_size, map_size))
            for i in range(map_size):
                for j in range(map_size):
                    if frame['map'][i][j] == '.':
                        map_display[i][j] = 0  # 可通行区域为白色
                    elif frame['map'][i][j] == '#':
                        map_display[i][j] = 1  # 未收割农作物为黑色
            im.set_array(map_display)
            im.set_alpha(0.6)
        else:
            # 全黑地图
            map_display = np.ones((map_size, map_size))
            im.set_array(map_display)
            im.set_alpha(0.3)
        
        # 更新已访问格子（白色）
        # 清除旧的
        for patch in visited_patches:
            patch.remove()
        visited_patches.clear()
        
        # 添加新的已访问格子（橙色）
        for (gx, gy) in frame['visited']:
            rect = Rectangle((gx, gy), 1, 1, 
                            facecolor='orange', edgecolor='none', alpha=0.5, zorder=1)
            ax.add_patch(rect)
            visited_patches.append(rect)
        
        # 更新状态文本
        if frame['type'] == 'harvester':
            status_text.set_text(f'收割机3行走中...\n步数: {frame["step"]} | 已完成对接: {frame["docking"]}次')
        else:
            status_text.set_text(f'运粮车3第{frame["docking"]}次对接中...\n'
                               f'路径进度: {frame["grain_cart_step"]}/{frame["grain_cart_total"]}')
        
        return harvester_dot, grain_cart_rect, status_text, im
    
    # 创建动画
    anim = animation.FuncAnimation(fig, update, init_func=init,
                                   frames=len(frames), interval=200, blit=False)
    
    # 保存动画
    output_file = os.path.join(output_dir, f'运粮车3动画_{datetime.now().strftime("%Y%m%d_%H%M%S")}.gif')
    anim.save(output_file, writer='pillow', fps=5)
    print(f"✅ 动画已保存: {output_file}")
    
    plt.close(fig)
    return output_file


if __name__ == '__main__':
    try:
        output_file = create_animation()
        print(f"\n🎉 动画生成完成！")
        print(f"📁 文件位置: {output_file}")
    except Exception as e:
        print(f"❌ 动画生成失败: {e}")
        import traceback
        traceback.print_exc()
