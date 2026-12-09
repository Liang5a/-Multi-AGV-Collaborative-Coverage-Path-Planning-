"""运粮车3，对应main1_v2（MFC_SOL farm地图）.py中的收割机3，初始位置为(39, 39)

说明：
    1) 本脚本支持从终端输入自定义的起始点和目标点
    2) 使用正确的 create_env_base 调用方式，支持自定义位置
    3) 验证 MCTS 推理器与环境的基础连接，便于调试单步决策行为

注意：基于 simple_act_test.py 修改，修复了环境创建方式
"""

import numpy as np
import os
import sys
import logging
from datetime import datetime
from mcts_cpp.cppmcts import MCTSConfig, MCTSInference, mcts_preprocessor
from env.create_env import create_env_base, DecMAPFConfig


def get_terminal_input():
    """从终端获取起始点和目标点输入"""
    print("="*60)
    print("自定义起始点和目标点输入")
    print("="*60)
    
    # 获取智能体数量
    while True:
        try:
            num_agents = int(input("\n请输入智能体数量: "))
            if num_agents > 0:
                break
            else:
                print("    智能体数量必须大于0，请重新输入")
        except ValueError:
            print("    输入格式错误，请输入一个整数")
    
    # 获取起始位置
    starts = []
    print(f"\n请输入 {num_agents} 个起始位置 (格式: x y):")
    for i in range(num_agents):
        while True:
            try:
                x, y = map(int, input(f"  智能体 {i} 起始位置: ").split())
                starts.append((x, y))
                break
            except ValueError:
                print("    输入格式错误，请重新输入 (格式: x y)")
    
    # 获取目标位置
    targets = []
    print(f"\n请输入 {num_agents} 个目标位置 (格式: x y):")
    for i in range(num_agents):
        while True:
            try:
                x, y = map(int, input(f"  智能体 {i} 目标位置: ").split())
                targets.append((x, y))
                break
            except ValueError:
                print("    输入格式错误，请重新输入 (格式: x y)")
    
    return num_agents, starts, targets


def main():
    """主函数：使用自定义位置运行MCTSInference的act方法一次"""

    # 获取脚本所在目录（用于定位相对的模型文件等资源）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 配置日志
    log_dir = os.path.join(script_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"simple_act_test_4_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(log_file, encoding='utf-8'), logging.StreamHandler()])
    logger = logging.getLogger(__name__)
    logger.info("程序启动")

    # 1. 从终端获取自定义位置输入
    logger.info("开始获取终端输入")
    num_agents, custom_starts, custom_targets = get_terminal_input()
    
    # 2. 转换坐标：用户输入的坐标对应原始grid，需要加上obs_radius偏移量
    obs_radius = 5
    custom_starts = [(x + obs_radius, y + obs_radius) for x, y in custom_starts]
    custom_targets = [(x + obs_radius, y + obs_radius) for x, y in custom_targets]
    
    logger.info(f"获取输入完成 - 智能体数量: {num_agents}, 起始位置: {custom_starts}, 目标位置: {custom_targets}")
    # 记录原始输入的起点和目标坐标（未加偏移量）
    original_starts = [(x - obs_radius, y - obs_radius) for x, y in custom_starts]
    original_targets = [(x - obs_radius, y - obs_radius) for x, y in custom_targets]
    logger.info(f"原始输入 - 起始位置: {original_starts}, 目标位置: {original_targets}")
    
    print("\n" + "="*60)
    print("输入确认:")
    print("="*60)
    print(f"智能体数量: {num_agents}")
    print(f"起始位置: {custom_starts}")
    print(f"目标位置: {custom_targets}")

    # 2. 创建环境配置（使用空地图启用自定义位置功能）
    logger.info("创建环境配置")
    env_cfg = DecMAPFConfig(
        with_animation=False,   # 禁用动画
        num_agents=num_agents,  # 使用自定义的智能体数量
        seed=0,                 # 随机种子
        map_name='',           # 使用空地图启用自定义位置功能
        max_episode_steps=128,  # 最大步数
        obs_radius=5            # 观测半径
    )
    logger.info(f"环境配置创建完成 - num_agents: {env_cfg.num_agents}, max_episode_steps: {env_cfg.max_episode_steps}")

    # 2. 创建 MCTS 算法配置（MCTSConfig）并指定模型权重文件路径
    #    注意：path_to_weights 指向一个 onnx 模型文件（若不存在，加载器会报错）
    logger.info("创建MCTS配置")
    model_path = os.path.join(script_dir, 'cost-tracer.onnx')
    algo_cfg = MCTSConfig(
        num_expansions=250,      # MCTS 搜索时的扩展次数（越大决策越精细，但越慢）
        num_threads=4,           # 并行线程数（影响性能与并发）
        pb_c_init=4.44,          # UCT/PUCT 的初始探索参数
        obs_radius=5,            # 观测半径（应与环境一致）
        collision_system='soft',  # 碰撞系统（soft 表示软碰撞惩罚）
        progressed_reward=0.1,   # 进度奖励权重
        path_to_weights=model_path  # 模型文件的绝对路径
    )
    logger.info(f"MCTS配置创建完成 - num_expansions: {algo_cfg.num_expansions}, num_threads: {algo_cfg.num_threads}, model_path: {model_path}")

    # 3. 创建 MCTSInference 对象（封装了对 C++ MCTS 的配置与接口）
    logger.info("创建MCTSInference对象")
    try:
        algo = MCTSInference(algo_cfg)
        print("MCTSInference 对象创建成功!")
        logger.info("MCTSInference对象创建成功")
    except Exception as e:
        print(f"创建 MCTSInference 对象失败: {e}")
        logger.error(f"创建MCTSInference对象失败: {e}", exc_info=True)
        sys.exit(1)

    # 4. 使用 create_env_base 创建基础环境，并传入自定义位置，通过 mcts_preprocessor 包装
    #    mcts_preprocessor 返回的 env 在 reset() 时会被填充 global_* 字段，供 MCTS 使用
    logger.info("创建环境")
    print(f"Debug: Passing custom starts: {custom_starts}")
    print(f"Debug: Passing custom targets: {custom_targets}")
    try:
        # 使用 create_env_base 并传入自定义位置（这是正确的调用方式）
        env = mcts_preprocessor(create_env_base(env_cfg, custom_starts, custom_targets, map_file='map3.txt'))
        print("✓ 环境创建成功")
        logger.info("环境创建成功")
    except Exception as e:
        print(f"✗ 创建环境失败: {e}")
        logger.error(f"创建环境失败: {e}", exc_info=True)
        sys.exit(1)

    # 5. 重置环境并获取初始观测（obs）
    #    obs 的结构为每个智能体一个字典，包装器通常会在 obs 中加入下列键：
    #      - 'global_obstacles' (二维矩阵)
    #      - 'global_agent_xy' (当前 agent 坐标)
    #      - 'global_target_xy' (当前目标坐标)
    #      - 'global_lifelong_targets_xy' (长期目标序列)
    logger.info("重置环境")
    try:
        # 使用 env 的 reset 方法（原来误用未定义的 reset）
        obs, _ = env.reset(seed=env.grid_config.seed)
        print("环境重置成功，获取初始观测!")
        logger.info("环境重置成功")
        print(f"观测数据形状:")
        for i, agent_obs in enumerate(obs):
            print(f"  智能体 {i}:")
            print(f"    global_obstacles shape: ({len(agent_obs['global_obstacles'])}, {len(agent_obs['global_obstacles'][0])})")
            print(f"    global_agent_xy: {agent_obs['global_agent_xy']}")
            print(f"    global_target_xy: {agent_obs['global_target_xy']}")
            print(f"    global_lifelong_targets_xy length: {len(agent_obs['global_lifelong_targets_xy'])}")
            logger.info(f"智能体{i} - 位置: {agent_obs['global_agent_xy']}, 目标: {agent_obs['global_target_xy']}")
        
        # 验证自定义位置是否正确设置
        expected_start = custom_starts[i]
        actual_start = agent_obs['global_agent_xy']
        expected_target = custom_targets[i]
        actual_target = agent_obs['global_target_xy']
        
        if expected_start == actual_start:
            logger.info(f"智能体{i}起始位置匹配")
        else:
            logger.warning(f"智能体{i}起始位置不匹配: 期望{expected_start}, 实际{actual_start}")
            
        if expected_target == actual_target:
            logger.info(f"智能体{i}目标位置匹配")
        else:
            logger.warning(f"智能体{i}目标位置不匹配: 期望{expected_target}, 实际{actual_target}")
    except Exception as e:
        print(f"环境重置失败: {e}")
        logger.error(f"环境重置失败: {e}", exc_info=True)
        sys.exit(1)

    # 6. 执行多个动作，直到到达目标或达到最大步数
    print("\n" + "="*60)
    print("开始执行动作")
    print("="*60)
    
    max_steps = 50
    current_step = 0
    reached_target = False
    # 存储路径坐标序列
    Path_coordinate_sequence = []
    
    # 添加起始坐标
    initial_pos = (custom_starts[0][0] - 5, custom_starts[0][1] - 5)
    Path_coordinate_sequence.append(initial_pos)
    logger.info(f"初始位置: {initial_pos}")
    
    action_names = {
        0: "停留不动",
        1: "向上移动",
        2: "向下移动",
        3: "向左移动",
        4: "向右移动"
    }
    
    try:
        while current_step < max_steps and not reached_target:
            # 获取动作
            actions = algo.act(obs)
            logger.info(f"步骤 {current_step}: 获得动作: {actions}")
            
            # 打印动作信息
            for i, action in enumerate(actions):
                print(f"步骤 {current_step}: 智能体 {i} 的动作: {action} -> {action_names.get(action, '未知动作')}")
                logger.info(f"智能体{i}动作: {action} ({action_names.get(action, '未知动作')})")
                
            # 执行动作
            obs, rewards, terminated, truncated, infos = env.step(actions)
            
            # 重新获取全局信息
            global_obstacles = env.get_global_obstacles()
            global_agents_xy = env.get_global_agents_xy()
            global_targets_xy = env.get_global_targets_xy()
            global_lifelong_targets_xy = env.get_lifelong_global_targets_xy()
            
            # 更新 obs 中的全局信息
            for idx, ob in enumerate(obs):
                ob['global_obstacles'] = global_obstacles
                ob['global_agent_xy'] = global_agents_xy[idx]
                ob['global_target_xy'] = global_targets_xy[idx]
                ob['global_lifelong_targets_xy'] = global_lifelong_targets_xy[idx]
            
            # 检查是否到达目标
            agent_pos = global_agents_xy[0]
            target_pos = global_targets_xy[0]
            
            # 检查目标位置是否在障碍物上
            if env.get_global_obstacles()[target_pos[0]][target_pos[1]]:
                # 目标位置在障碍物上，需要调整
                print(f"目标位置 {target_pos} 在障碍物上，需要调整")
                logger.warning(f"目标位置 {target_pos} 在障碍物上，需要调整")
                # 尝试找到附近的有效位置
                found_valid_target = False
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        new_x, new_y = target_pos[0] + dx, target_pos[1] + dy
                        if 0 <= new_x < len(env.get_global_obstacles()) and 0 <= new_y < len(env.get_global_obstacles()[0]):
                            if not env.get_global_obstacles()[new_x][new_y]:
                                # 更新目标位置
                                global_targets_xy[0] = (new_x, new_y)
                                target_pos = (new_x, new_y)
                                print(f"已调整目标位置到: {target_pos}")
                                logger.info(f"已调整目标位置到: {target_pos}")
                                found_valid_target = True
                                break
                    if found_valid_target:
                        break
            
            # 将坐标减去5，转换为原始grid坐标
            adjusted_pos = (agent_pos[0] - 5, agent_pos[1] - 5)
            
            # 检查是否与前一个坐标相同，如果不同才添加（避免重复记录）
            if not Path_coordinate_sequence or Path_coordinate_sequence[-1] != adjusted_pos:
                Path_coordinate_sequence.append(adjusted_pos)
                logger.info(f"步骤 {current_step}: 智能体位置: {agent_pos}, 调整后坐标: {adjusted_pos}, 目标位置: {target_pos}")
            else:
                logger.info(f"步骤 {current_step}: 智能体位置未变化: {adjusted_pos}")
            
            print(f"步骤 {current_step}: 智能体位置: {agent_pos}, 目标位置: {target_pos}")
            # 输出坐标序列，供main1_v2.py解析
            print(f"智能体位置: {adjusted_pos}")
            
            if agent_pos == target_pos:
                print("✓ 到达目标!")
                logger.info("到达目标!")
                reached_target = True
            
            current_step += 1
        
        # 关闭环境
        env.close()
        print(f"环境已关闭")
        logger.info("环境关闭完成")

        # 确保目标坐标被添加到路径序列
        # 使用调整后的目标位置 target_pos，而不是原始的 custom_targets[0]
        final_pos = (target_pos[0] - 5, target_pos[1] - 5)
        if Path_coordinate_sequence and Path_coordinate_sequence[-1] != final_pos:
            Path_coordinate_sequence.append(final_pos)
            logger.info(f"添加目标坐标到路径序列: {final_pos}")
        
        print("\n" + "="*50)
        print("测试完成!")
        print("="*50)
        # 输出路径坐标序列
        print(f"Path_coordinate_sequence: {Path_coordinate_sequence}")
        logger.info(f"Path_coordinate_sequence: {Path_coordinate_sequence}")
        logger.info("测试完成")
    except Exception as e:
        print(f"发生错误: {e}")
        logger.error(f"运行MCTS时发生错误: {e}", exc_info=True)
        # 尝试关闭环境以保存动画
        try:
            env.close()
        except:
            pass


if __name__ == '__main__':
    main()
