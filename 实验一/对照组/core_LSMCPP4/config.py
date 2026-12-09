"""
模块配置和路径管理
统一管理core_LSMCPP4的所有模块导入和路径配置
"""

import sys
import os
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent

# 添加模块路径到sys.path
module_paths = [
    str(PROJECT_ROOT),
    str(PROJECT_ROOT / "algorithms"),
    str(PROJECT_ROOT / "algorithms" / "partitioning"),
    str(PROJECT_ROOT / "algorithms" / "path_planning"),
    str(PROJECT_ROOT / "shared"),
    str(PROJECT_ROOT / "benchmark"),
    str(PROJECT_ROOT / "benchmark" / "gridmaps"),
    str(PROJECT_ROOT / "benchmark" / "instances"),
    str(PROJECT_ROOT / "external"),
    str(PROJECT_ROOT / "utils")
]

# 添加路径到Python路径
for path in module_paths:
    if path not in sys.path:
        sys.path.insert(0, path)

# 模块导入配置
class ModuleConfig:
    """模块配置类"""
    
    # 核心算法模块
    @staticmethod
    def get_algorithms():
        """获取算法模块"""
        try:
            from algorithms.graph import DecGraph
            from algorithms.stc_planner import ExtSTCPlanner
            from algorithms.local_search import LocalSearchMCPP
            from algorithms.operator import OperatorType
            from algorithms.pool import PoolType
            
            return {
                "DecGraph": DecGraph,
                "ExtSTCPlanner": ExtSTCPlanner,
                "LocalSearchMCPP": LocalSearchMCPP,
                "OperatorType": OperatorType,
                "PoolType": PoolType
            }
        except ImportError as e:
            print(f"算法模块导入失败: {e}")
            return {}
    
    # 分区算法模块
    @staticmethod
    def get_partitioning():
        """获取分区算法模块"""
        try:
            from algorithms.partitioning.voronoi import VoronoiPartitioner
            from algorithms.partitioning.mfc import MFCPartitioner
            
            return {
                "VoronoiPartitioner": VoronoiPartitioner,
                "MFCPartitioner": MFCPartitioner
            }
        except ImportError as e:
            print(f"分区算法模块导入失败: {e}")
            return {}
    
    # 共享模块
    @staticmethod
    def get_shared():
        """获取共享模块"""
        try:
            from shared.types import MCPP, Solution
            from shared.utils import load_map, save_map, load_instance
            from shared.benchmark import BenchmarkConfig
            
            return {
                "MCPP": MCPP,
                "Solution": Solution,
                "load_map": load_map,
                "save_map": save_map,
                "load_instance": load_instance,
                "BenchmarkConfig": BenchmarkConfig
            }
        except ImportError as e:
            print(f"共享模块导入失败: {e}")
            return {}
    
    # 基准测试模块
    @staticmethod
    def get_benchmark():
        """获取基准测试模块"""
        try:
            from benchmark.instance import MCPPInstance
            from benchmark.plan import PlanConfig
            
            return {
                "MCPPInstance": MCPPInstance,
                "PlanConfig": PlanConfig
            }
        except ImportError as e:
            print(f"基准测试模块导入失败: {e}")
            return {}
    
    # 外部模块
    @staticmethod
    def get_external():
        """获取外部模块"""
        try:
            from external.mstc_star import MSTCStar
            
            return {
                "MSTCStar": MSTCStar
            }
        except ImportError as e:
            print(f"外部模块导入失败: {e}")
            return {}

# 全局模块实例
module_config = ModuleConfig()

# 便捷导入函数
def import_module(module_name):
    """动态导入模块"""
    modules = {
        "algorithms": module_config.get_algorithms,
        "partitioning": module_config.get_partitioning,
        "shared": module_config.get_shared,
        "benchmark": module_config.get_benchmark,
        "external": module_config.get_external
    }
    
    if module_name in modules:
        return modules[module_name]()
    else:
        raise ValueError(f"未知模块: {module_name}")

# 测试函数
def test_imports():
    """测试所有模块导入"""
    print("=== 测试模块导入 ===")
    
    modules_to_test = ["algorithms", "partitioning", "shared", "benchmark", "external"]
    
    for module_name in modules_to_test:
        try:
            module_dict = import_module(module_name)
            if module_dict:
                print(f"✓ {module_name}模块导入成功 ({len(module_dict)}个类)")
            else:
                print(f"✗ {module_name}模块导入失败")
        except Exception as e:
            print(f"✗ {module_name}模块错误: {e}")
    
    print("=== 导入测试完成 ===")

if __name__ == "__main__":
    test_imports()