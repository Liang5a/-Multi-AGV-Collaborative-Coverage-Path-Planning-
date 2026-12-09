"""
LS-MCPP 4.0 Docker集成接口
专为与core_dynamic_project集成设计，解决相对导入问题
"""

import os
import sys
import importlib.util
from typing import Dict, Any, List, Optional


class LSMCPPIntegration:
    """LS-MCPP集成管理器，提供统一的外部调用接口"""
    
    def __init__(self, base_path: str = None):
        """
        初始化集成管理器
        
        Args:
            base_path: LSMCPP4项目的根目录路径
        """
        self.base_path = base_path or os.path.dirname(os.path.abspath(__file__))
        self._setup_paths()
        self._load_modules()
    
    def _setup_paths(self):
        """设置Python路径以支持外部导入"""
        # 添加模块路径到sys.path
        module_paths = [
            self.base_path,
            os.path.join(self.base_path, "shared"),
            os.path.join(self.base_path, "algorithms"),
            os.path.join(self.base_path, "benchmark"),
            os.path.join(self.base_path, "utils")
        ]
        
        for path in module_paths:
            if path not in sys.path and os.path.exists(path):
                sys.path.insert(0, path)
    
    def _load_modules(self):
        """动态加载所有核心模块"""
        self.modules = {}
        
        # 动态加载核心模块
        self._load_module("shared.types", ["MCPP", "Solution"])
        self._load_module("algorithms.graph", ["DecGraph"])
        self._load_module("algorithms.stc_planner", ["ExtSTCPlanner"])
        self._load_module("algorithms.local_search", ["LocalSearchMCPP"])
        self._load_module("shared.utils", ["load_map", "save_map"])
        
    def _load_module(self, module_path: str, class_names: List[str]):
        """动态加载模块并提取类定义"""
        try:
            # 尝试绝对导入
            module_name = module_path.replace("/", ".")
            module = importlib.import_module(module_name)
            
            for class_name in class_names:
                if hasattr(module, class_name):
                    self.modules[class_name] = getattr(module, class_name)
                    print(f"✓ 成功加载: {class_name}")
                else:
                    print(f"✗ 模块 {module_name} 中未找到类: {class_name}")
        except ImportError as e:
            print(f"✗ 导入失败 {module_path}: {e}")
            # 尝试文件路径导入
            self._load_module_by_file(module_path, class_names)
    
    def _load_module_by_file(self, module_path: str, class_names: List[str]):
        """通过文件路径加载模块"""
        file_path = os.path.join(self.base_path, f"{module_path}.py")
        if os.path.exists(file_path):
            try:
                spec = importlib.util.spec_from_file_location(module_path.replace("/", "_"), file_path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                
                for class_name in class_names:
                    if hasattr(module, class_name):
                        self.modules[class_name] = getattr(module, class_name)
                        print(f"✓ 通过文件路径加载成功: {class_name}")
            except Exception as e:
                print(f"✗ 文件路径导入失败 {file_path}: {e}")
    
    def get_class(self, class_name: str):
        """获取指定类"""
        return self.modules.get(class_name)
    
    def create_mcpp_instance(self, graph_data, robot_positions, name="farm_map", width=100, height=100):
        """创建MCPP实例"""
        MCPP = self.get_class("MCPP")
        if MCPP:
            return MCPP(graph_data, robot_positions, name, width, height)
        return None
    
    def create_local_search(self, mcpp_instance):
        """创建局部搜索算法实例"""
        LocalSearchMCPP = self.get_class("LocalSearchMCPP")
        if LocalSearchMCPP and mcpp_instance:
            return LocalSearchMCPP(mcpp_instance)
        return None
    
    def load_map(self, map_file: str):
        """加载地图文件"""
        load_map_func = self.get_class("load_map")
        if load_map_func:
            return load_map_func(map_file)
        return None
    
    def save_map(self, map_data, output_file: str):
        """保存地图文件"""
        save_map_func = self.get_class("save_map")
        if save_map_func:
            return save_map_func(map_data, output_file)
        return None


# 全局集成实例
_integration_instance = None


def get_lsmcpp_integration(base_path: str = None) -> LSMCPPIntegration:
    """获取LS-MCPP集成管理器实例"""
    global _integration_instance
    if _integration_instance is None:
        _integration_instance = LSMCPPIntegration(base_path)
    return _integration_instance


# 便捷函数
def create_mcpp(graph_data, robot_positions, **kwargs):
    """便捷创建MCPP实例"""
    integration = get_lsmcpp_integration()
    return integration.create_mcpp_instance(graph_data, robot_positions, **kwargs)


def create_local_search_algorithm(mcpp_instance):
    """便捷创建局部搜索算法"""
    integration = get_lsmcpp_integration()
    return integration.create_local_search(mcpp_instance)


if __name__ == "__main__":
    # 测试集成接口
    print("=== 测试LS-MCPP集成接口 ===")
    integration = get_lsmcpp_integration()
    
    # 检查加载的模块
    print("\n已加载的类:")
    for class_name, class_obj in integration.modules.items():
        print(f"  - {class_name}: {class_obj}")
    
    print("\n=== 集成测试完成 ===")