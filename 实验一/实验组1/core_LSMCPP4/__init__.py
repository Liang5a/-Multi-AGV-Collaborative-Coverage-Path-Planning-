"""
Core LS-MCPP4 Module - Complete Multi-Agent Coverage Path Planning
"""

from .mstc_star.mcpp.mstc_planner import MSTCPlanner
from .mstc_star.mcpp.mstc_star_planner import MSTCStarPlanner
from .mstc_star.mcpp.stc_planner import STCPlanner

# 从LS_MCPP模块导入相关类
from .LS_MCPP.graph import DecGraph
from .LS_MCPP.local_search import LocalSearchMCPP
from .LS_MCPP.pool import SampleType, PoolType, PrioType
from .LS_MCPP.solution import Solution, Voronoi_sol, MFC_sol
from .LS_MCPP.estc import ExtSTCPlanner
from .LS_MCPP.utils import Helper, DuplicationRec

# 从conflict_solver模块导入冲突解决相关类
from .conflict_solver.high_level_planner import PBS, Node
from .conflict_solver.low_level_planner import LowlevelPlanner, HolisticApproach, ChainingApproach, Status
from .conflict_solver.reservation_table import ReservationTable, Interval
from .conflict_solver.states import SearchState, LabeledState

from .LS_MCPP import LocalSearchMCPP as LSMLocalSearchMCPP, Solution, Voronoi_sol, MFC_sol, DecGraph as LSDecGraph, ExtSTCPlanner as LSMExtSTCPlanner, Helper, DuplicationRec
from .conflict_solver import PBS, Node, LowlevelPlanner, HolisticApproach, ChainingApproach, Status, ReservationTable, Interval, SearchState, LabeledState
# 注释掉有问题的MIP_MCPP导入
# # 注释掉有问题的MIP_MCPP导入
# from .MIP_MCPP import mcpp_planner

# 兼容性导出 - 使用MCPP.read_instance()方法
from .benchmark.instance import MCPP

__all__ = [
    # MSTC Planning
    'MSTCPlanner',
    'MSTCStarPlanner',
    'STCPlanner',
    'DecGraph',
    
    # LS-MCPP
    'LocalSearchMCPP',
    'LSMLocalSearchMCPP',
    'Solution',
    'Voronoi_sol',
    'MFC_sol',
    'LSDecGraph',
    'LSMExtSTCPlanner',
    'Helper',
    'DuplicationRec',
    
    # Conflict Resolution
    'PBS',
    'Node',
    'LowlevelPlanner',
    'HolisticApproach',
    'ChainingApproach',
    'ReservationTable',
    'Status',
    'Interval',
    'SearchState',
    'LabeledState',
    
    # MIP-MCPP
    # 'mcpp_planner',
    
    # Benchmark
    'MCPP',
    
    # Algorithm Parameters
    'SampleType',
    'PoolType',
    'PrioType'
]