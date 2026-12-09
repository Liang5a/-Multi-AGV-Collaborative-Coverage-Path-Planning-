import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "MIP-MCPP"))

# 导出LS-MCPP模块的核心功能 - 参考farm_harvester_coordination.py和demo2.ipynb
from .local_search import LocalSearchMCPP
from .solution import Solution, Voronoi_sol, MFC_sol
from .pool import PrioType, PoolType, SampleType
from .graph import DecGraph, contract, undecomp
from .estc import ExtSTCPlanner
from .utils import Helper, DuplicationRec

# 导出模块版本信息
__version__ = "1.0.0"
__author__ = "LS-MCPP Team"

# 导出模块的主要功能
__all__ = [
    'LocalSearchMCPP',
    'Solution', 
    'Voronoi_sol',
    'MFC_sol',
    'PrioType',
    'PoolType', 
    'SampleType',
    'DecGraph',
    'contract',
    'undecomp',
    'ExtSTCPlanner',
    'Helper',
    'DuplicationRec'
]
