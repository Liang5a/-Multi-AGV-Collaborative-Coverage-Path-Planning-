"""
static_guidance_utils.py

Utilities to detect newly appearing obstacles during simulation and to
optionally trigger a local re-planning callback when those obstacles
intersect with previously computed static paths.

This file implements lightweight, non-intrusive helpers that can be
called from the dynamic simulation loop. They do NOT modify env
internals; instead they provide the detection logic and a simple
hook for calling a user-provided replanner.

Usage example (inside your simulation loop):

    from core_dynamic_project.env.static_guidance_utils import (
        snapshot_obstacles, detect_new_obstacles, trigger_local_replan
    )

    baseline = snapshot_obstacles(env)
    # every N steps
    new_info = detect_new_obstacles(env, baseline, static_paths=static_plans)
    if new_info['new_cells']:
        # log or trigger replanning for affected agents
        trigger_local_replan(local_replan_callable, new_info['affected_agents'])
        # refresh baseline if you want
        baseline = snapshot_obstacles(env)

Note: `local_replan_callable` should be a callable you provide that
accepts a list of affected agent ids (or None) and performs local
replanning using your static planner or any other mechanism. We keep
this decoupled so you can choose how expensive the replanning is.
"""

from typing import Set, Tuple, Iterable, Dict, Any, List


def snapshot_obstacles(env) -> Set[Tuple[int, int]]:
    """Return a set of obstacle coordinates (i,j) from env.

    This function assumes the env exposes `get_global_obstacles()` the
    same way other modules in this repo expect (returns a 2D list/array
    with 1 for obstacle, 0 for free).
    """
    try:
        obstacles_map = env.get_global_obstacles()
        obs = set()
        for i, row in enumerate(obstacles_map):
            for j, cell in enumerate(row):
                if int(cell) == 1:
                    obs.add((i, j))
        return obs
    except Exception as e:
        # If env doesn't provide the API, return empty set and let caller
        # handle absence of obstacle info.
        print(f"snapshot_obstacles: 无法获取障碍物: {e}")
        return set()


def _static_cells_from_paths(static_paths: Iterable) -> Set[Tuple[int, int]]:
    """Normalize static_paths (list/dict) into a set of cells."""
    cells = set()
    if static_paths is None:
        return cells
    # dict: agent_id -> path ; list: index -> path
    if isinstance(static_paths, dict):
        iterable = static_paths.items()
    else:
        iterable = enumerate(static_paths)

    for aid, path in iterable:
        try:
            for p in path:
                # accept (x,y) or objects convertible to tuple
                cells.add(tuple(p))
        except Exception:
            continue
    return cells


def detect_new_obstacles(env, baseline_obstacles: Set[Tuple[int, int]], static_paths: Iterable = None) -> Dict[str, Any]:
    """Detect obstacles that have appeared since baseline.

    Returns a dict with keys:
      - new_cells: set of newly observed obstacle cells
      - affects_static: bool whether any new cell intersects static paths
      - affected_agents: list of agent ids whose static path is affected (may be empty)
      - baseline_count: len(baseline_obstacles)
      - current_count: len(current_obstacles)

    `static_paths` may be a list or dict of per-agent paths (coordinates).
    """
    cur = snapshot_obstacles(env)
    new = cur - set(baseline_obstacles or [])

    affected_agents: List[int] = []
    affects_static = False
    if new and static_paths is not None:
        # build per-agent sets and check intersection
        if isinstance(static_paths, dict):
            items = static_paths.items()
        else:
            items = list(enumerate(static_paths))

        for aid, path in items:
            try:
                path_set = set(tuple(p) for p in path)
                if path_set & new:
                    affects_static = True
                    try:
                        affected_agents.append(int(aid))
                    except Exception:
                        affected_agents.append(aid)
            except Exception:
                continue

    return {
        'new_cells': new,
        'affects_static': affects_static,
        'affected_agents': affected_agents,
        'baseline_count': len(baseline_obstacles or []),
        'current_count': len(cur),
    }


def trigger_local_replan(local_replan_callable, affected_agents=None, **kwargs):
    """Call user-provided local replanning function safely.

    The callable is expected to accept a list of affected agent ids (or
    None) and return a data structure with updated local plans or a
    status dict. Exceptions are caught and reported.
    """
    if not callable(local_replan_callable):
        raise ValueError("local_replan_callable must be callable")
    try:
        return local_replan_callable(affected_agents or [], **kwargs)
    except Exception as e:
        print(f"trigger_local_replan: replanner 调用失败: {e}")
        return {'success': False, 'error': str(e)}
