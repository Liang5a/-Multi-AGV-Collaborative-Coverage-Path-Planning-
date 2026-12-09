"""
static_feature_preprocessor.py

Helpers to augment observations with static-trajectory related features so
that MCTS (or policy) can prefer following the static plan when safe.

This module is intentionally lightweight and works at the Python level:
it does not change the compiled C++ MCTS implementation. Instead, use it
to augment the observation returned by the env (or the output of the
existing `mcts_preprocessor`) before passing it to `algo.act(obs)`.

Usage example:

    from core_dynamic_project.mcts_cpp.static_feature_preprocessor import (
        build_static_map, augment_obs_with_static_channel
    )

    static_map = build_static_map(env, static_plans)
    obs = augment_obs_with_static_channel(obs, static_map)

Notes:
 - This module tries to be robust to different obs formats. If your
   MCTS preprocessor expects a particular tensor shape, adapt the
   `augment_obs_with_static_channel` to match that format.
 - For best results integrate the static feature earlier (in the
   `mcts_preprocessor`) so the C++ MCTS can see it directly.
"""

from typing import Iterable, Dict, Tuple, Any
import numpy as np


def build_static_map(env, static_plans: Iterable) -> np.ndarray:
    """Build a 2D numpy map with 1 where any static path exists, 0 elsewhere.

    env must support `get_global_obstacles()` to infer width/height.
    `static_plans` can be list or dict of per-agent paths (each path is
    an iterable of (x,y) or (i,j) coordinates).
    """
    # determine map size
    try:
        obstacles = env.get_global_obstacles()
        H = len(obstacles)
        W = len(obstacles[0]) if H > 0 else 0
    except Exception:
        # default small map if env doesn't provide layout
        H, W = 32, 32

    static_map = np.zeros((H, W), dtype=np.uint8)
    if static_plans is None:
        return static_map

    # iterate through all paths
    if isinstance(static_plans, dict):
        iterator = static_plans.items()
    else:
        iterator = enumerate(static_plans)

    for aid, path in iterator:
        try:
            for p in path:
                i, j = int(p[0]), int(p[1])
                if 0 <= i < H and 0 <= j < W:
                    static_map[i, j] = 1
        except Exception:
            continue
    return static_map


def augment_obs_with_static_channel(obs: Any, static_map: np.ndarray, channel_name: str = 'static_map') -> Any:
    """Augment obs with an extra channel/field carrying static_map.

    This function supports a few common obs shapes:
      - dict obs with numeric arrays: places static_map under `obs[channel_name]`
      - numpy array obs of shape (H, W, C): returns stacked array with new channel

    If your obs format is different, adapt this function accordingly.
    """
    try:
        if isinstance(obs, dict):
            # copy to avoid mutating upstream unexpectedly
            new_obs = dict(obs)
            new_obs[channel_name] = static_map.copy()
            return new_obs

        if isinstance(obs, np.ndarray):
            # expect shape (H, W) or (H, W, C)
            if obs.ndim == 2:
                stacked = np.stack([obs, static_map], axis=-1)
                return stacked
            elif obs.ndim == 3:
                # ensure static_map has shape (H,W)
                static_ch = static_map[..., None]
                return np.concatenate([obs, static_ch], axis=-1)

    except Exception as e:
        print(f"augment_obs_with_static_channel: failed to augment obs: {e}")

    # fallback: return obs unchanged
    return obs


def example_usage_snippet():
    """Return a short example showing how to wire the augmentor.

    This is for copy-paste into your run loop or mcts_preprocessor.
    """
    return (
        "# build static map once after you have env and static_plans\n"
        "static_map = build_static_map(env, static_plans)\n"
        "# in your step loop, after obs = env.step / mcts_preprocessor(obs):\n"
        "obs = augment_obs_with_static_channel(obs, static_map)\n"
        "action = algo.act(obs)\n"
    )
