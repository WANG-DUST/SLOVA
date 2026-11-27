import json
from pathlib import Path

import numpy as np
from dm_env import specs


class SpecOnlyEnv:
    def __init__(self, task, description, num_joints, img_size, max_state_dim):
        self.task = task
        self.description = description
        self._action_spec = specs.BoundedArray(
            (num_joints,), np.float32, -1.0, 1.0, "action"
        )
        self._obs_spec = {
            key: specs.BoundedArray((3, img_size, img_size), np.uint8, 0, 255, key)
            for key in ("pixels", "pixels_egocentric")
        }
        self._obs_spec["proprioceptive"] = specs.BoundedArray(
            (num_joints,), np.float32, -np.inf, np.inf, "proprioceptive"
        )
        self._obs_spec["features"] = specs.BoundedArray(
            (max_state_dim,), np.float32, -np.inf, np.inf, "features"
        )

    def observation_spec(self):
        return self._obs_spec

    def action_spec(self):
        return self._action_spec

    def reset(self, *args, **kwargs):
        raise RuntimeError(
            "SO-101 has no simulator; evaluate on the physical robot (so101_real/)."
        )

    step = reset


def make(suite, scenes, tasks, data_dir, num_joints, img_size, max_state_dim, **_):
    by_scene = {name: scene[name] for scene in tasks for name in scene}
    names = [t for scene in scenes for t in by_scene[scene]]
    meta = Path(data_dir) / suite / "tasks.json"
    text = json.loads(meta.read_text()) if meta.exists() else {}
    envs = [
        SpecOnlyEnv(n, text.get(n, n), num_joints, img_size, max_state_dim)
        for n in names
    ]
    return envs, [env.description for env in envs]
