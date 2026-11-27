import sys
import pickle as pkl
from pathlib import Path

import h5py
import numpy as np

EXPERT_DEMOS_ROOT = Path(__file__).resolve().parents[2] / "expert_demos" / "libero"


def convert_task(pkl_path: Path, h5_path: Path):
    with open(pkl_path, "rb") as f:
        data = pkl.load(f)

    observations = data["observations"]
    states = data["states"]
    actions = data["actions"]
    task_emb = data["task_emb"]

    with h5py.File(h5_path, "w") as f:
        f.create_dataset("task_emb", data=np.asarray(task_emb, dtype=np.float32))
        for i in range(len(observations)):
            grp = f.create_group(f"demo_{i}")
            obs = observations[i]
            grp.create_dataset("pixels", data=obs["pixels"], dtype=np.uint8)
            grp.create_dataset(
                "pixels_egocentric", data=obs["pixels_egocentric"], dtype=np.uint8
            )
            grp.create_dataset(
                "joint_states", data=obs["joint_states"], dtype=np.float32
            )
            grp.create_dataset(
                "gripper_states", data=obs["gripper_states"], dtype=np.float32
            )
            grp.create_dataset("eef_states", data=obs["eef_states"], dtype=np.float32)
            grp.create_dataset("actions", data=actions[i], dtype=np.float32)
            grp.create_dataset("states", data=states[i], dtype=np.float32)


def main(suites):
    for suite in suites:
        suite_dir = EXPERT_DEMOS_ROOT / suite
        pkl_files = sorted(suite_dir.glob("*.pkl"))
        print(f"=== {suite}: {len(pkl_files)} task files ===")
        for i, pkl_path in enumerate(pkl_files):
            h5_path = pkl_path.with_suffix(".h5")
            if h5_path.exists():
                print(f"[{i+1}/{len(pkl_files)}] skip (exists): {h5_path.name}")
                continue
            print(f"[{i+1}/{len(pkl_files)}] converting: {pkl_path.name}")
            convert_task(pkl_path, h5_path)
        print(f"done: {suite}")


if __name__ == "__main__":
    suites = sys.argv[1:] if len(sys.argv) > 1 else ["libero_90", "libero_10"]
    main(suites)
