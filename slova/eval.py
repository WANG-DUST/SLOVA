#!/usr/bin/env python3

import warnings
import os

os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MUJOCO_GL"] = "egl"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pathlib import Path

import hydra
import torch
import numpy as np

import utils
from logger import Logger
from replay_buffer import make_expert_replay_loader
from suite.libero import make as libero_make
from video import VideoRecorder

warnings.filterwarnings("ignore", category=DeprecationWarning)
torch.backends.cudnn.benchmark = True


def _apply_l1_randomization(env, pos_scale, rotation_range):
    for sampler in env.env.placement_initializer.samplers.values():
        if hasattr(sampler, "x_ranges"):
            new_ranges = []
            for lo, hi in sampler.x_ranges:
                center = (lo + hi) / 2
                half = (hi - lo) / 2 * pos_scale
                new_ranges.append([center - half, center + half])
            sampler.x_ranges = new_ranges
        if hasattr(sampler, "y_ranges"):
            new_ranges = []
            for lo, hi in sampler.y_ranges:
                center = (lo + hi) / 2
                half = (hi - lo) / 2 * pos_scale
                new_ranges.append([center - half, center + half])
            sampler.y_ranges = new_ranges
        if hasattr(sampler, "rotation"):
            sampler.rotation = (-rotation_range, rotation_range)


def _lookat_quat(p, c, up=np.array([0.0, 0.0, 1.0])):
    import robosuite.utils.transform_utils as T

    f = c - p
    f = f / np.linalg.norm(f)
    z = -f
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return T.convert_quat(T.mat2quat(np.stack([x, y, z], axis=1)), to="wxyz")


def _axis_rot(axis, angle):
    import robosuite.utils.transform_utils as T

    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    if n < 1e-9 or abs(angle) < 1e-12:
        return np.eye(3)
    return T.quat2mat(T.axisangle2quat(axis / n * angle))


def _orbit_offset(v, daz, dele, scale):
    v = _axis_rot(np.array([0.0, 0.0, 1.0]), daz) @ np.asarray(v, dtype=np.float64)
    ax = np.cross(np.array([0.0, 0.0, 1.0]), v)
    if np.linalg.norm(ax) > 1e-6:
        v = _axis_rot(ax, dele) @ v
    return v * scale


def _workspace_center(sim):
    pos = []
    for j in range(sim.model.njnt):
        if int(sim.model.jnt_type[j]) == 0:
            a = int(sim.model.jnt_qposadr[j])
            pos.append(np.array(sim.data.qpos[a:a + 3], dtype=np.float64))
    if not pos:
        return None
    return np.mean(pos, axis=0)


def _orbit_camera(sim, cid, az_deg, el_deg, rad_frac, lookat_std, rng):
    p0 = np.array(sim.model.cam_pos[cid], dtype=np.float64)
    R0 = _quat2mat_wxyz(np.array(sim.model.cam_quat[cid], dtype=np.float64))
    fwd = -R0[:, 2]
    w = _workspace_center(sim)
    t = float(np.dot(w - p0, fwd)) if w is not None else 0.95
    c = p0 + float(np.clip(t, 0.5, 1.6)) * fwd
    if lookat_std:
        c = c + rng.randn(3) * lookat_std

    daz = np.deg2rad(az_deg) * rng.choice([-1.0, 1.0]) if az_deg else 0.0
    dele = np.deg2rad(el_deg) * rng.choice([-1.0, 1.0]) if el_deg else 0.0
    scale = 1.0 + rng.uniform(-rad_frac, rad_frac) if rad_frac else 1.0

    p = c + _orbit_offset(p0 - c, daz, dele, scale)
    sim.model.cam_pos[cid] = p
    sim.model.cam_quat[cid] = _lookat_quat(p, c)


def _quat2mat_wxyz(q):
    import robosuite.utils.transform_utils as T

    return T.quat2mat(T.convert_quat(q, to="xyzw"))


def _install_perturbations(env, cam_pos_std, cam_rot_deg, robot_qpos_std, seed,
                           cam_az_deg=0.0, cam_el_deg=0.0, cam_rad_frac=0.0,
                           cam_lookat_std=0.0):
    import robosuite.utils.transform_utils as T

    raw = env.env
    orig_reset = raw.reset
    rng = np.random.RandomState(seed)

    def reset(*args, **kwargs):
        orig_reset(*args, **kwargs)
        sim = raw.sim
        if cam_az_deg or cam_el_deg or cam_rad_frac or cam_lookat_std:
            _orbit_camera(sim, sim.model.camera_name2id("agentview"),
                          cam_az_deg, cam_el_deg, cam_rad_frac,
                          cam_lookat_std, rng)
        if cam_pos_std > 0 or cam_rot_deg > 0:
            cid = sim.model.camera_name2id("agentview")
            if cam_pos_std > 0:
                sim.model.cam_pos[cid] = sim.model.cam_pos[cid] + rng.randn(3) * cam_pos_std
            if cam_rot_deg > 0:
                axis = rng.randn(3)
                axis /= np.linalg.norm(axis)
                dq = T.axisangle2quat(axis * np.deg2rad(cam_rot_deg))
                q0 = T.convert_quat(sim.model.cam_quat[cid], to="xyzw")
                sim.model.cam_quat[cid] = T.convert_quat(
                    T.quat_multiply(dq, q0), to="wxyz"
                )
        if robot_qpos_std > 0:
            idx = raw.robots[0]._ref_joint_pos_indexes
            raw._canonical_qpos = np.array(sim.data.qpos[idx], dtype=np.float64).copy()
            sim.data.qpos[idx] = sim.data.qpos[idx] + rng.randn(len(idx)) * robot_qpos_std
        sim.forward()
        return raw._get_observations(force_update=True)

    raw.reset = reset


def _install_official_init(env, suite, task_name):
    from libero.libero import benchmark as _bm

    bench = _bm.get_benchmark_dict()[suite]()
    names = bench.get_task_names()
    assert task_name in names, f"{task_name} not in {suite}"
    init = np.asarray(bench.get_task_init_states(names.index(task_name)),
                      dtype=np.float64)
    raw = env.env
    orig_reset = raw.reset
    holder = {"i": 0}

    def reset(*args, **kwargs):
        orig_reset(*args, **kwargs)
        raw.sim.set_state_from_flattened(init[holder["i"] % len(init)])
        raw.sim.forward()
        obs = raw._get_observations(force_update=True)
        for _ in range(5):
            obs = raw.step(np.zeros(7))[0]
        return obs

    raw.reset = reset
    return holder, len(init)


def make_agent(obs_spec, action_spec, cfg):
    obs_shape = {}
    for key in cfg.suite.pixel_keys:
        obs_shape[key] = obs_spec[key].shape
    if cfg.use_proprio:
        obs_shape[cfg.suite.proprio_key] = obs_spec[cfg.suite.proprio_key].shape
    obs_shape[cfg.suite.feature_key] = obs_spec[cfg.suite.feature_key].shape
    cfg.agent.obs_shape = obs_shape
    cfg.agent.action_shape = action_spec.shape
    return hydra.utils.instantiate(cfg.agent)


class WorkspaceIL:
    def __init__(self, cfg):
        self.work_dir = Path.cwd()
        print(f"workspace: {self.work_dir}")

        self.cfg = cfg
        utils.set_seed_everywhere(cfg.seed)
        self.device = torch.device(cfg.device)

        dataset_iterable = hydra.utils.call(self.cfg.expert_dataset)
        self.expert_replay_loader = make_expert_replay_loader(
            dataset_iterable, self.cfg.batch_size
        )
        self.expert_replay_iter = iter(self.expert_replay_loader)

        self.logger = Logger(self.work_dir, use_tb=self.cfg.use_tb)
        self.cfg.suite.task_make_fn.max_episode_len = (
            self.expert_replay_loader.dataset._max_episode_len
        )
        self.cfg.suite.task_make_fn.max_state_dim = (
            self.expert_replay_loader.dataset._max_state_dim
        )

        task_map = {
            task_name: scene[task_name]
            for scene in self.cfg.suite.task.tasks
            for task_name in scene
        }
        self._flat_tasks = [
            (scene, task_name)
            for scene in self.cfg.suite.task.scenes
            for task_name in task_map[scene]
        ]
        self._n_tasks_total = len(self._flat_tasks)
        _ns = int(self.cfg.get("task_nshard", 1))
        _sh = int(self.cfg.get("task_shard", 0))
        if _ns > 1:
            assert 0 <= _sh < _ns, f"task_shard {_sh} out of range for {_ns}"
            assert self.cfg.get("use_official_init", False), (
                "task sharding requires use_official_init=true, otherwise each "
                "shard resamples its own initial states and the pieces are not "
                "comparable"
            )
            self._shard_indices = [i for i in range(self._n_tasks_total)
                                   if i % _ns == _sh]
            self._flat_tasks = [self._flat_tasks[i] for i in self._shard_indices]
            print(f"task shard {_sh}/{_ns}: {len(self._flat_tasks)} of "
                  f"{self._n_tasks_total} tasks")
        else:
            self._shard_indices = None
        self.task_descriptions = [None] * len(self._flat_tasks)

        first_env, first_desc = self._make_single_env(0)
        self.task_descriptions[0] = first_desc

        self.agent = make_agent(
            first_env.observation_spec(), first_env.action_spec(), cfg
        )

        self.envs_till_idx = len(self._flat_tasks)
        self.expert_replay_loader.dataset.envs_till_idx = self._n_tasks_total
        self._first_env = first_env

        self.timer = utils.Timer()
        self._global_step = 0
        self._global_episode = 0

        self.video_recorder = VideoRecorder(
            self.work_dir if self.cfg.save_video else None
        )

    def _gidx(self, env_idx):
        if getattr(self, "_shard_indices", None) is None:
            return env_idx
        return self._shard_indices[env_idx]

    def _make_single_env(self, env_idx):
        scene, task_name = self._flat_tasks[env_idx]
        tmf = self.cfg.suite.task_make_fn
        scene_properties = None
        if self.cfg.get("l2_eval", False):
            scene_properties = {
                "floor_style": self.cfg.l2_floor_style,
                "wall_style": self.cfg.l2_wall_style,
            }
        envs, descs = libero_make(
            suite=tmf.suite,
            scenes=[scene],
            tasks=[{scene: [task_name]}],
            frame_stack=tmf.frame_stack,
            action_repeat=tmf.action_repeat,
            seed=tmf.seed,
            height=tmf.height,
            width=tmf.width,
            max_episode_len=tmf.max_episode_len,
            max_state_dim=tmf.max_state_dim,
            eval=tmf.eval,
            scene_properties=scene_properties,
        )
        env = envs[0]
        if self.cfg.get("l1_eval", False):
            _apply_l1_randomization(
                env, pos_scale=self.cfg.l1_pos_scale,
                rotation_range=self.cfg.l1_rotation_range,
            )
        cps = float(self.cfg.get("pert_cam_pos_std", 0.0))
        crd = float(self.cfg.get("pert_cam_rot_deg", 0.0))
        rqs = float(self.cfg.get("pert_robot_qpos_std", 0.0))
        caz = float(self.cfg.get("pert_cam_az_deg", 0.0))
        cel = float(self.cfg.get("pert_cam_el_deg", 0.0))
        crf = float(self.cfg.get("pert_cam_rad_frac", 0.0))
        cls = float(self.cfg.get("pert_cam_lookat_std", 0.0))
        if self.cfg.get("use_official_init", False):
            holder, n_init = _install_official_init(
                env, self.cfg.suite.task.suite, task_name)
            env._official_init = holder
            print(f"  official init states: {n_init} for {task_name}")
        if cps > 0 or crd > 0 or rqs > 0 or caz or cel or crf or cls:
            _install_perturbations(
                env, cps, crd, rqs, seed=self.cfg.seed * 1000 + env_idx,
                cam_az_deg=caz, cam_el_deg=cel, cam_rad_frac=crf,
                cam_lookat_std=cls,
            )
        return env, descs[0]

    @property
    def global_step(self):
        return self._global_step

    @property
    def global_episode(self):
        return self._global_episode

    @property
    def global_frame(self):
        return self.global_step * self.cfg.suite.action_repeat

    def eval(self):
        self.agent.train(False)
        episode_rewards = []
        successes = []
        for env_idx in range(self.envs_till_idx):
            print(f"evaluating env {env_idx}")
            if env_idx == 0:
                env = self._first_env
            else:
                env, desc = self._make_single_env(env_idx)
                self.task_descriptions[env_idx] = desc
            episode, total_reward = 0, 0
            eval_until_episode = utils.Until(self.cfg.suite.num_eval_episodes)
            success = []

            while eval_until_episode(episode):
                if getattr(env, "_official_init", None) is not None:
                    env._official_init["i"] = episode
                time_step = env.reset()
                self.agent.buffer_reset()
                step = 0

                if self.cfg.prompt != None and self.cfg.prompt != "intermediate_goal":
                    prompt = self.expert_replay_loader.dataset.sample_test(self._gidx(env_idx))
                else:
                    prompt = None

                if episode == 0:
                    self.video_recorder.init(env, enabled=True)

                while not time_step.last():
                    if self.cfg.prompt == "intermediate_goal":
                        prompt = self.expert_replay_loader.dataset.sample_test(
                            self._gidx(env_idx), step
                        )
                    with torch.no_grad(), utils.eval_mode(self.agent):
                        action = self.agent.act(
                            time_step.observation,
                            prompt,
                            self.expert_replay_loader.dataset.stats,
                            step,
                            self.global_step,
                            eval_mode=True,
                        )
                    time_step = env.step(action)
                    self.video_recorder.record(env)
                    total_reward += time_step.reward
                    step += 1

                    if self.cfg.suite.name == "calvin" and time_step.reward == 1:
                        self.agent.buffer_reset()

                episode += 1
                success.append(time_step.observation["goal_achieved"])
            self.video_recorder.save(f"{self.global_frame}_env{env_idx}.mp4")
            episode_rewards.append(total_reward / episode)
            successes.append(np.mean(success))
            env.close()
            del env

        with self.logger.log_and_dump_ctx(self.global_frame, ty="eval") as log:
            gidx = (self._shard_indices
                    if getattr(self, "_shard_indices", None) is not None
                    else list(range(len(episode_rewards))))
            for env_idx, reward in enumerate(episode_rewards):
                g = gidx[env_idx]
                log(f"episode_reward_env{g}", reward)
                log(f"success_env{g}", successes[env_idx])
            log("episode_reward", np.mean(episode_rewards[: self.envs_till_idx]))
            log("success", np.mean(successes))
            log("episode_length", step * self.cfg.suite.action_repeat / episode)
            log("episode", self.global_episode)
            log("step", self.global_step)

        self.agent.train(True)

    def save_snapshot(self):
        snapshot = self.work_dir / "snapshot.pt"
        self.agent.clear_buffers()
        keys_to_save = ["timer", "_global_step", "_global_episode"]
        payload = {k: self.__dict__[k] for k in keys_to_save}
        payload.update(self.agent.save_snapshot())
        with snapshot.open("wb") as f:
            torch.save(payload, f)

        self.agent.buffer_reset()

    def load_snapshot(self, snapshots):
        with snapshots["bc"].open("rb") as f:
            payload = torch.load(f)
        agent_payload = {}
        for k, v in payload.items():
            if k not in self.__dict__:
                agent_payload[k] = v
        if "vqvae" in snapshots:
            with snapshots["vqvae"].open("rb") as f:
                payload = torch.load(f)
            agent_payload["vqvae"] = payload
        self.agent.load_snapshot(
            agent_payload, eval=True, use_ema=self.cfg.get("use_ema", False)
        )


@hydra.main(config_path="cfgs", config_name="config_eval")
def main(cfg):
    from eval import WorkspaceIL as W

    root_dir = Path.cwd()
    workspace = W(cfg)

    snapshots = {}
    bc_snapshot = Path(cfg.bc_weight)
    if not bc_snapshot.exists():
        raise FileNotFoundError(f"bc weight not found: {bc_snapshot}")
    print(f"loading bc weight: {bc_snapshot}")
    snapshots["bc"] = bc_snapshot
    workspace.load_snapshot(snapshots)

    workspace.eval()


if __name__ == "__main__":
    main()
