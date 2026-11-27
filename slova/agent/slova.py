import os
import math
import einops
import numpy as np
from collections import deque

import torch
from torch import nn
import torch.nn.functional as F

from torchvision import transforms as T

import utils
from agent.networks.rgb_modules import BaseEncoder, ResnetEncoder
from agent.networks.policy_head import (
    DeterministicHead,
    GMMHead,
    BeTHead,
    VQBeTHead,
    DiffusionHead,
)
from agent.networks.gpt import GPT, GPTConfig
from agent.networks.mlp import MLP
from agent.networks.kmeans_discretizer import KMeansDiscretizer


class Actor(nn.Module):
    def __init__(
        self,
        repr_dim,
        act_dim,
        hidden_dim,
        policy_type="gpt",
        policy_head="deterministic",
        num_feat_per_step=1,
        device="cuda",
        attn_mask="causal",
        num_queries=1,
    ):
        super().__init__()

        self._policy_type = policy_type
        self._policy_head = policy_head
        self._repr_dim = repr_dim
        self._act_dim = act_dim
        self._num_feat_per_step = num_feat_per_step
        self._num_queries = max(1, int(num_queries))

        self._action_token = nn.Parameter(torch.randn(1, 1, 1, repr_dim))

        if policy_type == "gpt":
            self._policy = GPT(
                GPTConfig(
                    block_size=65,
                    input_dim=repr_dim,
                    output_dim=hidden_dim,
                    n_layer=8,
                    n_head=4,
                    n_embd=hidden_dim,
                    dropout=0.1,
                    attn_mask=attn_mask,
                    tokens_per_step=num_feat_per_step + 1,
                    num_prompt_tokens=1,
                )
            )
        elif policy_type == "mlp":
            self._policy = nn.Sequential(
                nn.Linear(repr_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
            )

        if policy_head == "deterministic":
            self._action_head = DeterministicHead(
                hidden_dim, self._act_dim, hidden_size=hidden_dim, num_layers=2,
            )
        elif policy_head == "gmm":
            self._action_head = GMMHead(
                hidden_dim, self._act_dim, hidden_size=hidden_dim, num_layers=2
            )
        elif policy_head == "bet":
            self._action_head = BeTHead(
                hidden_dim,
                self._act_dim,
                hidden_size=hidden_dim,
                num_layers=2,
            )
        elif policy_head == "vqbet":
            self._action_head = VQBeTHead(
                hidden_dim,
                self._act_dim,
                hidden_size=hidden_dim,
                device=device,
            )
        elif policy_head == "diffusion":
            self._action_head = DiffusionHead(
                input_size=hidden_dim,
                output_size=self._act_dim // self._num_queries,
                obs_horizon=1,
                pred_horizon=self._num_queries,
                hidden_size=hidden_dim,
                num_layers=2,
                device=device,
            )

        self.apply(utils.weight_init)

    def forward(
        self,
        obs,
        num_prompt_feats,
        stddev,
        action=None,
        cluster_centers=None,
    ):
        B, T, D = obs.shape
        if self._policy_type == "mlp":
            if T * D < self._repr_dim:
                gt_num_time_steps = (
                    self._repr_dim // D - num_prompt_feats
                ) // self._num_feat_per_step
                num_repeat = (
                    gt_num_time_steps
                    - (T - num_prompt_feats) // self._num_feat_per_step
                )
                initial_obs = obs[
                    :, num_prompt_feats : num_prompt_feats + self._num_feat_per_step
                ]
                initial_obs = initial_obs.repeat(1, num_repeat, 1)
                obs = torch.cat(
                    [obs[:, :num_prompt_feats], initial_obs, obs[:, num_prompt_feats:]],
                    dim=1,
                )
                B, T, D = obs.shape
            obs = obs.view(B, 1, T * D)
            features = self._policy(obs)
        elif self._policy_type == "gpt":
            prompt = obs[:, :num_prompt_feats]
            obs = obs[:, num_prompt_feats:]
            obs = obs.view(B, -1, self._num_feat_per_step, obs.shape[-1])
            action_token = self._action_token.repeat(B, obs.shape[1], 1, 1)
            obs = torch.cat([obs, action_token], dim=-2).view(B, -1, D)
            obs = torch.cat([prompt, obs], dim=1)

            features = self._policy(obs)
            features = features[:, num_prompt_feats:]
            num_feat_per_step = self._num_feat_per_step + 1
            features = features[:, num_feat_per_step - 1 :: num_feat_per_step]

        pred_action = self._action_head(
            features,
            stddev,
            **{"cluster_centers": cluster_centers, "action_seq": action},
        )

        if action is None:
            return pred_action
        else:
            loss = self._action_head.loss_fn(
                pred_action,
                action,
                reduction="mean",
                **{"cluster_centers": cluster_centers},
            )
            loss = loss[0] if isinstance(loss, tuple) else loss

            return pred_action, loss


def random_crop_batch(imgs, pad, offsets=None, return_offsets=False):
    n, c, h, w = imgs.shape
    device = imgs.device
    padded = nn.functional.pad(imgs, (pad, pad, pad, pad), mode="replicate")
    h_pad, w_pad = h + 2 * pad, w + 2 * pad

    if offsets is None:
        tops = torch.randint(0, 2 * pad + 1, (n,), device=device)
        lefts = torch.randint(0, 2 * pad + 1, (n,), device=device)
    else:
        tops, lefts = offsets

    rows = tops.view(n, 1) + torch.arange(h, device=device).view(1, h)
    rows = rows.view(n, 1, h, 1).expand(n, c, h, w_pad)
    cropped_h = torch.gather(padded, 2, rows)

    cols = lefts.view(n, 1) + torch.arange(w, device=device).view(1, w)
    cols = cols.view(n, 1, 1, w).expand(n, c, h, w)
    out = torch.gather(cropped_h, 3, cols)
    return (out, (tops, lefts)) if return_offsets else out


def _warmup_cosine_lr_lambda(step, warmup_steps, num_train_steps, min_lr_ratio):
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    if num_train_steps <= warmup_steps:
        return 1.0
    progress = min(1.0, (step - warmup_steps) / (num_train_steps - warmup_steps))
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return min_lr_ratio + (1 - min_lr_ratio) * cosine


class WeightEMA:
    def __init__(self, modules: dict, decay=0.9999):
        self.decay = decay
        self.modules = modules
        self.shadow = {
            name: {k: v.detach().clone() for k, v in m.state_dict().items()}
            for name, m in modules.items()
        }

    @torch.no_grad()
    def update(self):
        for name, m in self.modules.items():
            for k, v in m.state_dict().items():
                shadow_v = self.shadow[name][k]
                if v.dtype.is_floating_point:
                    shadow_v.mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
                else:
                    shadow_v.copy_(v)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        self.shadow = sd


class BCAgent:
    def __init__(
        self,
        obs_shape,
        action_shape,
        device,
        lr,
        hidden_dim,
        stddev_schedule,
        stddev_clip,
        use_tb,
        augment,
        obs_type,
        encoder_type,
        policy_type,
        policy_head,
        pixel_keys,
        proprio_key,
        feature_key,
        use_proprio,
        train_encoder,
        norm,
        history,
        history_len,
        eval_history_len,
        separate_encoders,
        temporal_agg,
        max_episode_len,
        num_queries,
        prompt,
        use_language,
        film,
        use_lr_schedule=False,
        warmup_steps=5000,
        num_train_steps=None,
        lr_min_ratio=0.1,
        use_policy_ema=False,
        ema_decay=0.9999,
        use_random_crop=False,
        crop_pad=8,
        align_coef=0.0,
        align_temp=0.07,
        align_action_enc="vqvae",
        align_vqvae_ckpt=None,
        attn_mask="causal",
        language_dim=384,
    ):
        self.device = device
        self.lr = lr
        self.hidden_dim = hidden_dim
        self.stddev_schedule = stddev_schedule
        self.stddev_clip = stddev_clip
        self.use_tb = use_tb
        self.augment = augment
        self.use_lr_schedule = use_lr_schedule
        self.warmup_steps = warmup_steps
        self.num_train_steps = num_train_steps
        self.lr_min_ratio = lr_min_ratio
        self.use_policy_ema = use_policy_ema
        self.ema_decay = ema_decay
        self.use_random_crop = use_random_crop
        self.crop_pad = crop_pad
        self.obs_type = obs_type
        self.encoder_type = encoder_type
        self.policy_head = policy_head
        self.use_proprio = use_proprio if obs_type == "pixels" else False
        self.align_coef = align_coef
        self.align_temp = align_temp
        self.align_vqvae_ckpt = align_vqvae_ckpt
        self.align_action_enc = align_action_enc
        self.norm = norm
        self.train_encoder = train_encoder
        self.history_len = history_len if history else 1
        self.eval_history_len = eval_history_len if history else 1
        self.separate_encoders = separate_encoders
        self.use_language = use_language
        self.language_proj_type = "mlp"
        self.prompt = prompt
        self.film = film

        self.language_fusion = "none" if not self.use_language else "film"
        self.language_dim = language_dim
        self.lang_repr_dim = 512

        self._act_dim = action_shape[0]

        if obs_type == "pixels":
            self.pixel_keys = pixel_keys
            self.proprio_key = proprio_key
        else:
            self.feature_key = feature_key

        self.temporal_agg = temporal_agg
        self.max_episode_len = max_episode_len
        self.num_queries = num_queries if self.temporal_agg else 1

        if obs_type == "features":
            num_feat_per_step = 1
        elif obs_type == "pixels":
            num_feat_per_step = len(self.pixel_keys)
            if use_proprio:
                num_feat_per_step += 1

        if obs_type == "pixels":
            if use_proprio:
                proprio_shape = obs_shape[self.proprio_key]
            obs_shape = obs_shape[self.pixel_keys[0]]
        else:
            obs_shape = obs_shape[self.feature_key]

        model_size = 0

        if obs_type == "pixels":
            if self.separate_encoders:
                self.encoder = {}
            if self.encoder_type == "base":
                if self.separate_encoders:
                    for key in self.pixel_keys:
                        self.encoder[key] = BaseEncoder(obs_shape).to(device)
                        self.repr_dim = self.encoder[key].repr_dim
                        model_size += sum(
                            p.numel()
                            for p in self.encoder[key].parameters()
                            if p.requires_grad
                        )
                else:
                    self.encoder = BaseEncoder(obs_shape).to(device)
                    self.repr_dim = self.encoder.repr_dim
                    model_size += sum(
                        p.numel() for p in self.encoder.parameters() if p.requires_grad
                    )
            elif self.encoder_type == "resnet":
                if self.separate_encoders:
                    for key in self.pixel_keys:
                        self.encoder[key] = ResnetEncoder(
                            obs_shape,
                            512,
                            language_dim=self.lang_repr_dim,
                            language_fusion=self.language_fusion,
                        ).to(device)
                        model_size += sum(
                            p.numel()
                            for p in self.encoder[key].parameters()
                            if p.requires_grad
                        )
                else:
                    self.encoder = ResnetEncoder(
                        obs_shape,
                        512,
                        language_dim=self.lang_repr_dim,
                        language_fusion=self.language_fusion,
                    ).to(device)
                    model_size += sum(
                        p.numel() for p in self.encoder.parameters() if p.requires_grad
                    )
                self.repr_dim = 512
            elif self.encoder_type == "patch":
                pass
        else:
            self.encoder = MLP(obs_shape[0], hidden_channels=[512, 512]).to(device)
            model_size += sum(
                p.numel() for p in self.encoder.parameters() if p.requires_grad
            )
            self.repr_dim = 512

        if self.use_language:
            if self.language_proj_type == "mlp":
                self.language_projector = MLP(
                    self.language_dim,
                    hidden_channels=[self.lang_repr_dim, self.lang_repr_dim],
                ).to(device)
            else:
                self.language_projector = nn.Identity()
            self.language_projector.apply(utils.weight_init)
            model_size += sum(
                p.numel()
                for p in self.language_projector.parameters()
                if p.requires_grad
            )

        if use_proprio:
            self.proprio_projector = MLP(
                proprio_shape[0], hidden_channels=[self.repr_dim, self.repr_dim]
            ).to(device)
            self.proprio_projector.apply(utils.weight_init)
            model_size += sum(
                p.numel()
                for p in self.proprio_projector.parameters()
                if p.requires_grad
            )

        if policy_type == "mlp":
            repr_mult_factor = len(self.pixel_keys) if obs_type == "pixels" else 1
            if use_proprio:
                repr_mult_factor += 1
            if history:
                repr_mult_factor *= self.history_len
            if self.use_language:
                repr_mult_factor += 1
        else:
            repr_mult_factor = 1

        if self.policy_head == "bet":
            nbins = 64
            niters = 200
            self.discretizer = KMeansDiscretizer(num_bins=nbins, kmeans_iters=niters)
        else:
            self.discretizer = None

        action_dim = (
            self._act_dim * self.num_queries if self.temporal_agg else self._act_dim
        )
        self.actor = Actor(
            self.repr_dim * repr_mult_factor,
            action_dim,
            hidden_dim,
            policy_type,
            self.policy_head,
            num_feat_per_step,
            device,
            attn_mask=attn_mask,
            num_queries=self.num_queries,
        ).to(device)
        model_size += sum(p.numel() for p in self.actor.parameters() if p.requires_grad)

        if self.train_encoder:
            if self.separate_encoders:
                params = []
                for key in self.pixel_keys:
                    params += list(self.encoder[key].parameters())
            else:
                params = list(self.encoder.parameters())
            self.encoder_opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        if self.use_proprio:
            self.proprio_opt = torch.optim.AdamW(
                self.proprio_projector.parameters(), lr=lr, weight_decay=1e-4
            )
        if self.use_language:
            self.language_opt = torch.optim.AdamW(
                self.language_projector.parameters(), lr=lr, weight_decay=1e-4
            )
        self.align_vqvae = None
        self.align_rand_proj = None
        if self.align_coef > 0:
            from agent.networks.utils.vqbet.vqvae.vqvae import VqVae
            _rng = torch.get_rng_state()
            try:
                self.align_vqvae = VqVae(
                    obs_dim=self.repr_dim,
                    input_dim_h=self.num_queries,
                    input_dim_w=self._act_dim,
                    n_latent_dims=256, vqvae_n_embed=16, vqvae_groups=2,
                    eval=self.align_vqvae_ckpt is not None, device=device,
                    load_dir=self.align_vqvae_ckpt,
                )
                d_vis = self.repr_dim * len(self.pixel_keys)
                self.align_gq = nn.Sequential(
                    nn.Linear(256, 256), nn.ReLU(inplace=True), nn.Linear(256, 128)
                ).to(device)
                self.align_gk = nn.Sequential(
                    nn.Linear(d_vis, 256), nn.ReLU(inplace=True), nn.Linear(256, 128)
                ).to(device)
                if self.align_action_enc == "random":
                    self.align_rand_proj = nn.Linear(
                        self.num_queries * self._act_dim, 256, bias=False
                    ).to(device)
                    for _p in self.align_rand_proj.parameters():
                        _p.requires_grad_(False)
                elif self.align_action_enc != "vqvae":
                    raise NotImplementedError(
                        f"unknown align_action_enc: {self.align_action_enc}")
            finally:
                torch.set_rng_state(_rng)
            self.align_opt = torch.optim.AdamW(
                list(self.align_gq.parameters()) + list(self.align_gk.parameters()),
                lr=lr, weight_decay=1e-4,
            )

        self.actor_opt = torch.optim.AdamW(
            self.actor.parameters(), lr=lr, weight_decay=1e-4
        )

        if self.use_lr_schedule:
            assert self.num_train_steps is not None, (
                "num_train_steps must be set when use_lr_schedule=True"
            )
            self._build_lr_schedulers()

        if obs_type == "pixels" and self.norm:
            if self.encoder_type == "small":
                MEAN = torch.tensor([0.0, 0.0, 0.0])
                STD = torch.tensor([1.0, 1.0, 1.0])
            elif self.encoder_type == "resnet" or self.norm:
                MEAN = torch.tensor([0.485, 0.456, 0.406])
                STD = torch.tensor([0.229, 0.224, 0.225])
            self.customAug = T.Compose([T.Normalize(mean=MEAN, std=STD)])

        if obs_type == "pixels" and self.augment:
            self.test_aug = T.Compose([T.ToPILImage(), T.ToTensor()])

        if self.use_policy_ema:
            ema_modules = {"actor": self.actor}
            if self.separate_encoders:
                for key in self.pixel_keys:
                    ema_modules[f"encoder_{key}"] = self.encoder[key]
            else:
                ema_modules["encoder"] = self.encoder
            if self.use_proprio:
                ema_modules["proprio_projector"] = self.proprio_projector
            if self.use_language:
                ema_modules["language_projector"] = self.language_projector
            self.policy_ema = WeightEMA(ema_modules, decay=self.ema_decay)

        self.train()
        self.buffer_reset()

    def _build_lr_schedulers(self):
        lr_lambda = lambda step: _warmup_cosine_lr_lambda(
            step, self.warmup_steps, self.num_train_steps, self.lr_min_ratio
        )
        if self.train_encoder:
            self.encoder_sched = torch.optim.lr_scheduler.LambdaLR(
                self.encoder_opt, lr_lambda
            )
        if self.obs_type == "pixels" and self.use_proprio:
            self.proprio_sched = torch.optim.lr_scheduler.LambdaLR(
                self.proprio_opt, lr_lambda
            )
        if self.use_language:
            self.language_sched = torch.optim.lr_scheduler.LambdaLR(
                self.language_opt, lr_lambda
            )
        self.actor_sched = torch.optim.lr_scheduler.LambdaLR(self.actor_opt, lr_lambda)

    def __repr__(self):
        return "bc"

    def train(self, training=True):
        self.training = training
        if training:
            if self.separate_encoders:
                for key in self.pixel_keys:
                    if self.train_encoder:
                        self.encoder[key].train(training)
                    else:
                        self.encoder[key].eval()
            else:
                if self.train_encoder:
                    self.encoder.train(training)
                else:
                    self.encoder.eval()
            if self.use_language:
                self.language_projector.train(training)
            if self.obs_type == "pixels" and self.use_proprio:
                self.proprio_projector.train(training)
            self.actor.train(training)
        else:
            if self.separate_encoders:
                for key in self.pixel_keys:
                    self.encoder[key].eval()
            else:
                self.encoder.eval()
            if self.use_language:
                self.language_projector.eval()
            if self.obs_type == "pixels" and self.use_proprio:
                self.proprio_projector.eval()
            self.actor.eval()

    def buffer_reset(self):
        if self.obs_type == "pixels":
            self.observation_buffer = {}
            for key in self.pixel_keys:
                self.observation_buffer[key] = deque(maxlen=self.eval_history_len)
            if self.use_proprio:
                self.proprio_buffer = deque(maxlen=self.eval_history_len)
        else:
            self.observation_buffer = deque(maxlen=self.eval_history_len)

        if self.temporal_agg:
            self.all_time_actions = torch.zeros(
                [
                    self.max_episode_len,
                    self.max_episode_len + self.num_queries,
                    self._act_dim,
                ]
            ).to(self.device)
    def clear_buffers(self):
        del self.observation_buffer
        if self.obs_type == "pixels" and self.use_proprio:
            del self.proprio_buffer
        if self.temporal_agg:
            del self.all_time_actions

    def discretize(self, actions, preprocess):
        print("Discretizing actions ...")
        reshaped_actions = []
        for action in actions:
            action = preprocess["actions"](action)
            action = np.lib.stride_tricks.sliding_window_view(
                action,
                (self.num_queries, action.shape[-1]),
            )[:, 0]
            action = einops.rearrange(action, "n t a -> n (t a)")
            reshaped_actions.extend(action)
        reshaped_actions = np.array(reshaped_actions)

        if self.policy_head == "bet":
            actions = torch.as_tensor(reshaped_actions, device="cpu").float()
            self.discretizer.fit(actions)
            self._cluster_centers = self.discretizer.bin_centers.float().to(self.device)
        elif self.policy_head == "vqbet":
            config = {
                "epochs": 2001,
                "batch_size": 2048,
                "save_every": 50,
            }
            self.actor._action_head.discretize(config, reshaped_actions)

        print("Discretization complete.")

    def reinit_optimizers(self):
        if self.train_encoder:
            if self.separate_encoders:
                params = []
                for key in self.pixel_keys:
                    params += list(self.encoder[key].parameters())
            else:
                params = list(self.encoder.parameters())
            self.encoder_opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-4)
        if self.use_proprio:
            self.proprio_opt = torch.optim.AdamW(
                self.proprio_projector.parameters(), lr=self.lr, weight_decay=1e-4
            )
        if self.use_language:
            self.language_opt = torch.optim.AdamW(
                self.language_projector.parameters(), lr=self.lr, weight_decay=1e-4
            )
        params = list(self.actor.parameters())
        self.actor_opt = torch.optim.AdamW(
            self.actor.parameters(), lr=self.lr, weight_decay=1e-4
        )

        if self.use_lr_schedule:
            assert self.num_train_steps is not None, (
                "num_train_steps must be set when use_lr_schedule=True"
            )
            self._build_lr_schedulers()

    def act(self, obs, prompt, norm_stats, step, global_step, eval_mode=False):
        if norm_stats is not None:
            pre_process = lambda s_qpos: (
                s_qpos - norm_stats[self.proprio_key]["min"]
            ) / (
                norm_stats[self.proprio_key]["max"]
                - norm_stats[self.proprio_key]["min"]
                + 1e-5
            )
            post_process = (
                lambda a: a
                * (norm_stats["actions"]["max"] - norm_stats["actions"]["min"])
                + norm_stats["actions"]["min"]
            )

        if self.use_language:
            key = self.pixel_keys[0] if self.obs_type == "pixels" else self.feature_key
            repeat_len = (
                min(len(self.observation_buffer[key]) + 1, self.eval_history_len)
                if self.obs_type == "pixels"
                else min(len(self.observation_buffer) + 1, self.eval_history_len)
            )
            lang_features = (
                torch.as_tensor(prompt["task_emb"], device=self.device)
                .float()[None].repeat(repeat_len, 1)
            )
            lang_features = self.language_projector(lang_features)
        else:
            lang_features = None

        if self.obs_type == "pixels":
            features = []
            for key in self.pixel_keys:
                self.observation_buffer[key].append(
                    self.test_aug(obs[key].transpose(1, 2, 0)).numpy()
                )
                pixels = torch.as_tensor(
                    np.array(self.observation_buffer[key]), device=self.device
                ).float()
                pixels = self.customAug(pixels / 255.0) if self.norm else pixels
                lang = lang_features if self.film else None
                pixels = (
                    self.encoder[key](pixels, lang=lang)
                    if self.separate_encoders
                    else self.encoder(pixels, lang=lang)
                )
                features.append(pixels)
            if self.use_proprio:
                obs[self.proprio_key] = pre_process(obs[self.proprio_key])
                self.proprio_buffer.append(obs[self.proprio_key])
                proprio = torch.as_tensor(
                    np.array(self.proprio_buffer), device=self.device
                ).float()
                proprio = self.proprio_projector(proprio)
                features.append(proprio)
            features = torch.cat(features, dim=-1).view(-1, self.repr_dim)
        else:
            self.observation_buffer.append(obs[self.feature_key])
            features = torch.as_tensor(
                np.array(self.observation_buffer), device=self.device
            ).float()
            features = self.encoder(features)

        prompt_features = []
        if self.use_language:
            prompt_features.append(lang_features[-1:])
        if self.prompt not in [None, "text", "one_hot"]:
            if self.use_language:
                prompt_lang_features = lang_features[-1:]
                reshape_lang = True
            else:
                prompt_lang_features = None

            if self.obs_type == "pixels":
                for key in self.pixel_keys:
                    pixel = torch.as_tensor(
                        prompt[f"prompt_{key}"], device=self.device
                    ).float()
                    shape = pixel.shape
                    if self.use_language and reshape_lang:
                        prompt_lang_features = prompt_lang_features.repeat(shape[0], 1)
                        reshape_lang = False
                    pixel = self.customAug(pixel / 255.0) if self.norm else pixel
                    pixel = (
                        self.encoder[key](pixel, lang=prompt_lang_features)
                        if self.separate_encoders
                        else self.encoder(pixel, lang=prompt_lang_features)
                    )
                    prompt_features.append(pixel)
                if self.use_proprio:
                    proprio = torch.as_tensor(
                        prompt[f"prompt_{self.proprio_key}"], device=self.device
                    ).float()
                    proprio = self.proprio_projector(proprio)
                    prompt_features.append(proprio)
            else:
                prompt_feat = torch.as_tensor(
                    prompt[f"prompt_{self.feature_key}"], device=self.device
                ).float()
                prompt_feat = self.encoder(prompt_feat)
                prompt_features.append(prompt_feat)
        num_prompt_feats = len(prompt_features)
        if num_prompt_feats > 0:
            prompt_features = torch.cat(prompt_features, dim=-1).view(-1, self.repr_dim)
            features = torch.cat([prompt_features, features], dim=0)

        if os.environ.get("SLOVA_EGO_DUMP"):
            import numpy as _np
            d = os.environ["SLOVA_EGO_DUMP"]
            os.makedirs(d, exist_ok=True)
            n = len(os.listdir(d))
            _np.save(os.path.join(d, f"{n:05d}.npy"),
                     _np.asarray(obs["pixels_egocentric"]))

        kwargs = {}
        if self.policy_head == "bet":
            kwargs["cluster_centers"] = self._cluster_centers

        stddev = utils.schedule(self.stddev_schedule, global_step)
        action = self.actor(
            features.unsqueeze(0),
            num_prompt_feats,
            stddev,
            **kwargs,
        )

        if self.policy_head == "bet":
            _, offset, base_action = action
            action = base_action + offset
        elif self.policy_head == "vqbet":
            action = action["predicted_action"]
        elif self.policy_head == "diffusion":
            action = action[0]
        else:
            if eval_mode:
                action = action.mean
            else:
                action = action.sample()

        if self.temporal_agg:
            action = action.view(-1, self.num_queries, self._act_dim)
            self.all_time_actions[[step], step : step + self.num_queries] = action[-1:]
            actions_for_curr_step = self.all_time_actions[:, step]
            actions_populated = torch.all(actions_for_curr_step != 0, axis=1)
            actions_for_curr_step = actions_for_curr_step[actions_populated]
            n = len(actions_for_curr_step)
            w = np.exp(-0.01 * np.arange(n))
            w = w / w.sum()
            w = torch.from_numpy(w).to(self.device).unsqueeze(dim=1)
            action = (actions_for_curr_step * w).sum(dim=0, keepdim=True)

            out = action.cpu().numpy()[0]
            return post_process(out) if norm_stats is not None else out
        else:
            if norm_stats is not None:
                return post_process(action.cpu().numpy()[0, -1])
            return action.cpu().numpy()[0, -1, :]

    def update(self, expert_replay_iter, step, update=True):
        metrics = dict()

        batch = next(expert_replay_iter)
        data = utils.to_torch(batch, self.device)
        action = data["actions"].float()

        if self.use_language:
            lang_features = (
                data["task_emb"].float()[:, None].repeat(1, self.history_len, 1)
            )
            lang_features = self.language_projector(lang_features)
            lang_features = einops.rearrange(lang_features, "b t d -> (b t) d")
        else:
            lang_features = None

        if self.obs_type == "pixels":
            align_vis = []
            features = []
            for key in self.pixel_keys:
                pixel = data[key].float()
                shape = pixel.shape
                pixel = einops.rearrange(pixel, "b t c h w -> (b t) c h w")
                if self.use_random_crop:
                    pixel = random_crop_batch(pixel, self.crop_pad)
                pixel = self.customAug(pixel / 255.0) if self.norm else pixel
                lang = lang_features if self.film else None
                if self.train_encoder:
                    pixel = (
                        self.encoder[key](pixel, lang=lang)
                        if self.separate_encoders
                        else self.encoder(pixel, lang=lang)
                    )
                else:
                    with torch.no_grad():
                        pixel = (
                            self.encoder[key](pixel, lang=lang)
                            if self.separate_encoders
                            else self.encoder(pixel, lang=lang)
                        )
                if self.align_vqvae is not None:
                    align_vis.append(pixel)
                pixel = einops.rearrange(pixel, "(b t) d -> b t d", t=shape[1])
                features.append(pixel)
            if self.use_proprio:
                proprio = data[self.proprio_key].float()
                proprio = self.proprio_projector(proprio)
                features.append(proprio)

            align_loss = None
            if self.align_vqvae is not None:
                act_chunk = action[:, 0] if action.dim() == 4 else action
                if self.align_rand_proj is None and self.align_vqvae_ckpt is None:
                    self.align_vqvae.vqvae_update(act_chunk.detach())
                with torch.no_grad():
                    if self.align_rand_proj is not None:
                        x_i = self.align_rand_proj(
                            act_chunk.detach().reshape(act_chunk.shape[0], -1).float())
                    else:
                        a_in = act_chunk.detach() / self.align_vqvae.act_scale
                        a_in = self.align_vqvae.preprocess(a_in)
                        x_i = self.align_vqvae.encoder(a_in)
                y_i = torch.cat(align_vis, dim=-1)
                q = F.normalize(self.align_gq(x_i.float()), dim=-1)
                k = F.normalize(self.align_gk(y_i), dim=-1)
                logits = q @ k.t() / self.align_temp
                lbl = torch.arange(logits.shape[0], device=logits.device)
                align_loss = 0.5 * (
                    F.cross_entropy(logits, lbl) + F.cross_entropy(logits.t(), lbl)
                )

            features = torch.cat(features, dim=-1).view(
                action.shape[0], -1, self.repr_dim
            )
        else:
            features = data[self.feature_key].float()
            shape = features.shape
            if self.train_encoder:
                features = self.encoder(features)
            else:
                with torch.no_grad():
                    features = self.encoder(features)

        prompt_features = []
        if self.use_language:
            lang_features = einops.rearrange(
                lang_features, "(b t) d -> b t d", t=shape[1]
            )
            prompt_features.append(lang_features[:, -1:])
        if self.prompt not in [None, "text", "one_hot"]:
            if self.use_language:
                prompt_lang_features = lang_features[:, -1:]
                reshape_lang = True
            else:
                prompt_lang_features = None

            if self.obs_type == "pixels":
                for key in self.pixel_keys:
                    pixel = data[f"prompt_{key}"].float()
                    shape = pixel.shape
                    if self.use_language and reshape_lang:
                        prompt_lang_features = prompt_lang_features.repeat(
                            1, shape[1], 1
                        )
                        prompt_lang_features = einops.rearrange(
                            prompt_lang_features, "b t d -> (b t) d"
                        )
                        reshape_lang = False
                    pixel = einops.rearrange(pixel, "b t c h w -> (b t) c h w")
                    pixel = self.customAug(pixel / 255.0) if self.norm else pixel
                    if self.train_encoder:
                        pixel = (
                            self.encoder[key](pixel, lang=prompt_lang_features)
                            if self.separate_encoders
                            else self.encoder(pixel, lang=prompt_lang_features)
                        )
                    else:
                        with torch.no_grad():
                            pixel = (
                                self.encoder[key](pixel, lang=prompt_lang_features)
                                if self.separate_encoders
                                else self.encoder(pixel, lang=prompt_lang_features)
                            )
                    pixel = einops.rearrange(pixel, "(b t) d -> b t d", t=shape[1])
                    prompt_features.append(pixel)
                if self.use_proprio:
                    proprio = data[f"prompt_{self.proprio_key}"].float()
                    proprio = self.proprio_projector(proprio)
                    prompt_features.append(proprio)
            else:
                prompt_feat = data[f"prompt_{self.feature_key}"].float()
                if self.train_encoder:
                    prompt_feat = self.encoder(prompt_feat)
                else:
                    with torch.no_grad():
                        prompt_feat = self.encoder(prompt_feat)
                prompt_features.append(prompt_feat)
        num_prompt_feats = len(prompt_features) if len(prompt_features) > 0 else 0
        if num_prompt_feats > 0:
            prompt_features = torch.cat(prompt_features, dim=-1).view(
                action.shape[0], -1, self.repr_dim
            )
            features = torch.cat([prompt_features, features], dim=1)

        if self.temporal_agg:
            action = einops.rearrange(action, "b t1 t2 d -> b t1 (t2 d)")

        kwargs = {}
        if self.policy_head == "bet":
            kwargs["cluster_centers"] = self._cluster_centers

        if update:
            stddev = utils.schedule(self.stddev_schedule, step)
            _, actor_loss = self.actor(
                features, num_prompt_feats, stddev, action, **kwargs
            )

            if self.train_encoder:
                self.encoder_opt.zero_grad(set_to_none=True)
            if self.obs_type == "pixels" and self.use_proprio:
                self.proprio_opt.zero_grad(set_to_none=True)
            if self.use_language:
                self.language_opt.zero_grad(set_to_none=True)
            self.actor_opt.zero_grad(set_to_none=True)
            total = actor_loss["actor_loss"]
            if align_loss is not None:
                self.align_opt.zero_grad(set_to_none=True)
                total = total + self.align_coef * align_loss
                metrics["align_loss"] = align_loss.item()
            total.backward()
            if align_loss is not None:
                self.align_opt.step()
            if self.train_encoder:
                self.encoder_opt.step()
            if self.obs_type == "pixels" and self.use_proprio:
                self.proprio_opt.step()
            if self.use_language:
                self.language_opt.step()
            self.actor_opt.step()

            if self.use_lr_schedule:
                if self.train_encoder:
                    self.encoder_sched.step()
                if self.obs_type == "pixels" and self.use_proprio:
                    self.proprio_sched.step()
                if self.use_language:
                    self.language_sched.step()
                self.actor_sched.step()

            if self.use_policy_ema:
                self.policy_ema.update()

            if self.policy_head == "diffusion" and step % 10 == 0:
                self.actor._action_head.net.ema_step()

            if self.use_tb:
                for key, value in actor_loss.items():
                    metrics[key] = value.item()

            return metrics

        else:
            stddev = utils.schedule(self.stddev_schedule, step)
            pred_action, actor_loss = self.actor(
                features, num_prompt_feats, stddev, action, **kwargs
            )

            if self.use_tb:
                for key, value in actor_loss.items():
                    metrics[key] = value.item()
            metrics["gt_action"] = action.cpu().numpy()
            if self.policy_head == "bet":
                _, offset, base_action = pred_action
                pred_action = base_action + offset
            elif self.policy_head == "vqbet":
                pred_action = pred_action["predicted_action"]
            elif self.policy_head == "diffusion":
                pred_action = pred_action[0]
            else:
                pred_action = pred_action.mean
            metrics["pred_action"] = pred_action.cpu().numpy()

            return metrics

    def save_snapshot(self):
        model_keys = ["actor", "encoder"]
        opt_keys = ["actor_opt"]
        if self.train_encoder:
            opt_keys += ["encoder_opt"]
        if self.obs_type == "pixels" and self.use_proprio:
            model_keys += ["proprio_projector"]
            opt_keys += ["proprio_opt"]
        if self.use_language:
            model_keys += ["language_projector"]
            opt_keys += ["language_opt"]
        payload = {
            k: self.__dict__[k].state_dict() for k in model_keys if k != "encoder"
        }
        if "encoder" in model_keys:
            if self.separate_encoders:
                for key in self.pixel_keys:
                    payload[f"encoder_{key}"] = self.encoder[key].state_dict()
            else:
                payload["encoder"] = self.encoder.state_dict()
        payload.update({k: self.__dict__[k] for k in opt_keys})

        if self.use_policy_ema:
            payload["policy_ema"] = self.policy_ema.state_dict()

        if self.policy_head == "bet":
            payload["cluster_centers"] = self._cluster_centers
        elif self.policy_head == "vqbet":
            payload["vqvae"] = self.actor._action_head._vqvae_model.state_dict()

        others = [
            "use_proprio",
            "use_language",
            "max_episode_len",
        ]
        payload.update({k: self.__dict__[k] for k in others})
        return payload

    def load_snapshot(self, payload, eval=False, load_opt=False, use_ema=False):
        model_keys = ["actor", "encoder"]
        if self.obs_type == "pixels" and self.use_proprio:
            model_keys += ["proprio_projector"]
        if self.use_language:
            model_keys += ["language_projector"]
        for k in model_keys:
            if k == "encoder" and self.separate_encoders:
                for key in self.pixel_keys:
                    self.encoder[key].load_state_dict(payload[f"encoder_{key}"])
            else:
                self.__dict__[k].load_state_dict(payload[k])

        if use_ema:
            assert "policy_ema" in payload, (
                "use_ema=True but checkpoint has no saved EMA weights "
                "(agent must be trained with use_policy_ema=True)"
            )
            ema_shadow = payload["policy_ema"]
            self.actor.load_state_dict(ema_shadow["actor"])
            if self.separate_encoders:
                for key in self.pixel_keys:
                    self.encoder[key].load_state_dict(ema_shadow[f"encoder_{key}"])
            else:
                self.encoder.load_state_dict(ema_shadow["encoder"])
            if self.obs_type == "pixels" and self.use_proprio:
                self.proprio_projector.load_state_dict(ema_shadow["proprio_projector"])
            if self.use_language:
                self.language_projector.load_state_dict(
                    ema_shadow["language_projector"]
                )

        if self.policy_head == "bet":
            assert "cluster_centers" in payload
            self._cluster_centers = payload["cluster_centers"]
        elif self.policy_head == "vqbet":
            assert "vqvae" in payload
            self.actor._action_head._vqvae_model.load_state_dict(payload["vqvae"])

        if eval:
            self.train(False)
            return

        if not load_opt:
            self.reinit_optimizers()
        else:
            opt_keys = ["actor_opt"]
            if self.train_encoder:
                opt_keys += ["encoder_opt"]
            if self.obs_type == "pixels" and self.use_proprio:
                opt_keys += ["proprio_opt"]
            if self.use_language:
                opt_keys += ["language_opt"]
            for k in opt_keys:
                self.__dict__[k] = payload[k]
        self.train(True)
