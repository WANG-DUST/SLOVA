import os
import einops

import numpy as np
import torch
import tqdm
from pathlib import Path
from agent.networks.utils.vqbet.vqvae import VqVae


class ActionDataset(torch.utils.data.Dataset):
    def __init__(self, actions):
        self.actions = actions

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        return self.actions[idx]


def init_vqvae(config):
    vqvae_model = VqVae(
        obs_dim=41,
        input_dim_h=1,
        input_dim_w=config["action_dim"],
        n_latent_dims=256, 
        vqvae_n_embed=16,
        vqvae_groups=2,
        eval=False,
        device=config["device"],
    )

    return vqvae_model


def pretrain_vqvae(vqvae_model, config, actions):
    from logger import Logger

    logger = Logger(Path("."), use_tb=True, mode="vqvae")

    acts = torch.as_tensor(np.asarray(actions), dtype=torch.float32,
                           device=vqvae_model.device)
    n = acts.shape[0]
    bs = config["batch_size"]

    for epoch in range(config["epochs"]):
        perm = torch.randperm(n, device=vqvae_model.device)
        for i in range(0, n, bs):
            act = acts[perm[i:i + bs]]

            (
                encoder_loss,
                vq_loss_state,
                vq_code,
                vqvae_recon_loss,
                rep_loss,
            ) = vqvae_model.vqvae_update(
                act
            )

        metrics = {
            "encoder_loss": encoder_loss,
            "vq_loss_state": vq_loss_state,
            "vqvae_recon_loss": vqvae_recon_loss,
            "loss": rep_loss,
            "n_different_codes": len(torch.unique(vq_code)),
            "n_different_combinations": len(torch.unique(vq_code, dim=0)),
        }
        logger.log_metrics(metrics, epoch, ty="train_vq")

        if epoch % config["save_every"] == 0:
            with logger.log_and_dump_ctx(epoch, ty="train_vq") as log:
                log("loss", rep_loss)
                log("step", epoch)

            state_dict = vqvae_model.state_dict()
            torch.save(state_dict, os.path.join(".", "trained_vqvae.pt"))

    return vqvae_model
