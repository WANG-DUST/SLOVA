import sys
from pathlib import Path
import numpy as np
import torch
import hydra

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import utils
from agent.networks.utils.vqbet.vqvae.vqvae import VqVae


@hydra.main(config_path="../cfgs", config_name="config")
def main(cfg):
    utils.set_seed_everywhere(cfg.seed)
    nb = int(cfg.get("pv_batches", 1600))
    ne = int(cfg.get("pv_epochs", 400))
    out = str(cfg.get("pv_out", "align_vqvae.pt"))

    ds = hydra.utils.call(cfg.expert_dataset)
    from replay_buffer import make_expert_replay_loader
    loader = make_expert_replay_loader(ds, cfg.batch_size, cfg.num_workers)
    it = iter(loader)

    chunks = []
    for i in range(nb):
        d = next(it)
        a = d["actions"] if isinstance(d, dict) else d[-1]
        a = a.float()
        a = a[:, 0] if a.dim() == 4 else a
        chunks.append(a.numpy())
        if (i + 1) % 200 == 0:
            print(f"  collected {sum(c.shape[0] for c in chunks):,} chunks")
    A = np.concatenate(chunks, 0)
    print(f"collected {A.shape} action chunks")

    m = VqVae(obs_dim=512, input_dim_h=A.shape[1], input_dim_w=A.shape[2],
              n_latent_dims=256, vqvae_n_embed=16, vqvae_groups=2,
              eval=False, device="cuda")
    acts = torch.as_tensor(A, dtype=torch.float32, device="cuda")
    n = acts.shape[0]
    bs = int(cfg.batch_size)
    for ep in range(ne):
        perm = torch.randperm(n, device="cuda")
        for i in range(0, n, bs):
            enc_l, vq_l, code, recon_l, rep_l = m.vqvae_update(acts[perm[i:i + bs]])
        if ep % 25 == 0 or ep == ne - 1:
            print(f"  epoch {ep:4d}  recon {float(recon_l):.6f}  vq {float(vq_l):.6f} "
                  f"rep {float(rep_l):.6f}  codes {len(torch.unique(code))}")
    torch.save(m.state_dict(), out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
