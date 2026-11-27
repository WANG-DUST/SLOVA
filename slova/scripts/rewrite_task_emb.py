import argparse, re, sys
from pathlib import Path
import numpy as np
import h5py

H5 = Path("/path/to/data_root/expert_demos/libero/libero_90")
BDDL = Path("/path/to/LIBERO/libero/libero/bddl_files/libero_90")


def language_of(task):
    s = (BDDL / f"{task}.bddl").read_text()
    return re.search(r"\(:language\s+(.*?)\)", s, re.S).group(1).strip()


def encode(texts, which):
    if which == "minilm":
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2").encode(
            texts, convert_to_numpy=True).astype(np.float32)
    if which == "clip":
        import torch
        from transformers import CLIPTokenizer, CLIPTextModel
        tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        mdl = CLIPTextModel.from_pretrained(
            "openai/clip-vit-base-patch32", use_safetensors=True).eval()
        with torch.no_grad():
            b = tok(texts, padding=True, truncation=True, max_length=77,
                    return_tensors="pt")
            return mdl(**b).pooler_output.numpy().astype(np.float32)
    raise ValueError(which)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["minilm", "clip"])
    ap.add_argument("--backup")
    ap.add_argument("--restore")
    a = ap.parse_args()
    files = sorted(H5.glob("*.h5"))
    print(f"{len(files)} h5 files")

    if a.restore:
        z = np.load(a.restore)
        for f in files:
            e = z[f.stem]
            with h5py.File(f, "a") as g:
                del g["task_emb"]
                g.create_dataset("task_emb", data=e)
        print(f"restored {len(files)} task_emb from {a.restore} (dim {e.shape})")
        return

    if a.backup:
        old = {}
        for f in files:
            with h5py.File(f, "r") as g:
                old[f.stem] = np.asarray(g["task_emb"][()])
        np.savez_compressed(a.backup, **old)
        print(f"backed up {len(old)} task_emb -> {a.backup} "
              f"(dim {next(iter(old.values())).shape})")

    texts = [language_of(f.stem) for f in files]
    E = encode(texts, a.encoder)
    print(f"encoded with {a.encoder}: {E.shape}")
    def cd(i, j):
        x, y = E[i] / np.linalg.norm(E[i]), E[j] / np.linalg.norm(E[j])
        return 1 - float(x @ y)
    idx = {f.stem: i for i, f in enumerate(files)}
    for p, q in (("KITCHEN_SCENE2_stack_the_black_bowl_at_the_front_on_the_black_bowl_in_the_middle",
                  "KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl"),
                 ("LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray",
                  "LIVING_ROOM_SCENE4_stack_the_right_bowl_on_the_left_bowl_and_place_them_in_the_tray")):
        print(f"  d({p[:28]}..., {q[:28]}...) = {cd(idx[p], idx[q]):.5f}")
    for f, e in zip(files, E):
        with h5py.File(f, "a") as g:
            del g["task_emb"]
            g.create_dataset("task_emb", data=e)
    print(f"wrote {len(files)} task_emb (dim {E.shape[1]})")


if __name__ == "__main__":
    main()
