"""Keep only the model weights of a Lightning checkpoint (drops optimizer, scheduler, loop and
callback states and the training config). The result can be passed to main.py as general.ckpt_path
for validation and testing.

Usage: python tools/strip_checkpoint.py <input.ckpt> <output.ckpt>
"""
import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
ckpt = torch.load(src, map_location="cpu")
slim = {k: ckpt[k] for k in ("state_dict", "epoch", "global_step", "pytorch-lightning_version")}
torch.save(slim, dst)
print(f"{src} -> {dst}: {len(slim['state_dict'])} tensors, epoch {slim['epoch']}, step {slim['global_step']}")
