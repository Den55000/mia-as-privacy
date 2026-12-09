"""Export the compact data file for the audience notebook (mia_data.npz).

Run with the project venv:  ../../code/.venv/bin/python export_data.py
Needs the local copy of the sciCORE results and a GPU for the LOSS losses (section 1).
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from demo_utils import (ATTACKS, BS128, flag, load_images, load_membership, load_scores,  # noqa: E402
                        load_target_model)

N_IMAGES = 2000
member = load_membership()
S = load_scores()
S128 = load_scores(BS128, seeds=[0])
X, Y = load_images()

# Section 1: LOSS attack losses on 1,000 members + 1,000 non-members, computed here with the target model
rng = np.random.default_rng(0)
sub = np.r_[rng.choice(15000, 1000, replace=False), 15000 + rng.choice(15000, 1000, replace=False)]
net = load_target_model("cuda" if torch.cuda.is_available() else "cpu")
dev = next(net.parameters()).device
with torch.no_grad():
    loss = F.cross_entropy(net(X[sub].to(dev)), torch.tensor(Y[sub]).to(dev), reduction="none").cpu().numpy()

# Images: a random sample of members flagged by some attack/seed at 1% FPR, as uint8 (N, 32, 32, 3)
flagged = np.zeros(len(member), bool)
for a in ATTACKS:
    for s in S[a]:
        flagged |= flag(s, member, 0.01) & member
img_idx = np.sort(rng.choice(np.where(flagged)[0], N_IMAGES, replace=False))
mean = np.array([0.485, 0.456, 0.406])[:, None, None]
std = np.array([0.229, 0.224, 0.225])[:, None, None]
imgs = np.stack([np.clip(X[i].numpy() * std + mean, 0, 1).transpose(1, 2, 0) for i in img_idx])
imgs = (imgs * 255).round().astype(np.uint8)

out = os.path.join(HERE, "mia_data.npz")
np.savez_compressed(
    out,
    attacks=np.array(ATTACKS),
    member=member,
    scores=np.stack([S[a] for a in ATTACKS]).astype(np.float32),        # (attack, seed, point)
    scores_bs128=np.stack([S128[a][0] for a in ATTACKS]).astype(np.float32),
    loss_idx=sub, loss=loss.astype(np.float32),
    img_idx=img_idx, imgs=imgs, labels=Y,
)
print(f"wrote {out}: {os.path.getsize(out) / 1e6:.1f} MB")
