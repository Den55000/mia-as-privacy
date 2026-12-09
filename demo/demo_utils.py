"""Helpers for the live demo notebook (mia_demo.ipynb).

Everything here works on the saved attack scores from the sciCORE runs, so the
demo needs no network, no cluster and (except for step 1) no GPU.
"""
import os
import pickle
import sys
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "scicore", "mia_data_NOBACKUP")
STD = os.path.join(DATA, "miae_standard_exp")      # target trained at batch size 512 (authors' setting)
BS128 = os.path.join(DATA, "miae_bs128_exp")       # same split, target trained at batch size 128

DATASET, ARCH = "cifar10", "resnet56"
SEEDS = list(range(16))
# The four attacks of the paper's Table 1 (LOSS and Aug have heavily tied scores
# at low FPR, Class-NN is weak; they are left out to keep the demo readable).
ATTACKS = ["lira", "reference", "losstraj", "calibration"]
NAMES = {"lira": "LiRA", "reference": "Reference", "losstraj": "Loss trajectory",
         "calibration": "Calibration", "yeom": "LOSS", "shokri": "Class-NN", "aug": "Aug"}
COLORS = {"lira": "#d62728", "reference": "#e377c2", "losstraj": "#1f77b4", "calibration": "#8c564b"}

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
_MEAN = np.array([0.485, 0.456, 0.406])[:, None, None]
_STD = np.array([0.229, 0.224, 0.225])[:, None, None]


def style():
    """Large fonts so the projector is readable from the back of the room."""
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15,
                         "legend.fontsize": 13, "figure.dpi": 100,
                         "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------- loading
def load_membership(base=STD):
    return np.load(os.path.join(base, "target", DATASET, "attack_set_membership.npy")).astype(bool)


def load_scores(base=STD, attacks=ATTACKS, seeds=SEEDS):
    """{attack: array (n_seeds, 30000)}; higher score = 'more likely a member'."""
    out = {}
    for a in attacks:
        out[a] = np.stack([
            np.load(os.path.join(base, f"preds_sd{s}", DATASET, ARCH, a, f"pred_{a}.npy")).astype(np.float64)
            for s in seeds])
    return out


def load_images():
    """CIFAR-10 images of the attack set (index i matches the score arrays)."""
    with open(os.path.join(STD, "target", DATASET, "index_to_data.pkl"), "rb") as f:
        idx = pickle.load(f)
    import torch
    X = torch.stack([idx[i][0] for i in range(len(idx))])
    Y = np.array([idx[i][1] for i in range(len(idx))])
    return X, Y


def load_target_model(device="cuda"):
    import torch
    sys.path.insert(0, os.path.join(ROOT, "code", "experiment"))
    import models
    net = models.get_model(ARCH, 10, 32)
    path = os.path.join(STD, "target", "target_models", DATASET, ARCH, f"target_model_{ARCH}{DATASET}.pkl")
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.to(device).eval()


def to_rgb(x):
    """Undo the normalisation of one image tensor (3, 32, 32) -> (32, 32, 3) in [0, 1]."""
    return np.clip(x.numpy() * _STD + _MEAN, 0, 1).transpose(1, 2, 0)


# ---------------------------------------------------------------- metrics
def flag(scores, member, fpr):
    """Flag points as members with a threshold set on the non-members to give `fpr`."""
    thr = np.quantile(scores[~member], 1 - fpr)
    return scores > thr


def rates(flags, member):
    """(FPR, TPR) of a boolean flag vector."""
    return flags[~member].mean(), flags[member].mean()


def jaccard(a, b):
    u = (a | b).sum()
    return (a & b).sum() / u if u else 0.0


def auc(scores, member):
    return roc_auc_score(member, scores)


def tpr_at(curve, target):
    """Best TPR among operating points whose actual FPR is <= target."""
    ok = [t for f, t in curve if f <= target]
    return max(ok) if ok else 0.0


def two_stage_ensemble(S, member, attacks, method="majority", grid=None):
    """The paper's two-stage ensemble (ensemble/ensemble_roc.py):
    1. per attack, threshold every seed at the same base FPR and combine the
       seeds (intersection / majority vote / union),
    2. take the union over attacks.
    Sweeping the base FPR gives a ROC curve of (FPR, TPR) points."""
    grid = np.logspace(-5, -0.3, 120) if grid is None else grid
    curve, multi = [], {a: [] for a in attacks}
    for b in grid:
        per = {}
        for a in attacks:
            F = np.stack([flag(s, member, b) for s in S[a]])
            if method == "intersection":
                g = F.all(0)
            elif method == "union":
                g = F.any(0)
            else:
                g = F.sum(0) >= len(F) / 2
            per[a] = g
            multi[a].append(rates(g, member))
        curve.append(rates(np.any(list(per.values()), 0), member))
    return curve, multi


def single_curve(scores, member, grid=None):
    grid = np.logspace(-5, -0.3, 120) if grid is None else grid
    return [rates(flag(scores, member, b), member) for b in grid]


def pairwise_jaccard(sets):
    keys = list(sets)
    J = np.eye(len(keys))
    for i, j in combinations(range(len(keys)), 2):
        J[i, j] = J[j, i] = jaccard(sets[keys[i]], sets[keys[j]])
    return keys, J
