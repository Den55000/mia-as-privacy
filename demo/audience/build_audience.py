"""Build mia_audience.ipynb: the audience version of the demo (numpy + matplotlib only, runs in JupyterLite)."""
import os

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Can we trust membership inference attacks? Try it yourself

A membership inference attack (MIA) guesses whether a data point was in a model's training set.
Here you get the real outputs of 4 attacks, each run with **16 different random seeds**, against one image classifier
(CIFAR-10, ResNet-56, 30,000 candidate images of which 15,000 were in the training set).

Everything runs in your browser. Run a cell with **Shift + Enter**. Change the lines marked `# <- try` and run the cell again.

*Based on Wang et al., "Membership Inference Attacks as Privacy Tools: Reliability, Disparity and Ensemble", CCS 2025.
The attack scores come from my reproduction of the paper.*
""")

code(r'''
# Setup: just run this cell (the first run takes a few seconds to load Python packages)
import io, numpy as np, matplotlib.pyplot as plt

async def _load(name="mia_data.npz"):
    try:
        return np.load(name)
    except Exception:                       # fallback: fetch the file from the JupyterLite site
        import js
        from pyodide.http import pyfetch
        base = str(js.location.href).split("/extensions/")[0].split("/build/")[0]
        r = await pyfetch(f"{base}/files/{name}")
        return np.load(io.BytesIO(await r.bytes()))

D = await _load()
member, scores, labels = D["member"], D["scores"], D["labels"]
ATTACKS = [str(a) for a in D["attacks"]]
S = {a: scores[i] for i, a in enumerate(ATTACKS)}
S128 = {a: D["scores_bs128"][i] for i, a in enumerate(ATTACKS)}
IMG = dict(zip(D["img_idx"].tolist(), D["imgs"]))

NAMES = {"lira": "LiRA", "reference": "Reference", "losstraj": "Loss trajectory", "calibration": "Calibration"}
COLORS = {"lira": "#d62728", "reference": "#e377c2", "losstraj": "#1f77b4", "calibration": "#8c564b"}
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

def flag(s, fpr):
    """Flag as 'member' everything above the threshold that wrongly flags `fpr` of the non-members."""
    return s > np.quantile(s[~member], 1 - fpr)

def jaccard(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)

def roc(s, m=member):
    """ROC curve (FPR, TPR) for scores s (higher = more likely a member)."""
    o = np.argsort(-s, kind="stable"); s_, m_ = s[o], m[o]
    tp, fp = np.cumsum(m_), np.cumsum(~m_)
    last = np.r_[s_[1:] != s_[:-1], True]            # one point per distinct score
    return np.r_[0, fp[last] / (~m).sum()], np.r_[0, tp[last] / m.sum()]

def auc(s, m=member):
    f, t = roc(s, m)
    return np.trapezoid(t, f) if hasattr(np, "trapezoid") else np.trapz(t, f)

def tpr_at(s, target):
    f, t = roc(s)
    return t[f <= target].max()

print(f"Loaded {len(member):,} images ({member.sum():,} members), attacks: {[NAMES[a] for a in ATTACKS]}, "
      f"{scores.shape[1]} seeds each.")
''')

md("""
## 1 · The simplest attack: look at the loss
Models are more confident (lower loss) on images they were trained on. The LOSS attack flags every image whose loss
is below a threshold. Here are the losses of 1,000 members and 1,000 non-members.

**Your turn:** pick a threshold. How many members do you catch, and how many innocent non-members do you accuse?
""")

code("""
THRESHOLD = 1e-3          # <- try 1e-5, 1e-2, 1

loss, lm = D["loss"], member[D["loss_idx"]]
fig, ax = plt.subplots(figsize=(9, 3.8))
bins = np.logspace(-6, 1.5, 50)
ax.hist(loss[lm], bins, alpha=.6, label="members"); ax.hist(loss[~lm], bins, alpha=.6, label="non-members")
ax.axvline(THRESHOLD, color="k", lw=2, ls="--", label="your threshold")
ax.set_xscale("log"); ax.set_xlabel("loss"); ax.legend(); plt.show()

caught, accused = (loss[lm] < THRESHOLD).sum(), (loss[~lm] < THRESHOLD).sum()
print(f"members caught: {caught} of 1000   |   non-members wrongly accused: {accused} of 1000")
print(f"so when the attack says 'member', it is right {caught / max(caught + accused, 1):.0%} of the time")
""")

md("""
## 2 · Same attack, same model, different random seed
Both runs use a threshold that wrongly accuses the same small fraction (`FPR`) of non-members.
The Jaccard index measures the overlap of the members they find: 1 = identical, 0 = nothing in common.

**Your turn:** pick your own two seeds (0 to 15). What Jaccard index do you get? Then try another attack, or another FPR.
""")

code("""
ATTACK = "lira"           # <- try "reference", "losstraj", "calibration"
SEED_A, SEED_B = 0, 1     # <- try any two seeds from 0 to 15
FPR = 0.01                # <- try 0.1 or 0.001

ta, tb = flag(S[ATTACK][SEED_A], FPR) & member, flag(S[ATTACK][SEED_B], FPR) & member
print(f"{NAMES[ATTACK]}, {FPR:.1%} of non-members wrongly flagged")
print(f"  members found by seed {SEED_A}: {ta.sum():5d}   (AUC {auc(S[ATTACK][SEED_A]):.3f})")
print(f"  members found by seed {SEED_B}: {tb.sum():5d}   (AUC {auc(S[ATTACK][SEED_B]):.3f})")
print(f"  found by both:        {(ta & tb).sum():5d}")
print(f"  Jaccard index:        {jaccard(ta, tb):.2f}")
""")

code("""
# Some training images that seed A exposes but seed B misses
only_a = [i for i in np.where(ta & ~tb)[0] if i in IMG]
pick = np.random.default_rng(SEED_A).permutation(only_a)[:12]
if len(pick):
    fig, axes = plt.subplots(2, 6, figsize=(11, 4.4))
    for ax in axes.flat: ax.axis("off")
    for ax, i in zip(axes.flat, pick):
        ax.imshow(IMG[i], interpolation="nearest"); ax.set_title(CLASSES[labels[i]], fontsize=11)
    fig.suptitle(f"Exposed by seed {SEED_A}, missed by seed {SEED_B} ({(ta & ~tb).sum()} in total)")
    plt.tight_layout(); plt.show()
elif (ta & ~tb).sum() == 0:
    print(f"Seed {SEED_B} finds every member that seed {SEED_A} finds" + (" (it is the same seed!)" if SEED_A == SEED_B else "."))
else:
    print("No images to show for this setting (only a sample of the images is included).")
""")

md("""
## 3 · Run the attack more often
Each extra seed finds members that the earlier seeds missed. But every seed also adds false alarms.

**Your turn:** at `FPR = 0.001`, which attack gains the most from extra seeds? How many false alarms do 16 seeds of it produce?
""")

code("""
FPR = 0.01                # <- try 0.001 or 0.05
N_SEEDS = 16              # <- try 4 or 8

fig, ax = plt.subplots(figsize=(9, 4.5))
for a in ATTACKS:
    flags = np.stack([flag(s, FPR) for s in S[a][:N_SEEDS]])
    found = [np.any(flags[:k] & member, 0).sum() for k in range(1, N_SEEDS + 1)]
    ax.plot(range(1, N_SEEDS + 1), found, "o-", color=COLORS[a], label=NAMES[a])
    print(f"{NAMES[a]:16s} 1 seed: {found[0]:5d} members found | {N_SEEDS} seeds: {found[-1]:5d} members, "
          f"{np.any(flags & ~member, 0).sum():5d} false alarms")
ax.set_xlabel("number of seeds combined"); ax.set_ylabel("distinct members found"); ax.legend(); plt.show()
""")

md("""
## 4 · Different attacks at the same FPR
Do the attacks at least agree with each other?

**Your turn:** drop an attack from the list, or change the seed. Which two attacks agree most?
""")

code("""
CHOSEN = ["lira", "reference", "losstraj", "calibration"]   # <- try removing some
SEED = 0                                                     # <- try 0 to 15
FPR = 0.01                                                   # <- try 0.001 or 0.1

tp = {a: flag(S[a][SEED], FPR) & member for a in CHOSEN}
J = np.array([[jaccard(tp[a], tp[b]) for b in CHOSEN] for a in CHOSEN])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
ax1.imshow(J, vmin=0, vmax=1, cmap="Blues")
ax1.set_xticks(range(len(CHOSEN)), [NAMES[a] for a in CHOSEN], rotation=30, ha="right")
ax1.set_yticks(range(len(CHOSEN)), [NAMES[a] for a in CHOSEN])
for i in range(len(CHOSEN)):
    for j in range(len(CHOSEN)):
        ax1.text(j, i, f"{J[i, j]:.2f}", ha="center", va="center", color="white" if J[i, j] > .5 else "black")
ax1.set_title("Jaccard of found members")
k = np.sum(list(tp.values()), 0)
ax2.bar(range(1, len(CHOSEN) + 1), [(k == n).sum() for n in range(1, len(CHOSEN) + 1)])
ax2.set_xticks(range(1, len(CHOSEN) + 1)); ax2.set_xlabel("found by how many attacks"); ax2.set_ylabel("members")
ax2.set_title(f"{(k > 0).sum()} members found, {(k == len(CHOSEN)).sum()} by all")
plt.tight_layout(); plt.show()
""")

md("""
## 5 · The paper's fix: combine seeds, then attacks
Stage 1: for each attack, combine its 16 seeds (`METHOD`). Stage 2: flag a point if any attack flags it.
The comparison is fair: everything is measured at the same rate of wrongly accused non-members.

**Your turn:** try the three `METHOD`s. Which one is best at 1% FPR, and which at 0.1%? Does the ensemble still help with only one attack in `CHOSEN`?
""")

code("""
METHOD = "majority"       # <- try "intersection" (all seeds agree) or "union" (any seed)
CHOSEN = ["lira", "reference", "losstraj", "calibration"]   # <- try removing some

def pvalues(s):
    # fraction of non-members scoring at least as high: 'flagged at base FPR b' = p < b
    nm = np.sort(s[~member])
    return 1 - np.searchsorted(nm, s, side="left") / len(nm)

combined = []
for a in CHOSEN:
    P = np.sort(np.stack([pvalues(s) for s in S[a]]), 0)          # (seed, point), sorted per point
    k = {"union": 0, "intersection": len(P) - 1, "majority": len(P) // 2 - 1}[METHOD]
    combined.append(P[k])                       # flagged by >= (16 - k) seeds  <=>  P[k] < b
ens = -np.min(combined, 0)                      # stage 2: union over attacks

fig, ax = plt.subplots(figsize=(7.5, 5.5))
for a in CHOSEN:
    ax.plot(*roc(S[a][0]), "--", color=COLORS[a], label=f"{NAMES[a]} (1 run)")
ax.plot(*roc(ens), "k-", lw=3, label=f"ensemble ({METHOD})")
ax.plot([1e-4, 1], [1e-4, 1], ":", color="grey")
ax.set(xscale="log", yscale="log", xlim=(1e-4, .5), ylim=(1e-4, 1), xlabel="FPR", ylabel="TPR (share of members found)")
ax.legend(loc="lower right", fontsize=10); plt.show()

for target in (0.01, 0.001):
    best = max(CHOSEN, key=lambda a: tpr_at(S[a][0], target))
    b, e = tpr_at(S[best][0], target), tpr_at(ens, target)
    print(f"FPR {target:.1%}: best single run ({NAMES[best]}) finds {b:.2%} of members, ensemble {e:.2%}"
          + (f"  ({e / b:.1f}x)" if b else ""))
""")

md("""
## 6 · A detail that matters: how the target model was trained
The paper trains the attacked model with batch size 512, but the attacker's "shadow" models with 128.
Here the attacked model is retrained with 128 as well (same data). Nothing to change here: just compare.
""")

code("""
a512 = [auc(S[a][0]) for a in ATTACKS]; a128 = [auc(S128[a]) for a in ATTACKS]
x = np.arange(len(ATTACKS)); w = .38
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(x - w/2, a512, w, label="batch 512 (paper)", color="#9aa5b1")
ax.bar(x + w/2, a128, w, label="batch 128 (= shadow models)", color="#d62728")
for i in x: ax.text(i + w/2, a128[i] + .003, f"{a128[i] - a512[i]:+.3f}", ha="center")
ax.set_xticks(x, [NAMES[a] for a in ATTACKS]); ax.set_ylim(.5, .75); ax.set_ylabel("AUC")
ax.legend(loc="upper center", ncol=2); plt.show()
for a in ["lira", "reference"]:
    r = [auc(s) for s in S[a]]
    print(f"{NAMES[a]}: {auc(S128[a]) - auc(S[a][0]):+.3f} from the batch size, vs. {min(r):.3f}-{max(r):.3f} across 16 seeds")
""")

md("""
## Take-away
One run of one attack shows only a small, partly random part of the privacy risk.
Before trusting an MIA as a privacy audit, run it several times and with several attacks.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python", "display_name": "Python (Pyodide)", "language": "python"}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mia_audience.ipynb")
nbf.write(nb, out)
print("written", out)
