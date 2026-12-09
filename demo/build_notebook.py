import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Live demo: can we trust membership inference attacks?

CIFAR-10 · ResNet-56 target · 30,000 candidate points (15,000 members) · 7 attacks × **16 seeds**, run on sciCORE.
All scores are loaded from disk, so every cell runs in seconds.
""")

code("""
%matplotlib inline
import numpy as np, matplotlib.pyplot as plt, torch, torch.nn.functional as F
from demo_utils import *
style()

member = load_membership()
S = load_scores()                       # {attack: (16 seeds, 30000 scores)}
X, Y = load_images()
print(f"{len(member):,} points, {member.sum():,} members · attacks: {[NAMES[a] for a in S]} · {len(SEEDS)} seeds each")
""")

md("""
## 1 · What is a membership inference attack?
Models are more confident on data they were trained on. The simplest attack (LOSS) just thresholds the loss.
""")

code("""
net = load_target_model("cuda" if torch.cuda.is_available() else "cpu")
dev = next(net.parameters()).device
rng = np.random.default_rng(0)
sub = np.r_[rng.choice(15000, 1000, replace=False), 15000 + rng.choice(15000, 1000, replace=False)]
with torch.no_grad():
    loss = F.cross_entropy(net(X[sub].to(dev)), torch.tensor(Y[sub]).to(dev), reduction="none").cpu().numpy()

fig, ax = plt.subplots(figsize=(9, 4))
bins = np.logspace(-6, 1.5, 50)
ax.hist(loss[member[sub]], bins, alpha=.6, label="members (trained on)")
ax.hist(loss[~member[sub]], bins, alpha=.6, label="non-members")
ax.set_xscale("log"); ax.set_xlabel("loss of the target model"); ax.set_ylabel("count"); ax.legend()
ax.set_title(f"LOSS attack, live on 2,000 images: AUC = {auc(-loss, member[sub]):.2f}")
plt.show()
""")

md("""
## 2 · Same attack, same model, different random seed
Both runs are thresholded so that only **1 %** of non-members are wrongly flagged.

**Question to the audience:** how much do the two sets of correctly found members overlap?
""")

code("""
ATTACK, SEED_A, SEED_B, FPR = "lira", 0, 1, 0.01      # change these live

fa, fb = flag(S[ATTACK][SEED_A], member, FPR), flag(S[ATTACK][SEED_B], member, FPR)
ta, tb = fa & member, fb & member
print(f"{NAMES[ATTACK]} @ {FPR:.1%} FPR   (AUC seed {SEED_A}: {auc(S[ATTACK][SEED_A], member):.3f}, seed {SEED_B}: {auc(S[ATTACK][SEED_B], member):.3f})")
print(f"  members found by seed {SEED_A}: {ta.sum():4d}")
print(f"  members found by seed {SEED_B}: {tb.sum():4d}")
print(f"  found by both:           {(ta & tb).sum():4d}")
print(f"  Jaccard index:           {jaccard(ta, tb):.2f}")
""")

code("""
# Members that seed A catches and seed B misses
only_a = np.where(ta & ~tb)[0]
pick = np.random.default_rng(1).choice(only_a, 12, replace=False)
fig, axes = plt.subplots(2, 6, figsize=(13, 5.8))
for ax, i in zip(axes.flat, pick):
    ax.imshow(to_rgb(X[i]), interpolation="nearest"); ax.set_title(CLASSES[Y[i]], fontsize=13); ax.axis("off")
fig.suptitle(f"Training images exposed by {NAMES[ATTACK]} seed {SEED_A} but missed by seed {SEED_B}  ({len(only_a)} in total)")
plt.tight_layout(h_pad=1.5); plt.show()
""")

md("""
## 3 · What if we run the attack more often?
Each extra seed finds members that the earlier ones missed, so one run underestimates the risk.
""")

code("""
FPR = 0.01
fig, ax = plt.subplots(figsize=(10, 5))
for a in ATTACKS:
    flags = np.stack([flag(s, member, FPR) for s in S[a]])
    found = [np.any(flags[:k] & member, 0).sum() for k in range(1, 17)]
    ax.plot(range(1, 17), found, "o-", color=COLORS[a], label=NAMES[a])
ax.set_xlabel("number of seeds (union of their flagged members)"); ax.set_ylabel("distinct members found")
ax.set_title(f"Members found at {FPR:.0%} FPR per run, as seeds are added"); ax.legend(); plt.show()

flags = np.stack([flag(s, member, FPR) for s in S["lira"]])
print(f"LiRA, 1 seed:   {(flags[0] & member).sum():4d} members, {(flags[0] & ~member).sum():4d} false alarms")
print(f"LiRA, 16 seeds: {np.any(flags & member, 0).sum():4d} members, {np.any(flags & ~member, 0).sum():4d} false alarms  <- the union also adds false alarms")
""")

md("""
## 4 · Different attacks, same false-positive rate
""")

code("""
FPR, SEED = 0.01, 0
tp = {NAMES[a]: flag(S[a][SEED], member, FPR) & member for a in ATTACKS}
keys, J = pairwise_jaccard(tp)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.1, 1]})
im = ax1.imshow(J, vmin=0, vmax=1, cmap="Blues")
ax1.set_xticks(range(len(keys)), keys, rotation=30, ha="right"); ax1.set_yticks(range(len(keys)), keys)
for i in range(len(keys)):
    for j in range(len(keys)):
        ax1.text(j, i, f"{J[i, j]:.2f}", ha="center", va="center", color="white" if J[i, j] > .5 else "black")
ax1.set_title("Jaccard of found members")

k = np.sum(list(tp.values()), 0)
counts = [(k == n).sum() for n in range(1, len(tp) + 1)]
ax2.bar(range(1, len(tp) + 1), counts, color="#4c72b0")
ax2.set_xlabel("found by how many attacks"); ax2.set_ylabel("members"); ax2.set_xticks(range(1, len(tp) + 1))
ax2.set_title(f"{(k > 0).sum()} members found, {(k == len(tp)).sum()} by all")
plt.tight_layout(); plt.show()
""")

md("""
## 5 · The paper's fix: ensemble seeds, then attacks
Stage 1: per attack, majority vote over the 16 seeds. Stage 2: union over the attacks. Compared at the **same** FPR.
""")

code("""
curve, multi = two_stage_ensemble(S, member, ATTACKS, method="majority")
fig, ax = plt.subplots(figsize=(8, 6))
for a in ATTACKS:
    f, t = zip(*single_curve(S[a][0], member)); ax.plot(f, t, "--", color=COLORS[a], label=f"{NAMES[a]} (1 run)")
f, t = zip(*curve); ax.plot(f, t, "k-", lw=3, label="ensemble")
ax.plot([1e-4, 1], [1e-4, 1], ":", color="grey")
ax.set(xscale="log", yscale="log", xlim=(1e-4, .5), ylim=(1e-4, 1), xlabel="FPR", ylabel="TPR")
ax.legend(loc="lower right"); ax.set_title("ROC at low FPR"); plt.show()

for target in (0.01, 0.001):
    best = max(ATTACKS, key=lambda a: tpr_at(single_curve(S[a][0], member), target))
    tb_, te = tpr_at(single_curve(S[best][0], member), target), tpr_at(curve, target)
    print(f"TPR @ {target:.1%} FPR:  best single run ({NAMES[best]}) {tb_:.4f}  ->  ensemble {te:.4f}  ({te / tb_:.1f}x)")
print("Note: at 0.1% FPR the threshold rests on only ~15 non-members, so that row is noisy.")
""")

md("""
## 6 · A finding from the reproduction: the target's batch size
The authors train the target at batch size 512 but the shadow models at 128. Matching them (same data split, seed 0):
""")

code("""
S128 = load_scores(BS128, seeds=[0])
a512 = [auc(S[a][0], member) for a in ATTACKS]
a128 = [auc(S128[a][0], member) for a in ATTACKS]

x = np.arange(len(ATTACKS)); w = .38
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(x - w/2, a512, w, label="target batch 512 (paper)", color="#9aa5b1")
ax.bar(x + w/2, a128, w, label="target batch 128 (= shadow models)", color="#d62728")
for i in range(len(ATTACKS)):
    ax.text(x[i] + w/2, a128[i] + .003, f"{a128[i] - a512[i]:+.3f}" if abs(a128[i] - a512[i]) >= 5e-4 else "±0", ha="center")
ax.set_xticks(x, [NAMES[a] for a in ATTACKS]); ax.set_ylim(.5, .75); ax.set_ylabel("AUC"); ax.legend(loc="upper center", ncol=2, fontsize=12)
ax.set_title("Shadow-model attacks gain ~0.06 AUC; one seed only"); plt.show()
for a in ["lira", "reference"]:
    r = [auc(s, member) for s in S[a]]
    print(f"{NAMES[a]}: +{a128[ATTACKS.index(a)] - a512[ATTACKS.index(a)]:.3f} from batch size, vs. {min(r):.3f}-{max(r):.3f} across 16 seeds")
""")

md("""
## 7 · Live: is *your* photo in the model?
A small image classifier is trained on 5,000 CIFAR-10 images. A hidden coin flip decides whether a photo taken
right now is added to the training data (twice, labelled "cat"). The attack then has to say whether it was.
""")

code("""
# BEFORE THE TALK (about 5 min, once): shadow models that never see the photo. Instant if already trained.
import photo_demo as live, secrets, time
live.prepare_shadows(24)
shadows = live.load_shadows()
""")

code("""
# Take the photo (rerun this cell to retake it)
path = live.capture(fallback="~/Downloads/photo1.jpg")
photo, small, full = live.load_photo(path)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4.5))
a1.imshow(full); a1.set_title("the photo"); a1.axis("off")
a2.imshow(small, interpolation="nearest"); a2.set_title("what the model sees (32x32)"); a2.axis("off")
plt.show()
""")

code("""
# Hidden coin flip: does the photo go into the training data?
COIN = secrets.randbelow(2)          # 1 = photo used, 0 = not used; not shown until the reveal
t = time.time()
target = live.train_target(photo, COIN)
print(f"Model trained in {time.time() - t:.0f} s. Was the photo in its training data? Only the coin knows.")
""")

code("""
# The attack: compare the model's confidence on the photo with 24 models that never saw it
z, ph_t, ph_s = live.attack(target, shadows, photo)
member = z > live.THRESHOLD
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.hist(ph_s, bins=12, color="#9aa5b1", label="24 models that never saw the photo")
ax.axvline(ph_t, color="#d62728", lw=4, label="the model we just trained")
ax.set_xlabel("model's confidence on the photo (logit scale)"); ax.set_ylabel("models")
ax.set_ylim(top=ax.get_ylim()[1] * 1.6); ax.legend(loc="upper left", ncol=2)
ax.set_title(f"z = {z:.1f}  ->  attack says: {'IN the training data' if member else 'NOT in the training data'}",
             color="#d62728" if member else "black")
plt.show()
""")

code("""
# Reveal
print(f"The coin said: photo {'USED' if COIN else 'NOT used'}.   Attack was {'RIGHT' if member == bool(COIN) else 'WRONG'}.")
""")

code("""
# Clean up: delete the photo and the model trained on it
del target, photo, small, full
live.cleanup()
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "/home/admin/Projects/mia_as_privacy/demo/mia_demo.ipynb")
print("written")
