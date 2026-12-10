# [AI-generated: Claude Code, Claude Fable 5.2, 2026-12-10] Entire file.
"""
Recompute every number, table and figure of the project report from the raw sciCORE results.

Input  (not in git, see README): data/scicore/mia_data_NOBACKUP/  and  data/scicore/repo_run/logs/
Output: results/*.csv            tidy tables, one row per measurement or per table row
        report/figures/proj_*.pdf  figures of the report

Run from the repository root, no GPU needed (about 2 minutes):
    code/.venv/bin/python analysis/report_analysis.py

Conventions (report, Section 3.5):
  * "first run discarded": of the repeated runs of one configuration, the chronologically
    first is dropped as warm-up; statistics are over the rest.
  * every summary is "median [min-max]" over the remaining runs.
  * random subsets for the ensemble-size experiment use numpy's default_rng(SUBSET_SEED).
"""
import csv
import glob
import os
import re
from collections import defaultdict
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "scicore", "mia_data_NOBACKUP")
LOGS = os.path.join(ROOT, "data", "scicore", "repo_run", "logs")
OUT = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "report", "figures")
STD = os.path.join(DATA, "miae_standard_exp")

SUBSET_SEED = 0
N_SUBSETS = 30
ALL7 = ["lira", "reference", "losstraj", "calibration", "aug", "shokri", "yeom"]
TOP4 = ["losstraj", "reference", "lira", "calibration"]          # the attacks of the paper's Table 1
NAME = {"lira": "LiRA", "reference": "Reference", "losstraj": "Loss trajectory", "calibration": "Calibration",
        "aug": "Augmentation", "shokri": "Class-NN", "yeom": "LOSS"}
DATASETS = [("cifar10", "resnet56", range(16)), ("cifar100", "resnet56", range(6)),
            ("cinic10", "resnet56", range(6)), ("purchase100", "mlp_for_texas_purchase", range(6)),
            ("texas100", "mlp_for_texas_purchase", range(6))]
DNAME = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "cinic10": "CINIC-10",
         "purchase100": "Purchase-100", "texas100": "Texas-100"}
# Table 1 of Wang et al. (2025), single instance: AUC and TPR at 0.1% FPR
PAPER = {("cifar10", "losstraj"): (0.635, 0.002), ("cifar10", "reference"): (0.608, 0.010),
         ("cifar10", "lira"): (0.585, 0.005), ("cifar10", "calibration"): (0.603, 0.005),
         ("cifar100", "losstraj"): (0.852, 0.042), ("cifar100", "reference"): (0.813, 0.034),
         ("cifar100", "lira"): (0.802, 0.034), ("cifar100", "calibration"): (0.721, 0.008),
         ("cinic10", "losstraj"): (0.673, 0.008), ("cinic10", "reference"): (0.615, 0.005),
         ("cinic10", "lira"): (0.601, 0.003), ("cinic10", "calibration"): (0.623, 0.002)}


# ------------------------------------------------------------------ helpers
def write(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote results/{name} ({len(rows)} rows)")


def mmm(x):
    """median, min, max"""
    x = np.asarray(x, float)
    return float(np.median(x)), float(x.min()), float(x.max())


def fmt(x, d=3):
    m, lo, hi = mmm(x)
    return f"{m:.{d}f} [{lo:.{d}f}-{hi:.{d}f}]"


def membership(base, dataset):
    return np.load(os.path.join(base, "target", dataset, "attack_set_membership.npy")).astype(bool)


def scores(base, dataset, arch, attack, seed):
    return np.load(os.path.join(base, f"preds_sd{seed}", dataset, arch, attack, f"pred_{attack}.npy")).astype(np.float64)


def tpr_at_fpr(member, s, target):
    """TPR of the last ROC point whose FPR is <= target (as experiment_scripts/check_preds.py)."""
    fpr, tpr, _ = roc_curve(member, s)
    return float(tpr[np.searchsorted(fpr, target, side="right") - 1])


def flag(s, member, fpr):
    """Flag points as members; the threshold is the (1 - fpr) quantile of the non-member scores."""
    return s > np.quantile(s[~member], 1 - fpr)


def jaccard(a, b):
    u = (a | b).sum()
    return (a & b).sum() / u if u else 1.0


# ------------------------------------------------------------------ 1. attack quality
def attack_quality():
    print("1. attack quality")
    rows = []
    for exp in ["miae_standard_exp", "miae_bs128_exp", "pilot_l40s", "pilot_a100"]:
        base = os.path.join(DATA, exp)
        for f in sorted(glob.glob(os.path.join(base, "preds_sd*", "*", "*", "*", "pred_*.npy"))):
            sd, dataset, arch, attack = os.path.relpath(f, base).split(os.sep)[:4]
            m = membership(base, dataset)
            s = np.load(f).astype(np.float64)
            rows.append([exp, dataset, arch, attack, int(sd[8:]), f"{roc_auc_score(m, s):.4f}",
                         f"{tpr_at_fpr(m, s, 0.01):.4f}", f"{tpr_at_fpr(m, s, 0.001):.4f}"])
    write("attack_quality.csv", ["exp", "dataset", "arch", "attack", "seed", "auc", "tpr_at_1pct_fpr", "tpr_at_0.1pct_fpr"], rows)

    q = defaultdict(list)
    for exp, dataset, arch, attack, seed, auc, t1, t01 in rows:
        if exp == "miae_standard_exp":
            q[dataset, attack].append((float(auc), float(t1), float(t01)))
    summ = []
    for dataset, _, seeds in DATASETS:
        for attack in ALL7:
            if (dataset, attack) not in q:
                continue
            a = np.array(q[dataset, attack])
            p = PAPER.get((dataset, attack), ("", ""))
            summ.append([dataset, attack, len(a), p[0], fmt(a[:, 0]), f"{a[:, 0].mean():.3f}", p[1], fmt(a[:, 2]), fmt(a[:, 1])])
    write("table_attack_quality.csv", ["dataset", "attack", "n_seeds", "paper_auc", "auc_median_[min-max]", "auc_mean",
                                       "paper_tpr_0.1pct", "tpr_0.1pct_median_[min-max]", "tpr_1pct_median_[min-max]"], summ)
    return rows


# ------------------------------------------------------------------ 2. disparity (claims 1 and 2)
def disparity():
    print("2. disparity")
    rows, pair_rows = [], []
    for dataset, arch, seeds in DATASETS[:3]:
        m = membership(STD, dataset)
        for fpr in [0.1, 0.01, 0.001]:
            F = {a: np.stack([flag(scores(STD, dataset, arch, a, s), m, fpr) & m for s in seeds]) for a in ALL7}
            for a in ALL7:   # same attack, two seeds: Jaccard of the detected members (true positives)
                J = [jaccard(F[a][i], F[a][j]) for i, j in combinations(range(len(seeds)), 2)]
                # chance level for two independent detectors with the same TPR t: t / (2 - t)
                t = F[a][:, m].mean()
                rows.append([dataset, fpr, a, len(seeds), len(J), *[f"{v:.3f}" for v in mmm(J)], f"{t / (2 - t):.3f}"])
            for a, b in combinations(TOP4, 2):   # two attacks, same seed
                J = [jaccard(F[a][i], F[b][i]) for i in range(len(seeds))]
                pair_rows.append([dataset, fpr, a, b, len(J), *[f"{v:.3f}" for v in mmm(J)]])
    write("jaccard_same_attack.csv", ["dataset", "fpr", "attack", "n_seeds", "n_pairs", "median", "min", "max", "chance_level"], rows)
    write("jaccard_between_attacks.csv", ["dataset", "fpr", "attack_a", "attack_b", "n_seeds", "median", "min", "max"], pair_rows)

    # coverage (union) / stability (intersection) over the paper's 6 instances, FPR 0.1 (paper's Fig. 10)
    cs = []
    m = membership(STD, "cifar10")
    F = {a: np.stack([flag(scores(STD, "cifar10", "resnet56", a, s), m, 0.1) & m for s in range(6)]) for a in TOP4}
    for a, b in combinations(TOP4, 2):
        cs.append([a, b, f"{jaccard(F[a].any(0), F[b].any(0)):.3f}", f"{jaccard(F[a].all(0), F[b].all(0)):.3f}"])
    write("jaccard_coverage_stability.csv", ["attack_a", "attack_b", "coverage_jaccard", "stability_jaccard"], cs)

    # paper, Sec. 4.2: "at FPR 0.01, the coverage [...] with multiple instances captures approximately five
    # times more members compared to a single instance": union over k instances, each thresholded at 1% FPR
    cov = []
    S = {a: np.stack([flag(scores(STD, "cifar10", "resnet56", a, s), m, 0.01) for s in range(16)]) for a in TOP4}
    for a in TOP4:
        single = S[a][:, m].mean(1)
        for k in [6, 16]:
            u = S[a][:k].any(0)
            cov.append([a, k, f"{np.median(single):.4f}", f"{u[m].mean():.4f}", f"{u[m].mean() / np.median(single):.2f}",
                        f"{u[~m].mean():.4f}", f"{u[~m].mean() / 0.01:.2f}"])
    write("coverage_gain.csv", ["attack", "instances", "single_tpr_median", "coverage_tpr", "tpr_ratio",
                                "coverage_fpr", "fpr_ratio"], cov)
    return rows, pair_rows


# ------------------------------------------------------------------ 3. ensemble (claim 3) and its cost
GRID = np.logspace(-5, -0.3, 120)


def all_flags(S, member):
    """{attack: bool array (instance, base FPR, point)}: every instance flagged at every base FPR of GRID."""
    return {a: np.stack([np.stack([flag(s, member, b) for b in GRID]) for s in S[a]]) for a in S}


def ensemble_tpr(FL, member, attacks, seed_idx, method, targets):
    """Two-stage ensemble of the paper (ensemble/ensemble_roc.py): per attack, threshold each instance
    at the same base FPR and combine the instances (intersection = stability, majority vote,
    union = coverage); then take the union over attacks. Sweeping the base FPR gives operating
    points; returns the best TPR among points whose actual FPR is <= target."""
    g = np.zeros(FL[attacks[0]].shape[1:], bool)
    for a in attacks:
        Fl = FL[a][seed_idx]
        g |= Fl.all(0) if method == "stability" else Fl.any(0) if method == "coverage" else Fl.sum(0) >= len(Fl) / 2
    fpr, tpr = g[:, ~member].mean(1), g[:, member].mean(1)
    return [max(tpr[fpr <= tg], default=0.0) for tg in targets]


def ensemble(timing_rows):
    print("3. ensemble")
    m = membership(STD, "cifar10")
    S = {a: np.stack([scores(STD, "cifar10", "resnet56", a, s) for s in range(16)]) for a in TOP4}
    targets = [0.01, 0.001]
    FL = all_flags(S, m)
    # single instances of the four attacks: 64 runs
    single = {(a, s): [tpr_at_fpr(m, S[a][s], t) for t in targets] for a in TOP4 for s in range(16)}
    rows = [["single", a, 1, 16, *[f"{v:.4f}" for t in range(2) for v in mmm([single[a, s][t] for s in range(16)])]] for a in TOP4]

    # GPU time of one instance of the four attacks = one seed set without Aug, Class-NN and LOSS
    per_seed = defaultdict(float)
    for r in timing_rows:
        if r["exp"] == "miae_standard_exp" and r["dataset"] == "cifar10" and r["attack"] in TOP4:
            per_seed[r["seed"]] += r["seconds"]
    cost_h = np.median(list(per_seed.values())) / 3600

    rng = np.random.default_rng(SUBSET_SEED)
    curve = []
    for method in ["majority", "stability", "coverage"]:
        for k in [1, 2, 4, 6, 8, 12, 16]:
            subsets = [list(range(16))] if k == 16 else [sorted(rng.choice(16, k, replace=False)) for _ in range(N_SUBSETS)]
            T = np.array([ensemble_tpr(FL, m, TOP4, idx, method, targets) for idx in subsets])
            rows.append([method, "+".join(TOP4), k, len(subsets), *[f"{v:.4f}" for t in range(2) for v in mmm(T[:, t])]])
            curve.append((method, k, k * cost_h, T))
    write("ensemble.csv", ["method", "attacks", "instances_per_attack", "n_draws", "tpr1_median", "tpr1_min", "tpr1_max",
                           "tpr01_median", "tpr01_min", "tpr01_max"], rows)
    best1 = max(v[0] for v in single.values())
    best01 = max(v[1] for v in single.values())
    write("ensemble_reference.csv", ["quantity", "value"],
          [["best_single_tpr_at_1pct_fpr", f"{best1:.4f}"], ["best_single_tpr_at_0.1pct_fpr", f"{best01:.4f}"],
           ["median_single_tpr_at_1pct_fpr", f"{np.median([v[0] for v in single.values()]):.4f}"],
           ["median_single_tpr_at_0.1pct_fpr", f"{np.median([v[1] for v in single.values()]):.4f}"],
           ["gpu_hours_per_instance_of_4_attacks", f"{cost_h:.3f}"]])

    # figure: TPR against the GPU time spent on the audit
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
    col = {"majority": "#1f4e9c", "stability": "#c1440e", "coverage": "#6b6b6b"}
    lab = {"majority": "majority vote", "stability": "stability (intersection)", "coverage": "coverage (union)"}
    for ax, t, tname in zip(axes, range(2), ["1%", "0.1%"]):
        for method in ["majority", "stability", "coverage"]:
            pts = [(c, T[:, t]) for mth, k, c, T in curve if mth == method]
            x = [c for c, _ in pts]
            med = np.array([np.median(v) for _, v in pts]) * 100
            lo = np.array([v.min() for _, v in pts]) * 100
            hi = np.array([v.max() for _, v in pts]) * 100
            ax.errorbar(x, med, yerr=[med - lo, hi - med], marker="o", ms=3.5, lw=1.2, capsize=2.5, color=col[method], label=lab[method])
        base = (best1 if t == 0 else best01) * 100
        ax.axhline(base, color="k", ls="--", lw=1)
        ax.text(x[-1], base, "baseline: best single run (of 64)", ha="right", va="bottom" if t == 0 else "top", fontsize=7.5)
        ax.set_title(f"TPR at {tname} FPR", fontsize=9.5)
        ax.set_xlabel("GPU-hours of the audit on one L40S\n(instances per attack $\\times$ %.2f h)" % cost_h, fontsize=8.5)
        ax.set_ylim(0, None)
        ax.tick_params(labelsize=8)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("members detected [%]", fontsize=8.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, frameon=False, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(FIG, "proj_ensemble_cost.pdf"))
    plt.close(fig)
    return cost_h


# ------------------------------------------------------------------ 4. execution times
def job_nodes():
    nodes = {}
    for f in glob.glob(os.path.join(LOGS, "*.out")):
        with open(f, errors="replace") as fh:
            head = fh.readline()
        mt = re.match(r"job (\S+) .*node=(\S+)", head)
        if mt:
            nodes[mt.group(1)] = mt.group(2)
    return nodes


def timings():
    print("4. execution times")
    nodes = job_nodes()
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, "*", "timings.log"))):
        exp = os.path.basename(os.path.dirname(f))
        for line in open(f):
            mt = re.match(r"(\S+ \S+) (?:(l40s|a100) )?(\S+) (.*) (\d+) s$", line.strip())
            when, part, job, label, sec = mt.groups()
            part = part or "a100"      # the one line without a partition is the A100 retraining job 30863357
            r = {"exp": exp, "end": when, "partition": part, "job": job, "node": nodes.get(job, ""), "label": label,
                 "seconds": int(sec), "seed": "", "dataset": "", "arch": "", "attack": ""}
            ms = re.match(r"sd(\d+)_([a-z0-9]+)_(.+)_attack_(\w+)$", label)
            if ms:
                r.update(seed=int(ms.group(1)), dataset=ms.group(2), arch=ms.group(3), attack=ms.group(4))
            elif label.startswith("attack_"):       # pilot: CIFAR-10 / ResNet-56, seed 0
                r.update(seed=0, dataset="cifar10", arch="resnet56", attack=label[7:])
            rows.append(r)
    cols = ["exp", "end", "partition", "node", "job", "dataset", "arch", "seed", "attack", "label", "seconds"]
    write("timings.csv", cols, [[r[c] for c in cols] for r in rows])

    # per attack and dataset, L40S main run: discard the chronologically first seed set of each dataset
    summ, sets = [], []
    for dataset, arch, seeds in DATASETS:
        sel = [r for r in rows if r["exp"] == "miae_standard_exp" and r["dataset"] == dataset and r["attack"]]
        total, endt = defaultdict(float), {}
        for r in sel:
            total[r["seed"]] += r["seconds"]
            endt[r["seed"]] = max(endt.get(r["seed"], ""), r["end"])
        first = min(endt, key=endt.get)
        keep = [s for s in total if s != first]
        for a in ALL7:
            v = [r["seconds"] for r in sel if r["attack"] == a and r["seed"] in keep]
            if v:
                md, lo, hi = mmm(v)
                summ.append([dataset, a, len(v), f"{md:.0f}", f"{lo:.0f}", f"{hi:.0f}", f"{np.std(v, ddof=1) / np.mean(v) * 100:.1f}"])
        v = [total[s] / 3600 for s in keep]
        md, lo, hi = mmm(v)
        sets.append([dataset, arch, first, len(v), f"{md:.3f}", f"{lo:.3f}", f"{hi:.3f}",
                     f"{max(v) / np.mean(v):.3f}", f"{np.std(v, ddof=1) / np.mean(v) * 100:.2f}"])
    write("table_attack_times.csv", ["dataset", "attack", "n_runs_after_discard", "median_s", "min_s", "max_s", "cov_pct"], summ)
    write("table_seedset_times.csv", ["dataset", "arch", "discarded_first_seed", "n_runs", "median_h", "min_h", "max_h",
                                      "imbalance_max_over_mean", "cov_pct"], sets)

    # total attack time per experiment (GPU-hours, one GPU per job)
    tot = defaultdict(float)
    for r in rows:
        tot[r["exp"], r["partition"]] += r["seconds"] / 3600
    write("gpu_hours_by_experiment.csv", ["exp", "partition", "gpu_hours_in_timings_log"],
          [[e, p, f"{h:.2f}"] for (e, p), h in sorted(tot.items())])

    # figure: time per attack, CIFAR-10 / ResNet-56
    c10 = {a: [r["seconds"] / 60 for r in rows if r["exp"] == "miae_standard_exp" and r["dataset"] == "cifar10"
               and r["attack"] == a and r["seed"] != 0] for a in ALL7}
    order = sorted(ALL7, key=lambda a: -np.median(c10[a]))
    fig, ax = plt.subplots(figsize=(6.0, 2.7))
    med = [np.median(c10[a]) for a in order]
    err = [[m_ - min(c10[a]) for m_, a in zip(med, order)], [max(c10[a]) - m_ for m_, a in zip(med, order)]]
    ax.bar(range(7), med, yerr=err, capsize=3, color="#4c78a8", error_kw={"lw": 1})
    for i, m_ in enumerate(med):
        ax.text(i, max(c10[order[i]]) + 2, f"{m_:.1f}" if m_ < 10 else f"{m_:.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(7), [NAME[a] for a in order], fontsize=8, rotation=15)
    ax.set_ylabel("execution time [min]", fontsize=8.5)
    ax.set_ylim(0, None)
    ax.tick_params(axis="y", labelsize=8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "proj_attack_times.pdf"))
    plt.close(fig)
    return rows


# ------------------------------------------------------------------ 5. shadow-model training: loader workers
def shadow_times():
    """Training time of every LiRA shadow model, read from the tqdm progress bars in the job logs."""
    print("5. shadow-model training times")
    rows = []
    for f in sorted(glob.glob(os.path.join(LOGS, "*.out"))):
        text = open(f, errors="replace").read()
        head = text.split("\n", 1)[0]
        mt = re.match(r"job (\S+) .*node=(\S+) NVIDIA (\S+)", head)
        if not mt:
            continue
        job, node, gpu = mt.groups()
        base = os.path.basename(f)
        if "benchshadow" in base:
            segs = [(f"bench", "cifar10", "resnet56", "", w, seg) for w, seg in
                    zip(re.findall(r"RESULT \S+ \S+ workers=(\d+)", text), re.split(r"RESULT [^\n]*\n", text))]
        else:
            w = re.search(r"workers=(\d+)", head)
            w = w.group(1) if w else "0"
            exp = re.search(r"exp=(\S+)", head)
            if not exp:
                continue
            exp = exp.group(1)
            segs = []
            for ms in re.finditer(r"Running (\S+) (\S+) lira \(.*?\)\n(.*?)Finished \1 \2 lira", text, re.S):
                seed = re.search(r"seed=(\d+)", head)
                segs.append((exp, ms.group(1), ms.group(2), seed.group(1) if seed else "0", w, ms.group(3)))
        for exp, dataset, arch, seed, w, seg in segs:
            parts = re.split(r"training shadow model #(\d+)", seg)
            for k in range(1, len(parts), 2):
                mb = re.search(r"\b(\d+)/\1 \[(?:(\d+):)?(\d+):(\d+)<00:00", parts[k + 1])
                if mb:
                    h, mi, s = mb.group(2), mb.group(3), mb.group(4)
                    rows.append([exp, job, node, gpu, dataset, arch, seed, int(w), int(parts[k]), int(mb.group(1)),
                                 int(h or 0) * 3600 + int(mi) * 60 + int(s)])
    write("shadow_model_times.csv", ["exp", "job", "node", "gpu", "dataset", "arch", "seed", "loader_workers",
                                     "shadow_model", "epochs", "train_seconds"], rows)

    def sel(gpu, w, exp=None, node=None, dataset="cifar10", arch="resnet56", drop_first=True):
        v = [r for r in rows if r[3].startswith(gpu) and r[7] == w and r[4] == dataset and r[5] == arch
             and (exp is None or (r[0] in exp)) and (node is None or r[2] == node) and not (drop_first and r[8] == 0)]
        return [r[10] for r in v]

    summ = []
    cfgs = [("L40S", "sgq01", 0, ["pilot_l40s"], "pilot LiRA job, 20 models"),
            ("L40S", "sgq01", 8, ["miae_standard_exp"], "main run, CIFAR-10 seeds on sgq01"),
            ("L40S", "sgq02", 8, ["miae_standard_exp"], "main run, CIFAR-10 seeds on sgq02"),
            ("L40S", "sgq01", 0, ["bench"], "benchmark job, 2 models"),
            ("L40S", "sgq01", 8, ["bench"], "benchmark job, 2 models"),
            ("A100", None, 0, ["pilot_a100"], "pilot LiRA job, 20 models"),
            ("A100", None, 0, ["bench"], "benchmark job, 2 models"),
            ("A100", None, 8, ["bench"], "benchmark job, 2 models")]
    base = {}
    for gpu, node, w, exp, note in cfgs:
        drop = exp != ["bench"]
        v = sel(gpu, w, exp, node, drop_first=drop)
        if not v:
            continue
        md, lo, hi = mmm(v)
        if w == 0 and exp != ["bench"]:
            base[gpu] = md
        sp = base[gpu] / md if gpu in base else float("nan")
        summ.append([gpu, node or "", w, note, len(v), "yes" if drop else "no", f"{md:.0f}", f"{lo:.0f}", f"{hi:.0f}",
                     f"{np.std(v, ddof=1):.1f}", f"{sp:.2f}", f"{sp / max(w, 1):.2f}"])
    write("table_shadow_speedup.csv", ["gpu", "node", "loader_workers", "source", "n_models", "first_discarded", "median_s",
                                       "min_s", "max_s", "sd_s", "speedup_vs_0_workers_same_gpu", "efficiency_speedup_over_workers"], summ)

    # other datasets, 8 workers, L40S
    other = []
    for dataset, arch, _ in DATASETS:
        v = sel("L40S", 8, ["miae_standard_exp"], None, dataset, arch)
        if v:
            md, lo, hi = mmm(v)
            ep = [r[9] for r in rows if r[4] == dataset and r[0] == "miae_standard_exp"][0]
            other.append([dataset, arch, ep, len(v), f"{md:.0f}", f"{lo:.0f}", f"{hi:.0f}", f"{md / ep:.2f}"])
    write("table_shadow_by_dataset.csv", ["dataset", "arch", "epochs", "n_models", "median_s", "min_s", "max_s", "median_s_per_epoch"], other)

    # figure: serial baseline against 8 workers, L40S node sgq01 only
    fig, ax = plt.subplots(figsize=(3.1, 2.6))
    a, b = sel("L40S", 0, ["pilot_l40s"], "sgq01"), sel("L40S", 8, ["miae_standard_exp"], "sgq01")
    med = [np.median(a) / 60, np.median(b) / 60]
    err = [[med[0] - min(a) / 60, med[1] - min(b) / 60], [max(a) / 60 - med[0], max(b) / 60 - med[1]]]
    ax.bar([0, 1], med, yerr=err, capsize=4, color=["#3a3a3a", "#4c78a8"], width=0.55, error_kw={"lw": 1})
    ax.text(0, max(a) / 60 + 0.25, f"{med[0]:.1f} min\n(baseline $T_S$)", ha="center", fontsize=7.5)
    ax.text(1, max(b) / 60 + 0.25, f"{med[1]:.1f} min\nspeedup {med[0] / med[1]:.2f}$\\times$", ha="center", fontsize=7.5)
    ax.set_xticks([0, 1], [f"0 loader workers\n(authors' code,\nn={len(a)})", f"8 loader workers\n(n={len(b)})"], fontsize=7.5)
    ax.set_ylabel("time per shadow model [min]", fontsize=8.5)
    ax.set_ylim(0, 15)
    ax.tick_params(axis="y", labelsize=8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "proj_shadow_speedup.pdf"))
    plt.close(fig)
    return rows


# ------------------------------------------------------------------ 6. GPU utilisation
def gpu_util(timing_rows):
    print("6. GPU utilisation")
    job_info = {}
    for r in timing_rows:
        if r["attack"]:
            job_info.setdefault(r["job"], (r["exp"], r["partition"], r["dataset"]))
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, "*", "gpu_*.csv")) + glob.glob(os.path.join(LOGS, "gpu_bench_*.csv"))):
        job = re.search(r"gpu_(?:bench_)?(.+)\.csv", os.path.basename(f)).group(1)
        util, mem = [], []
        for line in open(f).readlines()[1:]:
            p = line.split(",")
            if len(p) == 3:
                util.append(float(p[1].strip().split()[0]))
                mem.append(float(p[2].strip().split()[0]))
        if util:
            exp, part, dataset = job_info.get(job, (os.path.basename(os.path.dirname(f)), "", ""))
            rows.append([exp, part, job, dataset, len(util), f"{np.mean(util):.1f}", f"{max(mem) / 1024:.2f}"])
    write("gpu_utilisation.csv", ["exp", "partition", "job", "dataset", "n_samples", "mean_gpu_util_pct", "peak_gpu_mem_gb"], rows)
    return rows


# ------------------------------------------------------------------ 7. privacy against utility
def privacy_utility(quality_rows):
    print("7. privacy and utility")

    def last_acc(log):
        ln = [l for l in open(log) if "train_acc" in l][-1]
        return float(re.search(r"train_acc: ([\d.]+)", ln).group(1)), float(re.search(r"test_acc: ([\d.]+)", ln).group(1))

    def train_seconds(log):
        from datetime import datetime
        ts = [datetime.strptime(l[:19], "%Y-%m-%d %H:%M:%S") for l in open(log) if re.match(r"\d{4}-\d\d-\d\d ", l)]
        return (ts[-1] - ts[0]).total_seconds()

    q = defaultdict(list)
    for exp, dataset, arch, attack, seed, auc, t1, t01 in quality_rows:
        q[exp, dataset, attack].append(float(auc))
    rows = []
    for exp, bs in [("miae_standard_exp", 512), ("miae_bs128_exp", 128)]:
        for log in sorted(glob.glob(os.path.join(DATA, exp, "target", "target_models", "*", "*", "*.log"))):
            dataset, arch = os.path.relpath(log, os.path.join(DATA, exp, "target", "target_models")).split(os.sep)[:2]
            tr, te = last_acc(log)
            aucs = {a: np.median(q[exp, dataset, a]) for a in ALL7 if (exp, dataset, a) in q}
            best = max(aucs, key=aucs.get)
            rows.append([exp, dataset, arch, bs, f"{train_seconds(log):.0f}", tr, te, f"{tr - te:.2f}", best, f"{aucs[best]:.3f}",
                         *[f"{aucs[a]:.3f}" if a in aucs else "" for a in ALL7]])
    write("privacy_utility.csv", ["exp", "dataset", "arch", "target_batch_size", "target_train_seconds", "train_acc", "test_acc",
                                  "gap", "strongest_attack", "strongest_auc_median", *[f"auc_{a}" for a in ALL7]], rows)

    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    for r in rows:
        std = r[0] == "miae_standard_exp"
        ax.scatter(float(r[7]), float(r[9]), s=34, color="#4c78a8" if std else "#c1440e", zorder=3)
        if std:
            off = {"texas100": (-6, 6), "cifar100": (6, -3), "cinic10": (7, 1), "cifar10": (7, -8)}.get(r[1], (6, -3))
            ax.annotate(DNAME[r[1]], (float(r[7]), float(r[9])), textcoords="offset points", xytext=off,
                        ha="right" if r[1] == "texas100" else "left", fontsize=7.5)
        else:
            ax.annotate("CIFAR-10, target\nbatch size 128", (float(r[7]), float(r[9])), xytext=(0.02, 0.775),
                        fontsize=7.5, arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "#555555"})
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.text(0.01, 0.505, "baseline: random guessing", fontsize=7.5, va="bottom")
    ax.set_xlabel("train $-$ test accuracy of the target", fontsize=8.5)
    ax.set_ylabel("AUC of the strongest attack", fontsize=8.5)
    ax.set_xlim(0, 0.66)
    ax.set_ylim(0.45, 0.9)
    ax.tick_params(labelsize=8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "proj_privacy_utility.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    import sys
    steps = sys.argv[1:] or ["quality", "disparity", "ensemble", "shadow", "gpu", "pu"]
    os.makedirs(FIG, exist_ok=True)
    quality = attack_quality()
    trows = timings()
    if "disparity" in steps:
        disparity()
    if "ensemble" in steps:
        ensemble(trows)
    if "shadow" in steps:
        shadow_times()
    if "gpu" in steps:
        gpu_util(trows)
    if "pu" in steps:
        privacy_utility(quality)
    print("done")
