# Reviewing and reproducing "Membership Inference Attacks as Privacy Tools"

This is a student project at the University of Basel. I review and reproduce:

> Zhiqi Wang, Chengyu Zhang, Yuetian Chen, Nathalie Baracaldo, Swanand R. Kadhe, Lei Yu.
> **Membership Inference Attacks as Privacy Tools: Reliability, Disparity and Ensemble.**
> ACM CCS 2025. https://doi.org/10.1145/3719027.3744818 · extended version: [arXiv:2506.13972](https://arxiv.org/abs/2506.13972)
> Original code: https://github.com/RPI-DSPlab/mia-disparity

**This is not the authors' repository.** The paper, its ideas and the attack implementations are the work of the authors above. This repository has my reproduction (scripts, results and report), my earlier review report, and the small changes I needed to run their code.

## What the paper shows, in short

Membership inference attacks (MIAs) guess whether a data point was in a model's training set, and they are widely used to measure privacy risk. The paper shows two things:

- Running the **same attack** with a different random seed flags largely different members.
- **Different attacks** at the same false-positive rate also flag different members.

So a single run of a single attack underestimates the risk. The authors propose ensembles of attacks instead.

## What is in this repository

| Path | Contents |
|---|---|
| `report/project_report.tex`, `.pdf` | **Report of the programming project** (the reproduction): setup, results, performance, cost of the audit |
| `analysis/report_analysis.py` | Computes every number, table and figure of the project report from the raw results |
| `results/` | Its output: one CSV file per table of the report, plus the tidy raw measurements (`timings.csv`, `shadow_model_times.csv`, `attack_quality.csv`, ...) |
| `code/` | The authors' repository at commit [`71a2965`](https://github.com/RPI-DSPlab/mia-disparity/tree/71a2965), imported with `git subtree`, plus my changes |
| `code/experiment/mia_comp/slurm/` | My job scripts for sciCORE (SLURM): environment setup, pilot, benchmark, main run |
| `docs/REPRO_LOG.md` | Log of every change to the authors' code, the commands run, run times and errors |
| `docs/PLAN.md`, `docs/FINDINGS.md` | Plan of the reproduction and the report on the pilot and the main run |
| `demo/` | Notebooks of the live demo from the final presentation |
| `report/report.tex` | My earlier seminar report (review of the paper) and its supplement on the use of AI tools (`appendix.tex`/`.pdf`). The figures in `report/figures/wang2025-figs.pdf` are taken from the paper and cited there |
| `data/` | Raw results from sciCORE. Not in git (about 17 GB with the model checkpoints); see "Raw results" below |

## Reproducing the numbers of the report

The report's tables and figures need no GPU, only the saved attack scores and logs:

```bash
cd code && uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install "numpy<2" scikit-learn matplotlib        # versions used: results/pip_freeze_analysis.txt; cluster: results/pip_freeze_scicore.txt
cd .. && python analysis/report_analysis.py             # writes results/*.csv and report/figures/proj_*.pdf
cd report && latexmk -pdf project_report.tex
```

To repeat the experiments themselves on a SLURM cluster, run from `code/experiment/mia_comp/`:

```bash
bash slurm/setup_env.sh        # environment with the authors' pinned versions, downloads CIFAR
bash slurm/submit_pilot.sh     # one seed set per GPU type, authors' data loading
bash slurm/submit_stage1.sh    # main run, stage 1
bash slurm/submit_stage2.sh    # main run, stage 2
```

One seed set (all 7 attacks, CIFAR-10, ResNet-56) takes about 3.3 hours on an NVIDIA L40S. The scripts contain sciCORE partition names; change them for another cluster. Random seeds are fixed (data split 1, target model 0, attacks 0-15); cuDNN is not in deterministic mode, so results agree within the spread reported, not bit for bit.

### Raw results

`analysis/report_analysis.py` reads `data/scicore/mia_data_NOBACKUP/` (attack scores `pred_*.npy`, membership labels, `timings.log`, GPU logs, target-model logs) and `data/scicore/repo_run/logs/` (SLURM job logs). The submitted archive contains these files without the model checkpoints and dataset pickles (`*.pth`, `*.pkl`), which the job scripts regenerate. `analysis/make_artifact.sh` builds that archive.

### My changes to the authors' code

The changes are listed in `docs/REPRO_LOG.md` and marked in the source with an `[AI-generated: ...]` comment. In short:

- I made the run scripts configurable and stopped them from overwriting each other's files.
- I fixed one compatibility problem with newer PyTorch and one memory problem in the Augmentation attack. Neither fix changes the results.
- I found two bugs in the Augmentation attack that **do** change its results. I left them unfixed so the paper's numbers can be reproduced as published, and report them in the review.

To see every change, compare `code/` with the upstream repository at commit `71a2965`.

## Status

Done (November 2026): a smoke test on a laptop, a pilot on sciCORE, and the main run: 40 seed sets on five datasets (CIFAR-10 with 16 seeds; CIFAR-100, CINIC-10, Purchase-100 and Texas-100 with 6), plus one seed set with the target trained at batch size 128. 132 GPU-hours by the job accounting (`results/sacct.txt`). Main results, all in the project report:

- The single-attack AUCs of the paper's Table 1 reproduce within 0.012 (12 of 12 values, median over seeds).
- The two disparity claims hold. The ensemble detects about twice as many members as the best single attack at a fixed false positive rate, not five times.
- Eight data-loader workers make shadow-model training 2.3 times faster than the authors' code.
- Not reproduced: the other three image architectures and the paper's experiments on the causes of disparity.

## Licenses

- `code/` is the authors' code under the MIT License (`code/LICENSE.md`, © 2025 RPI-DSPLab). My changes in `code/` are under the same license.
- I did not put the paper's PDF in this repository, because the ACM copyright notice does not allow reposting it. Use the DOI or arXiv links above.

## Use of AI tools

I wrote the code changes, the job and analysis scripts, the plan and drafts of both reports with the help of Claude Code (Anthropic). Each report has a declaration of AI use; the supplement of the seminar report (`report/appendix.tex`) lists the tools and prompts. Generated code is marked in the source with an `[AI-generated: ...]` comment.
