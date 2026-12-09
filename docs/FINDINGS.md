# sciCORE pilot report: membership-inference reproduction

10 November 2026 (main-run sections added 15 November 2026) · Denys Verich

Exported from the Claude doc "sciCORE pilot report" (https://claude.ai/artifact/E7Ahni9ERd3gmDHbwK4fe3). Sections 1–8 cover the pilot (9–10 November); sections 9–12 cover stages 1 and 2 of the main run.

## Summary

The pilot ran on 9 November 2026 and worked: all 9 jobs ended as planned, and the CIFAR-10 / ResNet-56 attack AUCs match the paper's Table 1 to within 0.02. It used about 21 GPU-hours of the 30 planned.

Three findings change the plan for the full run:

1. **One seed set costs less than estimated:** 5.5 h on an L40S and 9.3 h on an A100, against 11.7 h in the plan. The A100 was 1.7× slower than the L40S.
2. **The GPUs were mostly idle.** GPU use was 11–30% while about one CPU core did all the work. Shadow-model training loads its data in the main process, so a small code change could make every job several times faster.
3. **The CIFAR-100 / WRN-32-4 target model looks wrong.** It ended at 62% train and 37% test accuracy, while shadow models of the same architecture reached 99.9% and 68%. This needs fixing before that part of the grid runs.

For the supervisors to decide: whether to adopt the data-loading change, which partition the bulk runs should use, and how many GPU-hours to request (section 7).

## What was run

The pilot ran one seed of CIFAR-10 / ResNet-56 with all 7 attacks, twice (once on each GPU type), plus a time-limited probe of the most expensive setting. These are the steps in PLAN.md, section D5.

| Job | GPU | Wall time | Outcome | What it checks |
| --- | --- | --- | --- | --- |
| Data split + target model | L40S / A100 | 2.6 / 3.5 min | Completed | Prerequisite for every attack |
| LiRA (20 shadow models) | L40S / A100 | 3.9 / 7.0 h | Completed | The most expensive attack |
| Reference (reuses LiRA's shadow models) | L40S / A100 | 4 / 11 min | Completed | That the shadow-model reuse works |
| Fast bundle (losstraj, calibration, Class-NN, Aug, LOSS) | L40S / A100 | 1.5 / 2.1 h | Completed | The other 5 attacks |
| CIFAR-100 / WRN-32-4 probe: target model + LiRA | A100 | 6.0 h | Stopped at 6 h, as intended | Worst-case time per shadow model |

The probe finished its target model and 9 of 20 shadow models before the time limit stopped it. Each job requested 1 GPU, 10 CPU cores and 32 GB of RAM. An earlier submission of the first job failed instantly and was resubmitted; it has no effect on the results.

## Results check: AUCs against the paper

The pilot reproduces the paper's CIFAR-10 / ResNet-56 numbers. Every AUC that Table 1 reports is within 0.02 of it on both GPUs, and the attacks come out in the same order. The target model reached 95–96% train and 79–80% test accuracy, which gives the moderate generalization gap the paper chose.

| Attack | AUC, paper (Table 1) | AUC, L40S | AUC, A100 | TPR @ 0.1% FPR, paper | TPR @ 0.1% FPR, L40S |
| --- | --- | --- | --- | --- | --- |
| Loss trajectory | 0.635 | 0.648 | 0.645 | 0.002 | 0.008 |
| Calibration | 0.603 | 0.613 | 0.613 | 0.005 | 0.004 |
| Reference | 0.608 | 0.607 | 0.598 | 0.010 | 0.011 |
| LiRA | 0.585 | 0.586 | 0.568 | 0.005 | 0.004 |
| Aug | not in Table 1 | 0.581 | 0.569 | | 0.001 |
| Class-NN (shokri) | not in Table 1 | 0.571 | 0.567 | | 0.001 |
| LOSS (yeom) | not in Table 1 | 0.553 | 0.549 | | 0.000 |

- The L40S and A100 runs differ by up to 0.018 AUC, which is the seed-to-seed variation expected from GPU nondeterminism. One seed is not enough to say more.
- TPR at 0.1% FPR is based on only about 15 of 15,000 non-members, so differences in that column are noise.
- The paper's ACC column is not comparable yet. Our check measures accuracy at a fixed 0.5 threshold, which is about 0.50 for score-based attacks. The paper most likely uses the best threshold.

## Timing: measured against the plan

A full seed set (all 7 attacks plus the target model) took 5.5 h on an L40S, under half the plan's 11.7 h. The plan's figures come from the paper's appendix C.1 (L40S) plus my own estimates.

| Step | Plan estimate (L40S) | Measured, L40S | Measured, A100 |
| --- | --- | --- | --- |
| Target model + data split | ~30 min | 2.5 min | 3.4 min |
| LiRA (20 shadow models + queries) | 580 min | 231 min (11.2 min per shadow) | 419 min (20.4 min per shadow) |
| Reference | ~30 min | 4 min | 11 min |
| Fast bundle, total | ~90 min | 92 min | 126 min |
|  Aug | ~30 min | 68 min | 84 min |
|  Loss trajectory | 17 min | 12.6 min | 21 min |
|  Calibration | 5 min | 8.5 min | 15 min |
|  Class-NN (shokri) | ~30 min | 3 min | 5.6 min |
|  LOSS (yeom) | ~5 min | < 1 min | < 1 min |
| **One seed set** | **11.7 h** | **5.5 h** | **9.3 h** |

- **The A100 is 1.7× slower than the L40S** for this workload, which is the opposite of what the plan assumed. Section 5 explains why.
- **The worst case is smaller than assumed.** A WRN-32-4 shadow model on CIFAR-100 took 38.3 min on an A100, 1.9× a ResNet-56 shadow on CIFAR-10. The plan assumed 3.3× (1.67 for the extra epochs × 2.0 for the larger model). Its LiRA job now projects to about 13 h, not 32 h, so it fits in one 1-day job.
- **Aug is now the slowest of the fast attacks**, at roughly 75% of the bundle. Class-NN was much cheaper than estimated.

## Why the GPUs sat idle

The jobs were limited by the CPU, not the GPU: one CPU core prepared the training batches and the GPU waited for them. This is probably also why the A100 nodes were slower.

| Job | Mean GPU use, L40S / A100 | CPU efficiency (of 10 cores) |
| --- | --- | --- |
| Target model | 65% / 50% | 22–24% |
| LiRA | 29% / 30% | 10% |
| Reference | 23% / 20% | 12–21% |
| Fast bundle | 11% / 12% | 12% |
| WRN-32-4 probe | – / 45% | 10% |

- About 10% of 10 cores means roughly one core was busy the whole time while the other nine were idle.
- The cause is in the code: LiRA's shadow-model training (`miae/attacks/lira_mia.py`, line 233) creates its data loaders without `num_workers`, so loading and augmenting images runs in the main Python process. The target-model training uses 2 loader workers and kept the GPU at 50–65%.
- If the A100 nodes have slower CPU cores than the L40S nodes, that would explain why the faster GPU finished later.

**Proposed fix:** give the training data loaders about 8 workers (matching the 10 requested cores), or keep CIFAR on the GPU and augment there. The speed-up is not measured yet; a 2-shadow-model test job (about 1 GPU-hour) would show it. The change does not alter the method, but it changes the order of random augmentations, so results will not be bit-identical to the unchanged code. It should be recorded in REPRO_LOG.md as a deviation.

## Problems found

The WRN-32-4 target model is the only result that looks wrong. It blocks the CIFAR-100 / WRN part of the main grid until it is explained.

| Model (CIFAR-100, WRN-32-4, 100 epochs) | Train accuracy | Test accuracy | Final loss | Training time |
| --- | --- | --- | --- | --- |
| Target model | 62% | 37% | 0.22 | 7.6 min |
| LiRA shadow model #0 | 99.9% | 67.6% | 0.008 | ~38 min |

- The two models share the architecture, dataset and epoch count but are trained by different code (`obtain_pred.py` for the target, the LiRA class for the shadows). The shadow model behaves as expected and the target does not.
- A final loss of 0.22 does not fit 62% train accuracy. Either the target training differs in a setting (learning rate, batch size, augmentation), or its accuracy is measured or logged wrongly.
- An underfit target would make every attack look weaker on that setting, and the paper uses CIFAR-100 to show the overfit regime.
- The CIFAR-10 / ResNet-56 target trained by the same code looks normal (95–96% train, 79–80% test).

Smaller issues, all fixed or harmless:

- The report script printed no AUCs, because the virtual environment is only activated inside jobs. Running the check inside the environment works; the script should activate it itself.
- `sacct` reports TotalCPU as 0 on sciCORE, so CPU use has to be read from `seff`. Its Perl warnings come from the cluster's own installation.
- Only 2 of the 12 dataset × architecture combinations were timed. VGG-16, MobileNetV2 and CINIC-10 are still estimates.

## Follow-up checks (10 November 2026)

Four short jobs resolved the two main open questions. The WRN-32-4 target was undertrained because of its batch size, and loader workers make shadow-model training about 2.2× faster on both GPU types.

**Cause of the WRN-32-4 problem: batch size.** The released code trains the target at batch size 512 (`obtain_pred.py`) but the LiRA shadow models at 128, because LiRA reads a different config key (`shadow_batchsize`, default 128). The shadow models also train on 30,000 images rather than 15,000. Together that gives the target about 2,900 weight updates against about 23,000 per shadow model. The paper says target and shadow models are trained the same way (Appendix A.1) and gives no batch size.

| WRN-32-4 / CIFAR-100 target model | Train acc., clean | Train acc., BatchNorm batch stats | Test acc., clean |
| --- | --- | --- | --- |
| Pilot, batch size 512 (authors' code) | 67.2% | 82.0% | 39.5% |
| Retrained, batch size 128 | 97.7% | 97.0% | 54.1% |
| ResNet-56 / CIFAR-10 target, for comparison | 96.3% | 91.7% | 80.5% |

At batch size 128 the target converges and the BatchNorm gap disappears. Training time was unchanged at about 7.6 min, because the job is limited by data loading.

**Speed-up from data-loader workers** (2 CIFAR-10 / ResNet-56 shadow models per setting, same node):

| GPU (node CPU) | 0 workers, authors' code | 8 workers | Speed-up | 20 shadows with 8 workers |
| --- | --- | --- | --- | --- |
| L40S (AMD EPYC 9554) | 11.2 min | 4.9 min | 2.3× | 1.6 h |
| A100 (AMD EPYC 7742) | 20.7 min | 9.4 min | 2.2× | 3.1 h |

- Shadow-model accuracy is unchanged by the workers (99.5–99.6% train, 88.7–88.8% test).
- The A100 nodes use an older CPU generation (EPYC 7742 against 9554), which explains why they stay about 2× slower than the L40S even with workers.
- Mean GPU use was still only 35–38%, so GPU-side augmentation could speed things up further.
- The change is opt-in (`num_workers` in `LiraAuxiliaryInfo`, default 0 = the authors' behaviour) and not yet wired into `obtain_pred.py`. The other attacks' shadow training would need the same change.

**New decision for the supervisors:** train the target models at batch size 512 as in the authors' code, or at 128 so that they match the shadow models as the paper describes? This affects every target model in the grid, not only WRN-32-4. It also matters for LiRA, which assumes the shadow models are trained like the target.

## Revised cost and resources

At today's code speed, the full reproduction needs about 2,250 A100 GPU-hours (about 2,600 with a 15% margin), down from 3,300 in the plan. This is a rough scaling of the plan's job list by the measured seed-set times, so treat it as an upper estimate.

| Scenario | GPU-hours | Wall-clock if never queued | Basis |
| --- | --- | --- | --- |
| Plan (PLAN.md D3) | 2,850 (3,300 with margin) | ~5 days | 11.7 h per seed set |
| Bulk on A100, current code | ~2,250 | ~4 days at 24 GPUs | 9.3 h per seed set (×0.79) |
| Bulk on L40S, current code | ~1,350 | ~14 days at 4 GPUs (1-day QoS) | 5.5 h per seed set (×0.47) |
| Either, with the data-loading fix | lower; not measured yet | | Needs the test job in section 5 |

- Both estimates are likely high, because the worst-case multiplier came out at 1.9×, not the assumed 3.3×. VGG-16, MobileNetV2 and CINIC-10 have not been timed.
- The L40S is faster per job, but sciCORE allows only 4 L40S GPUs at once for jobs over 6 h, against 24 A100s. A ResNet-56 LiRA job (3.9 h on L40S) fits the 6-hour QoS, which allows 16 GPUs, but with little margin.

Resource settings for the bulk jobs, from the measured use:

| Setting | Plan | Proposed | Measured basis |
| --- | --- | --- | --- |
| `--mem` | 32 GB | 8 GB | Peak 4.2 GB (fast bundle); 1.4 GB for the WRN probe |
| `--cpus-per-task` | 10 | 10 with the loader fix, else 2 | About 1 core used today |
| GPU memory | ≥ 16 GB | any GPU in use | Peak 12.3 GB (WRN-32-4) |
| LiRA walltime, ResNet-56 | 16 h | 12 h on A100 | 7.0 h measured |
| LiRA walltime, WRN-32-4 | 2 × 24 h | 1 × 24 h | ~13 h projected |
| Fast bundle walltime | 3 h | 4 h | 2.1 h on A100 |

## Next steps and decisions

I propose two short follow-up checks (a few GPU-hours) before submitting the main grid, then updating the cost table in PLAN.md and requesting the GPU-hours.

- [ ] Find why the WRN-32-4 target model underfits: compare its training settings and accuracy logging with the shadow-model code, then retrain it and check that it reaches high train accuracy.
- [ ] Add data-loader workers to shadow-model training and run a 2-shadow-model test on L40S and A100 to measure the speed-up.
- [ ] Optionally time one target model and a few shadow models each for VGG-16, MobileNetV2 and CINIC-10, the combinations not yet measured.
- [ ] Update the PLAN.md cost tables (D2–D4) and the sbatch resource settings with the measured numbers.
- [ ] Make the pilot report script activate the virtual environment so it prints the AUCs.

Decisions for the supervisors:

1. **Data-loading fix:** is a change that speeds up training without changing the method acceptable in a reproduction, if it is recorded as a deviation?
2. **Partition:** run the bulk on A100 (24 GPUs at once, slower per job) as planned, or move more onto L40S (faster per job, 4 GPUs at once for long jobs)? The answer may change once the fix is measured.
3. **GPU-hour request:** ask for the revised ~2,600 A100 GPU-hours now, or wait for the follow-up checks to firm up the number?
4. **Fig. 6 shadow-model counts:** confirm the recommended reduced set (20, 60, 100 for LiRA and Reference; 1, 3, 7, 13 for calibration).

## Main run: stages 1 and 2 (10–12 November 2026)

Both stages of the reduced reproduction completed without a failed job: 28 image seed sets and 12 tabular seed sets, all on L40S with at most 3 GPUs at once. Every seed set passed `check_preds.py` (all attacks present, shape 30,000). Results were copied locally on 15 November and verified by checksum against sciCORE.

| Stage | Dates | What ran | Slurm jobs | Compute |
| --- | --- | --- | --- | --- |
| 1 | 10–11 Nov | CIFAR-100 and CINIC-10 splits and targets; CIFAR-10 seeds 0–5, CIFAR-100 seed 0, CINIC-10 seed 0; CIFAR-10 seed 0 with the target at batch size 128 | 30997054–56 | 31.4 GPU-h (Slurm accounting) |
| 2 | 11–12 Nov | CIFAR-100 and CINIC-10 seeds 1–5, CIFAR-10 seeds 6–15; Purchase-100 and Texas-100 splits and MLP targets; their seeds 0–5 (6 attacks, no Aug) | 31306700–02 | 77.6 h attack time (`timings.log`) |

Runtime per seed set and target-model accuracy (ResNet-56 for images, MLP for tabular, target batch size 512):

| Dataset | Seeds | Hours per seed set | Target train / test accuracy |
| --- | --- | --- | --- |
| CIFAR-10 | 0–15 | 3.17–3.35 | 96% / 80% |
| CIFAR-100 | 0–5 | 4.57–4.63 | 96% / 47% |
| CINIC-10 | 0–5 | 3.65–3.86 | 81% / 61% |
| Purchase-100 | 0–5 | 0.14–0.15 (LiRA 5 min) | 100% / 79% |
| Texas-100 | 0–5 | 0.25–0.26 (LiRA 10 min) | 100% / 54% |

- Mean GPU use was 32–47% for image seed sets and 6–11% for tabular ones; peak GPU memory 5.4 GB.
- Stage 2's figure is attack time only. In stage 1, attack time (27.8 h) was about 10% below the Slurm total, so stage 2 is likely about 85 GPU-hours. With the pilot (~22.5) the project has used roughly 140 GPU-hours.
- The planned extra seeds of the batch-size comparison (`BS128_SEEDS`) were not submitted, so that comparison still rests on seed 0 only.

## Attack results against the paper's Table 1

Averaged over seeds, 11 of the 12 single-instance AUCs in Table 1 are reproduced within 0.012. The exception, CINIC-10 loss trajectory, is pulled down by two outlier seeds; its median (0.671) matches the paper (0.673). Seed-to-seed spread is small: at most 0.012 AUC for LiRA, Reference and calibration.

| Dataset | Attack | AUC, paper | AUC, ours: mean [min–max] | TPR @ 0.1% FPR, paper | TPR @ 0.1% FPR, ours (mean) |
| --- | --- | --- | --- | --- | --- |
| CIFAR-10 (16 seeds) | Loss trajectory | 0.635 | 0.644 [0.584–0.655] | 0.002 | 0.009 |
| | Reference | 0.608 | 0.608 [0.604–0.615] | 0.010 | 0.010 |
| | LiRA | 0.585 | 0.582 [0.576–0.588] | 0.005 | 0.004 |
| | Calibration | 0.603 | 0.614 [0.608–0.622] | 0.005 | 0.005 |
| CIFAR-100 (6 seeds) | Loss trajectory | 0.852 | 0.850 [0.846–0.856] | 0.042 | 0.039 |
| | Reference | 0.813 | 0.819 [0.815–0.823] | 0.034 | 0.046 |
| | LiRA | 0.802 | 0.809 [0.808–0.811] | 0.034 | 0.038 |
| | Calibration | 0.721 | 0.726 [0.720–0.730] | 0.008 | 0.009 |
| CINIC-10 (6 seeds) | Loss trajectory | 0.673 | 0.654 [0.593–0.672] | 0.008 | 0.006 |
| | Reference | 0.615 | 0.610 [0.606–0.612] | 0.005 | 0.006 |
| | LiRA | 0.601 | 0.596 [0.593–0.599] | 0.003 | 0.003 |
| | Calibration | 0.623 | 0.623 [0.618–0.635] | 0.002 | 0.005 |

- **Attack ranking:** matches the paper on CIFAR-100 and CINIC-10 (using the median for loss trajectory). On CIFAR-10, calibration and Reference swap places; they differ by only 0.006 AUC.
- **TPR at 0.1% FPR** rests on about 15 of 15,000 non-members, so gaps such as CIFAR-100 Reference (0.046 against 0.034) are within noise.
- **Attacks not in Table 1, image datasets (mean AUC):** Aug 0.578 / 0.667 / 0.576, Class-NN 0.573 / 0.667 / 0.594, LOSS 0.553 / 0.702 / 0.540 on CIFAR-10 / CIFAR-100 / CINIC-10.

**Tabular datasets.** The paper gives no numbers for Purchase-100 or Texas-100, so these can only be compared with its figures. Mean AUC over seeds 0–5:

| Attack | Purchase-100 AUC | Texas-100 AUC | Texas-100 TPR @ 1% FPR |
| --- | --- | --- | --- |
| Reference | 0.731 | 0.841 | 0.271 |
| LiRA | 0.730 | 0.838 | 0.204 |
| Loss trajectory | 0.674 | 0.789 | 0.083 |
| Calibration | 0.662 | 0.715 | 0.049 |
| LOSS | 0.665 | 0.713 | 0.000 |
| Class-NN (shokri) | 0.538 | 0.504 | 0.010 |

The shadow-model attacks (Reference, LiRA) lead clearly on tabular data. Class-NN is at chance level on Texas-100 (0.499–0.509 across seeds), which is worth checking against the paper's figures.

## Batch-size and loader-worker checks

Training the target at batch size 128 (like the shadow models) instead of the authors' 512 raises LiRA and Reference AUC by about 0.06, six times the seed-to-seed spread. The other attacks barely move. Measured on CIFAR-10 seed 0, same data split; target accuracy 96% / 80% at 512 and 99% / 84% at 128.

| Attack | AUC, batch 512 → 128 | TPR @ 1% FPR, batch 512 → 128 |
| --- | --- | --- |
| Reference | 0.606 → 0.669 | 0.040 → 0.075 |
| LiRA | 0.583 → 0.645 | 0.018 → 0.060 |
| Aug | 0.581 → 0.600 | 0.007 → 0.008 |
| LOSS | 0.553 → 0.581 | 0.000 → 0.000 |
| Class-NN | 0.571 → 0.578 | 0.011 → 0.009 |
| Calibration | 0.613 → 0.615 | 0.026 → 0.027 |
| Loss trajectory | 0.648 → 0.647 | 0.044 → 0.044 |

- The paper's LiRA and Reference values match the 512 setting, so its attack ranking probably reflects the target/shadow training mismatch: with matched training, Reference (0.669) would overtake loss trajectory (0.647) on CIFAR-10.
- **Loader workers do not change the results.** The pilot's seed 0 (0 workers, authors' code) lies inside the spread of stage-1 seeds 0–5 (8 workers): LiRA AUC 0.586 against 0.577–0.587, Reference 0.607 against 0.606–0.609. Attacks that do not use LiRA's shadow models reproduced the pilot's predictions exactly on seed 0.

## Open issues

The loss-trajectory outlier seen in stage 1 recurred in stage 2, so it is a property of the attack, not a one-off.

| Seed set | Loss-trajectory AUC | Other seeds of that dataset | TPR @ 1% FPR |
| --- | --- | --- | --- |
| CIFAR-10 seed 3 | 0.584 | 0.641–0.655 (15 seeds) | 0.040 (normal) |
| CINIC-10 seed 1 | 0.593 | 0.670–0.672 (seeds 2–5) | 0.042 (normal) |
| CINIC-10 seed 0 | 0.645 | 0.670–0.672 (seeds 2–5) | 0.035 (normal) |

- In 3 of 28 image seed sets, the AUC drops by 0.03–0.08 while the low-FPR TPR stays normal. The final attack classifier is not logged, so the cause is unknown. For the report, either give the median alongside the mean or log that classifier and rerun one affected seed (about 20 min).
- This also explains the stage-1 CINIC-10 gap (0.645 against the paper's 0.673): seed 0 was a low instance.
- The batch-size comparison rests on one seed. Two more seeds (`BS128_SEEDS="1 2"`, about 6.6 GPU-hours) would make it a reportable result.
- Slurm accounting (states, elapsed time, memory) for stage 2 is not collected yet; sciCORE was unreachable on 15 November. Run `bash slurm/stage_report.sh slurm/stage2_jobs.txt` on login12.
- The repository clone on sciCORE has uncommitted changes. For the report, confirm they match commit `d077ec6` so the runs can be tied to a commit.
