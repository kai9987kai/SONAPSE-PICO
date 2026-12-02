# SONAPSE-PICO — first campaign report (2026-12-02)

Status: **exploratory** (1–3 training seeds per arm; CPU only, ~4 h total compute). Nothing here is confirmatory.

## What was built
- New task infrastructure: a 13×13 partially observable grid world (5×5 egocentric view, 5 resources, 60 steps) with procedurally generated layouts. The train, validation and test splits use disjoint seed ranges, decided before any data was generated. **This is new infrastructure, not reused central-bank evidence.** No central repositories or Hugging Face artifacts were inventoried in this pass (see gaps).
- Experts: a non-privileged mapping/frontier expert (same information as the student) and a privileged full-map BFS oracle.
- Students: a GRU baseline and a region-structured block-sparse gated recurrent connectome (4 regions, chain + feedback + skip blocks; only existing blocks are stored).
- Training: behaviour cloning + one bounded DAgger round, output KD (T=2), Procrustes hidden KD (refit every 10 epochs), shuffled-pair and learned-projection controls, structured pruning (random / magnitude / causal), recovery fine-tuning, PTQ (FP32/FP16/INT8/INT4) and INT4 QAT.
- `.pico` v1 binary format: per-row INT8/packed-INT4 weights with FP16 scales and a SHA-256 checksum. Loading is bounds-checked and never uses pickle. A NumPy-only runtime and a byte inspector are included.
- Clean-process evaluator (`python -I`, torch import blocked, sockets disabled, empty temp cwd). Local GUI with a live continued-learning mode.
- 18 unit tests, all passing.

## Q1 — Exact standalone bytes per tier
| Tier | model.pico | manifest.json | **Package total** | Budget | Compliant |
|---|---:|---:|---:|---:|---|
| PICO-1 | 129,896 | 1,661 | **131,557** | 1,000,000 | yes |
| PICO-3 | same artifact | | 131,557 | 3,000,000 | yes |
| PICO-5 | same artifact | | 131,557 | 5,000,000 | yes |

Under the pre-set rule (highest validation success under budget), the same model won all three tiers: GRU-256 with INT4 QAT (SHA-256 `96d2bff1…12a5`). Larger candidates that fit the bigger tiers did **not** beat it on validation (GRU-512 INT4-QAT: 81.0%; GRU-768 INT4/INT8: 82.0–82.7%; GRU-256 INT4-QAT: 83.3%). With this data and task, extra bytes did not buy capability.

Byte allocation of model.pico:
- INT4 weights: 119,936 B
- FP16 scales: 3,080 B
- FP32 biases: 6,160 B
- Header, padding and checksum: 720 B

Runtime footprint, reported separately:
- `runtime.py`: about 9 KB
- NumPy as installed: 31.4 MB
- The Python interpreter is not counted.

**The full runnable application is NOT under 5 MB**; only the model assets are. Measured peak RSS was about 65 MB (mostly the Python + NumPy process). Weights are dequantized to FP32 at load, so storage is INT4 but compute is FP32. No native INT4 speed is claimed. Single-step latency at batch 1 is about 108 µs (629 µs on the first, cold run).

## Q3 — Retention on locked test data (evaluated once, after selection)
| Condition (n) | Package (131 KB) | Teacher GRU-256 FP32 | Mapper expert | Privileged oracle |
|---|---:|---:|---:|---:|
| Test (1000) | **80.7%** [78.1, 83.0] | 77.5% [74.8, 80.0] | 94.3% [92.7, 95.6] | 100% |
| Sensor noise 5% (500) | 9.2% | 9.8% | 17.8% | 100% |
| 15×15, 6 res, 90 steps (500) | 79.4% | 77.2% | 98.6% | 100% |
| Wall density 0.28 (500) | 61.2% | 60.8% | 89.2% | 100% |

- Retention vs the verified non-privileged expert is 80.7 / 94.3 = **85.6%**. That **fails** the prompt's targets (≥95% retention, ≥90% absolute).
- The student slightly beats its learned teacher (+3.2 pp; the confidence intervals overlap).
- The algorithmic baseline beats every learned model on every condition. Sensor noise breaks everything except the privileged oracle.
- The main limiter is imitation quality (one DAgger round, about 4.5k episodes), not bytes.

## Q2 — Plato's Key
The method was checked against the source: Hazy Research blog, 2026-11-25. Centred orthogonal Procrustes; scale = match recipient spread (norm ratio); no code released. Both the `norm` and `lsq` scale variants are implemented and kept distinct.

- **Frozen-LLM replication: not done.** The protocol needs 1.5B–27B LLMs and 8,800 facts, which is infeasible on this CPU in this pass.
- **Labelled analogue (P01):** two independently trained frozen GRU-256 policies. The donor's state is mapped into the recipient mid-episode.

On 102 cases where the recipient's own state chose a different action, the recipient switched to the donor's action at these rates:

| Arm | Transfer |
|---|---:|
| Procrustes (norm scale) | 87.3% |
| Procrustes (lsq scale) | 86.3% |
| Procrustes (no scale) | 87.3% |
| PCA-64 then Procrustes | 88.2% |
| PCA-16 then Procrustes | 75.5% |
| Ridge / learned linear | 90.2% |
| Random orthogonal map | 51.0% |
| Shuffled calibration pairs | 50.0% |
| No intervention | 0% |
| Self-swap reference | 76.5% |

- Alignment transfers behaviour far above the random and shuffled controls. As in the blog, ridge is about as good as the rotation.
- Self-swap scores below the rotation because B's own state on X sometimes disagrees with A's action. This metric is "agree with the donor".
- **Distillation (P03/P04):** mean validation success, 3 seeds (GRU-64) or 2 seeds (connectome):

| Family | A sup | B +KD | C +Procrustes | C shuffled | C learned proj |
|---|---:|---:|---:|---:|---:|
| GRU-64 | 73.1 ± 2.0 | 73.7 ± 1.2 | 75.7 ± 0.9 | 74.8 ± 1.6 | 74.7 ± 1.0 |
| Connectome 4×16 | 65.3 | 65.7 | 67.2 | 67.8 | 68.3 |

Procrustes hidden KD is **not distinguishable from the shuffled-pair or learned-projection controls**. This is a null result, and with this few seeds it is not evidence of equivalence. Output KD adds little over supervised training here.

## Q4 — Connectome vs GRU (P06)
At about 13k parameters the connectome (65–68%) is below GRU-32 at 8.7k parameters (67–68%) and GRU-64 at 23k parameters (73–76%). It is also about 4× slower to train in this Python loop. No evidence yet that the connectome structure helps.

## Q5 — Pruning (P07/P09), GRU-64, INT8, validation success (unpruned base: 76.3%)
| Pruned | Random → +FT | Magnitude → +FT | Causal → +FT |
|---|---|---|---|
| 25% | 48.0 → 70.0 | 41.0 → 64.3 | 57.3 → **75.0** |
| 50% | 31.7 → 61.3 | 6.7 → 56.0 | 25.7 → **62.7** |

- Causal (ablation-based) importance wins both before and after recovery fine-tuning. Magnitude importance is worst.
- Recovery fine-tuning recovers most of the damage at 25% pruning, but not at 50%.
- Compacted and masked networks are verified equivalent by a unit test.

## Q6 — INT4 vs INT8 (P10)
- GRU-64: INT8 26.1 KB at 76.3%; INT4 PTQ 14.6 KB at 70.7%; **INT4 QAT 14.6 KB at 76.3%**.
- GRU-256: INT4 QAT 129.9 KB at 83.3%.
- INT4 roughly halves the file after scale overhead (about 5% of the file at H=64). QAT is needed to recover accuracy.
- RAM is the same as INT8 because weights are dequantized at load.

## Q7–Q8 — Not yet run
Procedural topology and weight sharing (P11), fixed-budget regrowth (P12), continual learning (P13) and the secondary language demonstrator were **not run**. The GUI's live-learning mode (bounded DAgger + replay, budget-checked snapshots) is infrastructure for P13. It has not been evaluated as an experiment.

## Q9 — Offline independence
**Verified.** A fresh `python -I` process (torch import blocked, socket connect disabled, empty temp directory) ran 2,500 episodes per tier. Tested on Windows 11 CPU only.

## Q10 — Smallest useful model; what failed; next experiments
- A 14.6 KB GRU-64 (INT4 QAT) reaches 76% validation success; a 131.6 KB model reaches 81% on test. Beyond about 130 KB, size bought nothing.
- What failed:
  - meeting the 95% retention target
  - showing that alignment KD helps
  - showing that the connectome beats a GRU
  - robustness to sensor noise
- Recommended next steps:
  1. More DAgger rounds and data. These should close most of the gap to the expert, and the live-learning mode already does this.
  2. Confirmatory 5-seed runs of P03/P04 at GRU-32/64, where the teacher-student gap is largest.
  3. A memory-critical task variant (cue then delayed goal) for P06.
  4. Inventory of the SUPERMIX/SONAPSE central banks, to swap in real teachers and environments.

## Live continued learning on PICO-1 (GUI mode, 10 rounds × 500 DAgger episodes)
| Run | Setup | Validation (300) | Outcome |
|---|---|---|---|
| v1 | lr 5e-4, labels only | 83.3% → dropped to 72.0% (round 7), 78.3% at round 10 | Degraded; nothing promoted |
| v2 | lr 1e-4, + teacher output KD, keep-best | 83.3% → best 83.7% (round 2), later rounds rejected | Stable, but no real gain |

- v2 round 2 on the locked test set: **80.5%** vs the original's 80.7% (n=1000). Robustness conditions were also unchanged (noise 9.4%, 15×15 78.2%, dense walls 60.6%).
- Conclusion: about 8k extra on-policy DAgger episodes did not move this 131 KB model. The bottleneck is not more data of this kind. The original `exports/pico-*` packages are unchanged.
- The test set has now been used twice, once for the tier packages and once for this check. Treat later test comparisons with that in mind.

## Gaps vs the master prompt (honest)
- Central-bank discovery was not performed. No external teachers were used; the teacher is a GRU trained in-project.
- Frozen-LLM Plato's Key replication was not done; only the labelled analogue.
- Most comparisons use 1–3 seeds (exploratory). The size sweep uses 1 seed per size.
- P11–P13, P15 (language) and P17 (full factorial ablation) were not run.

## Reproduce
See `README.md`. Raw logs: `reports/raw*`. JSON: `reports/*.json`. Exported candidates: `exports/candidates/`.
