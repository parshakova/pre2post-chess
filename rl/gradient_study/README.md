# 20M chess GRPO gradient study

Start every run from the released `model_20m_5.3B` SFT checkpoint. Pretraining,
SFT, the puzzle splits, and GRPO settings stay fixed. This implementation compares
AdamW and Muon with auxiliary AdamW. Other optimizers belong in `optimizers.py`;
the whitening methods are not implemented here.

| Setting | Configuration |
| --- | --- |
| Batch | 64 prompts × 8 responses = 512 trajectories |
| Actor update | One complete forward/backward, accumulation 1, one epoch |
| Sequence limits | 512 prompt + 2,560 response tokens |
| GRPO | Binary complete-solution reward; group-standardized advantages; token-mean loss; clipping 0.2; KL 0.001; no entropy bonus |
| Sampling | Temperature 1, top-p 1; independently seeded requests |
| Precision | BF16 transformer, FP32 output projection, gradient checkpointing, FlashAttention |
| GPU layout | Four independent one-GPU trials in each gpuxl allocation |
| Storage | `/mnt/ceph/users/tparshakova/chess-gradient-study-20m` |

Gradient checkpointing recomputes activations during backward. It does not split
the training batch. The runner rejects gradient accumulation and multiple updates
per rollout batch. Whether the full worst-case batch fits must be established on
the target GPU by the memory smoke test; parameter count alone is insufficient.

## Learning-rate sweep

| Optimizer | Six learning rates | Tuning seeds | Runs |
| --- | --- | --- | --- |
| AdamW | 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4 | 101, 202, 303 | 18 |
| Muon | 5e-6, 1.5e-5, 5e-5, 1.5e-4, 5e-4, 1.5e-3 | 101, 202, 303 | 18 |

Every screening run lasts 200 updates. The CLI accepts 4–8 distinct rates per
optimizer and exactly three distinct tuning seeds, disjoint from main seeds
11, 22, 33. The default sweep has 36 runs, 7,200 updates and 3,686,400 training
trajectories, excluding evaluation. Nine Slurm array elements each run four trials;
`%1` allows only one four-GPU allocation at once.

Select each optimizer's LR by the mean development pass@1 at steps 100 and 200,
averaged over all three tuning seeds. Report seed scores and standard deviation.
Exact ties choose the smaller LR; a grid-edge winner is flagged for review.
There are six main runs: two optimizers × three fresh seeds × 2,000 updates.
Their training budget is 6,144,000 trajectories. No test results enter selection.
The default 13 frozen probes add 851,968 trajectories (about 14% of the main
training trajectory budget), plus extra backward work for component diagnostics.
Increasing all probes to 1,024 batches would add 6,815,744 trajectories; use that
larger budget selectively when the preliminary tail diagnostics warrant it.

| Primary source | Disclosed RL learning rate | Interpretation |
| --- | --- | --- |
| [Pre2post, Appendix C.4](https://arxiv.org/html/2607.16097v2#A3.SS4) | 1e-5 | Reported recipe; no demonstrated sweep winner. Our batch and response budget differ. |
| [DeepSeekMath, §4.2](https://arxiv.org/html/2402.03300#S4.SS2) | Policy 1e-6 | Original GRPO reference, for a much larger model. |
| [Official Qwen3 GRPO example](https://github.com/QwenLM/Qwen3/blob/main/docs/source/training/ms_swift.md) | 1e-6 | Full-parameter Qwen3-8B example; not a disclosed best production LR. |
| [Kimi K3 report](https://arxiv.org/html/2607.24653) | No numeric RL LR found | Does not provide a numeric GRPO LR to transfer. |
| [Kimi K2, Algorithm 1 and §3.2.3](https://arxiv.org/html/2507.20534) | No numeric RL LR found | Supports Muon update scaling; its RL objective differs from vanilla GRPO. |

Muon applies to original hidden-layer matrices, with momentum 0.95, Nesterov,
five Newton–Schulz iterations with per-iteration
[Polar Express coefficients](https://github.com/NoahAmsel/PolarExpress/blob/f717e2c6b3ef6f67a5e00ab7f5371a85377e6fbe/polar_express.py)
and direction scaling `0.2 * sqrt(max(shape))`.
The coefficient table is generated with `l=1e-3`, `num_iters=10`, degree 5,
`safety_factor_eps=1e-2`, and `cushion=0.02`; five iterations use its first five
triples. Input normalization divides by `1.01 * Frobenius norm + 1e-7`, matching
the authors' reference. Beyond ten iterations, the last triple is repeated.
Embeddings, the tied output head, normalization, and other nonmatrix parameters
use auxiliary AdamW at 1e-5. Both arms use Adam betas (0.9, 0.999), epsilon 1e-8,
weight decay 0.01, and a constant LR. The proposed 5× Muon grid compensates
approximately for its 0.2 direction RMS; it is a starting hypothesis, not a
published best LR. Parameter grouping, scaling, and auxiliary LR affect LR meaning.

## What is measured

Do not infer a sampling distribution by pooling different coordinates or different
training steps. At the same parameters, the raw gradient estimator is independent
of the optimizer. Optimizers change future checkpoints and parameter updates.

| Measurement | Collection | Purpose |
| --- | --- | --- |
| Raw gradient norm, maximum, per-block norms, consecutive cosine | Before clipping, every training update | Spikes, scale, temporal alignment |
| Actual update norm, relative update norm, clipping/skipped flag | After every update | Optimizer action and stability |
| Fixed 4,096 coordinates across original parameter blocks | Every update; compressed files every 32 updates | Small, reproducible traces; labeled nonstationary |
| Reward, mixed-group fraction, success-count histogram 0…8 | Every update | GRPO's all-fail/all-pass zero-advantage groups |
| Generated/retained tokens, lengths, stop reasons, KL, sampled-token surprisal, timing | Every update | Length effects, policy drift, entropy proxy, efficiency |
| Frozen probes | Shared SFT at step 0; each main run at 500 and 2,000 | Repeated estimates at fixed parameters and the same fixed 64 prompts |
| Full-vector mean, covariance trace, debiased squared signal, noise/signal | 128 fresh rollout batches per frozen probe | Monte Carlo variability without full covariance storage |
| Coordinate skew, excess kurtosis, Q95/Q50, Q99/Q50 of absolute median deviations | Across repeated frozen batches | Asymmetry and finite-sample tail shape |
| SD/(1.4826 MAD), fraction beyond 3 robust sigma; constant/zero-MAD fractions | Across repeated frozen batches | Outliers and GRPO zero inflation |
| Normal Q-Q plots, 95% simultaneous Gaussian simulation envelopes | Fixed coordinates and fixed projections in representative blocks | Visual Gaussian comparison without pooling unequal coordinates |
| Shapiro–Wilk W/p and BH-adjusted q | Per coordinate | Gaussian discrepancy, not a tail classifier |
| Covariance eigenvalues, top share, participation rank | Fixed ≤64-coordinate subspaces per block | Anisotropy; explicitly a sketch, not full-matrix rank |
| Reward-gradient and KL-gradient coordinates | First 32 batches of each probe | Identify whether shape comes from reward or KL |

Gaussian references: excess kurtosis 0, skew 0, absolute-deviation Q95/Q50 ≈2.91,
Q99/Q50 ≈3.82, SD/(1.4826 MAD) ≈1, and three-robust-sigma exceedance ≈0.27%.
Outward Q-Q tails suggest heavier tails than Gaussian over the observed range;
inward tails suggest lighter tails. Discrete mixtures can produce both apparent
outliers and many exact zeros. None of these establish asymptotic power-law tails
or an infinite variance. With 128 batches, kurtosis and Q99 are preliminary;
extend frozen sampling to ≥1,024 batches before stronger tail claims.
With finite prompts, a finite vocabulary and hard response limits, the frozen
estimator has finite support if every gradient is finite. Here the useful question
is whether observed tails are heavier or lighter than Gaussian over a measured
range, rather than whether a literal infinite-tail model holds asymptotically.

The sampling design follows the distinction between parameter-wise and sampling-wise
gradient distributions in [Xie et al.](https://arxiv.org/abs/2212.02083),
coordinate normality tests in [Wu et al.](https://arxiv.org/abs/2109.09833),
the heavy-tail question raised by [Simsekli et al.](https://arxiv.org/abs/1901.06053),
and gradient noise/signal measurements in [McCandlish et al.](https://arxiv.org/abs/1812.06162).
Training traces are useful for monitoring; the analyzer refuses distributional
interpretation of them unless `--allow-nonstationary` is explicitly given.
Frozen fixed-prompt probes measure rollout noise conditional on that prompt set;
they do not include variance from selecting different training prompts.
Component diagnostics use two additional forward/backward passes, then restore the
original combined-loss gradient. This respects FSDP's gradient handling and keeps
the measured total estimator unchanged. Reconstruction error between separately
computed BF16 components and the combined gradient is logged explicitly.

## Data and evaluation

`prepare.py` pins Hugging Face revisions, downloads only required files sequentially
below 1 Gbit/s, reconstructs the setup move before presenting a puzzle, checks legal
solution lines, and writes Parquet plus SHA256 manifests. It excludes released SFT
and benchmark puzzle IDs and canonical solution positions from RL data, then holds
out 512 development puzzles from usable RL candidates and removes any remaining
training puzzle sharing a solution position with development. Canonical positions include
board, side to move, castling rights, and legal en-passant; clocks are ignored.
This does not replay or independently audit the pretraining corpus.
The prepared release yields 61,526 training puzzles and 512 development puzzles;
173 RL candidates overlap the exclusion pool and 79 exceed the training prompt
limit. The fixed probe set is a reproducible random sample of 64 training puzzles
with selection seed 1702.

The released SFT candidate CSV contains 91,619 puzzles, including 32,858 tagged
`existing_sft`; the exact subset used for this checkpoint is not exhaustively
identified by those tags. We conservatively exclude the entire candidate CSV.
Of the entire 1,484 benchmark puzzles, 13 share solution-line positions with that
candidate pool. Preparation
preserves all 1,484 puzzles, writes `sft_test_overlap.json`, marks affected records,
and also writes a 1,471-puzzle `test_clean.parquet`. This is a conservative overlap
audit, rather than proof that every affected puzzle was used to train the checkpoint.
`--sft-overlap-policy error`
instead aborts. Main test evaluation uses the full benchmark once and can compute
separately labeled `evaluation_sft_clean/*` results from those same generations.

Development evaluation is step 0 and every 100 updates, 512 puzzles × four
samples. Final evaluation uses every test puzzle × 16 samples and reports exact
empirical pass@1 and pass@16, plus difficulty-bin results. Success is correctness
of the entire solution. The repository's bootstrap `best@n` metrics remain available
but are not used as the study's pass@16 or LR-selection metric.
Four benchmark prompts exceed 512 tokens; the longest has 656. Final evaluation
preserves these full histories, with up to 2,560 generated model tokens and a hard
3,072-token total context. Long prompts therefore have less remaining response
space. Training/development prompt limits remain 512; no benchmark puzzle is
silently filtered or left-truncated.

Compare success against cumulative generated model tokens and GPU-hours, reporting
each main seed and its mean. Generated-token counts include backend tokens later
discarded by multi-turn processing. Retained model tokens exclude opponent/environment
tokens. Report evaluation/probe cost separately. Compare GPU-hours on the same GPU
type; a four-GPU bundle's allocation cost is four times its wall time, including
idle time when its constituent runs finish at different times.

## Setup and execution

Run from the repository root. Use Python 3.11 on Linux x86_64 and a CUDA-capable
node/workstation. Software lives under home; bulk study artifacts live on Ceph;
download wheels and Ray/Triton caches use local `/tmp`.

```bash
bash rl/gradient_study/setup_env.sh python3.11
export PYTHONPATH="$PWD/rl"
study_python="$PWD/rl/.venv/bin/python"
study_root=/mnt/ceph/users/tparshakova/chess-gradient-study-20m

"$study_python" -m gradient_study.prepare --root "$study_root" --download
"$study_python" -m gradient_study.study init --root "$study_root" --stage smoke
"$study_python" -m gradient_study.study slurm-command \
  --manifest "$study_root/manifests/smoke.json" --python "$study_python" --time 02:00:00
```

`slurm-command` prints a command; it does not submit. Review and obtain explicit
approval for each Slurm submission/resubmission, as required by SCC policy. The
request is one gpuxl node, four H100 GPUs, 32 CPUs, 256 GiB RAM, with a 12-hour
default wall limit (two hours in the smoke example). H200 is available using
`--constraint h200`; the inspected gpuxl feature list contains no A100 nodes.
The script is adapted from `../GPT-opt/slurm_scripts/sbatch_moment_init_chinchilla_gpuxl.sh`.

The smoke manifest launches two 20-update end-to-end trials, one per optimizer,
and two synthetic worst-case 512×3,072-token memory tests, one per optimizer.
Check `memory_smoke.json`, learning, gradient/update norms, KL, and sampled-token
diversity before launching the sweep. The synthetic test measures actor work;
end-to-end trials additionally validate vLLM, multi-turn rewards, and evaluation.

```bash
"$study_python" -m gradient_study.study init --root "$study_root" --stage sweep
"$study_python" -m gradient_study.study slurm-command \
  --manifest "$study_root/manifests/sweep.json" --python "$study_python"

# After all 36 screening runs finish:
"$study_python" -m gradient_study.study select \
  --manifest "$study_root/manifests/sweep.json" --output "$study_root/selection.json"
"$study_python" -m gradient_study.study init --root "$study_root" --stage main \
  --selection "$study_root/selection.json"
"$study_python" -m gradient_study.study slurm-command \
  --manifest "$study_root/manifests/main.json" --python "$study_python"

# Generate probes/test manifests after main checkpoints are available:
"$study_python" -m gradient_study.study init --root "$study_root" --stage probes \
  --main-manifest "$study_root/manifests/main.json"
"$study_python" -m gradient_study.study init --root "$study_root" --stage test \
  --main-manifest "$study_root/manifests/main.json"
```

Use `slurm-command` for each later manifest and obtain approval before submission.
Set `--probe-batches 1024` when creating a new probe study for better tail resolution.
Each child sees one Slurm-provided GPU token, an independent local Ray instance,
and separate temporary caches. The launcher overrides both `XDG_CACHE_HOME` and
`VLLM_CACHE_ROOT` with private `/tmp` paths as well as the Triton/Inductor paths.
vLLM otherwise chooses its own compiler cache from the inherited XDG location,
which may refer to a workstation-only `/home` directory on a compute node.
Compilation and CUDA graphs remain enabled. Compiler initialization failures are
re-raised with their original traceback in a Ray-serializable exception.
Main/probe/test tails can leave GPUs idle; only the
36-run sweep divides exactly into four. Keep source/data fixed after creating a
manifest: a changed source fingerprint is rejected. A new configuration needs a
new study root. Training resumes optimizer, scheduler, RNG, and dataloader state
from full checkpoints, never from exported model weights alone. A pre-timeout
signal requests a checkpoint after the current update; there is no automatic
resubmission. Interrupted frozen probes restart from scratch and keep attempts
separate. Never combine independent probe attempts as though their step numbers
were unique samples.
Each Ray instance has a 2 GiB object store, so four trials do not each reserve
a host-sized store on the shared node.
Seeds control the random streams, but exact sampled tokens can change with hardware
or vLLM batch layout. Record the software stack and hardware alongside the seed.

```bash
# Inspect resolved configuration without starting GPU work:
"$study_python" -m gradient_study.run --manifest "$study_root/manifests/sweep.json" \
  --trial-id adamw_lr1e-05_seed101 --dry-run

# Choose one completed probe attempt directory:
"$study_python" -m gradient_study.analyze \
  --input "$study_root/probes/shared_sft_step0/diagnostics/ATTEMPT" \
  --output "$study_root/analysis/shared_sft_step0"

CUDA_VISIBLE_DEVICES='' PYTHONPATH=rl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  "$study_python" -m pytest -q rl/tests/gradient_study
```

## Code map

| File | Responsibility |
| --- | --- |
| `prepare.py`, `downloads.py` | Pinned downloads, legal puzzle conversion, overlap audit and Ceph datasets |
| `optimizers.py` | AdamW factory, original-matrix Muon and auxiliary AdamW, resumable optimizer state |
| `diagnostics.py` | Preclip gradients, update measurements, compact coordinate samples, full-vector online moments |
| `analyze.py` | Coordinate statistics, covariance sketches, Q-Q PNG/SVG and Gaussian envelopes |
| `seeding.py`, `runtime.py` | Independent request seeds, JSONL metrics and exact pass@k summaries |
| `study.py` | Immutable manifests, validated LR grids, development-only selection, submission command generation |
| `run.py`, `gpu_smoke.py` | Full-batch trainer configuration, attempt metadata and worst-case memory test |
| `bundle.py`, `slurm/run_gpuxl.sh` | Four isolated GPU trials, signal handling, logs and checkpoint continuation |
| `requirements.txt`, `pylock.toml`, `fetch_environment.py`, `setup_env.sh` | Pinned dependency graph and rate-limited installation |
| `../tests/gradient_study/` | Optimizer/state, real GRPO actor, frozen-gradient, data/evaluation, analysis and launcher tests |

Integration changes in `verl` add an opt-in optimizer factory and diagnostics,
preserve original FSDP shapes, support a fixed original-SFT reference for probes,
propagate request seeds, retain sampled-token accounting, and persist metrics.
The reward conversion also fixes black castling. Existing runs keep diagnostics
disabled by default.

## Validation on 2026-11-01

| Check | Result |
| --- | --- |
| Pinned Python environment | Dependency check passes; Torch 2.6.0+cu124, Transformers 4.51.3, vLLM 0.8.5.post1, FlashAttention 2.7.4.post1 |
| CPU unit/integration suite | 26 tests pass, including actual GRPO actor updates, optimizer resume, frozen probes, exact pass@16, data separation, Q-Q output, Slurm syntax and virtual-environment interpreter preservation |
| Released-model AdamW and Muon GPU updates | Pass on RTX A6000, 512 synthetic sequences × 128 tokens, accumulation 1 |
| Released-model FSDP frozen/component probes | Pass on RTX A6000; parameters and optimizer state stay fixed; combined gradient is preserved |
| Real end-to-end GRPO and checkpoint resume | Pass: two full 512-trajectory updates, then restore the checkpoint and complete update 3; approximately 30–34 seconds per update on RTX A6000 at the sampled lengths |
| vLLM seed and long-prompt checks | Repeat-single-request control and sample diversity pass; complete 656-token prompt generates successfully within the 3,072-token context |
| Worst-case 512 × 3,072-token batch | Out of memory on the 48 GB RTX A6000 during backward; this is not evidence of fit on H100/A100/H200 |
| Target H100/H200 full-length and end-to-end smoke | Pending approved Slurm allocation; no training-speed estimate is certified yet |

The GPU functional checks use short synthetic sequences; they do not certify the
full-length memory budget or chess learning. The target smoke manifest retains
the complete 512-trajectory batch and maximum context. Local validation artifacts
are stored under the Ceph study's `local_validation/` directory.
