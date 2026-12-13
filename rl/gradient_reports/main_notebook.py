"""Build the main-experiment notebook; execution uses the shared notebook runner."""
import argparse
import json
from pathlib import Path

from .notebook import cell, execute


def build(path):
    cells = []
    def md(source):
        cells.append(cell("markdown", source))
    def code(source):
        cells.append(cell("code", source))

    md(r"""
# Chess GRPO: main experiments and gradient diagnostics

**20M released SFT checkpoint · AdamW vs. Muon · four independent RL seeds · 2,000 updates.**

This notebook reuses the **same LaTeX plotting style as `grpo_lr_sweep.ipynb`**: serif text,
green AdamW, blue Muon, thin dashed grids, open markers, and paper-sized vector figures.
Run All refreshes the read-only Ceph snapshot and exports PDF/SVG/PNG figures and CSV data.
No training, probe sampling, checkpoint modification, or Slurm operations occur here.

Each run uses 64 prompts × 8 responses, one complete-batch update, temperature 1 and top-p 1.
Seeds are 11, 22, 33, 44. AdamW uses LR $10^{-5}$; Muon uses $5\times10^{-5}$ with auxiliary AdamW $10^{-5}$.
The rates were transferred from completed groups of an **incomplete earlier sweep**, before the parser fix;
this provenance is retained in the main manifest. They were not retuned after that fix.
""")
    code(r"""
from pathlib import Path
import os, sys
PROJECT = next(p for p in [Path.cwd(), Path.cwd().parent,
    Path('/mnt/home/tparshakova/Documents/pre2post-chess')]
    if (p / 'rl/gradient_reports/main.py').is_file())
sys.path.insert(0, str(PROJECT / 'rl'))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/chess-main-report-mpl')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gradient_reports import main as report
from gradient_reports.style import apply_style, export_figure

STUDY_ROOT = Path(os.environ.get('CHESS_MAIN_STUDY_ROOT',
    '/mnt/ceph/users/tparshakova/chess-gradient-study-20m/revisions/main-4seeds-gpuxl-20261101'))
EMA_ALPHA = 0.05
EXPORT = True
style = apply_style('auto')
pd.set_option('display.max_columns', 16)
pd.set_option('display.max_rows', 25)
print('LaTeX rendering:', style['usetex'])
""")
    md(r"""
## Results and completeness

Results below are **development** evaluations: 512 fixed puzzles × 4 samples every 100 updates.
The final endpoint is prespecified update 2,000. Peak development scores are descriptive only;
they do not replace final endpoints or constitute an independently validated checkpoint selection.
Final held-out benchmark results are not available in this main-training manifest.

Summary deviations are **sample SD across four RL seeds**, not confidence intervals.
No result is filled in for an absent evaluation.
""")
    code(r"""
study = report.load_study(STUDY_ROOT)
endpoints = report.endpoint_table(study)
summary = report.summary_table(endpoints)
OUTPUT_DIR = STUDY_ROOT / 'reports/main' / pd.Timestamp(study['snapshot_utc']).strftime('%Y%m%dT%H%M%SZ')

def show(fig, stem):
    if EXPORT:
        export_figure(fig, OUTPUT_DIR, stem)
    display(fig)
    plt.close(fig)

print('Snapshot UTC:', study['snapshot_utc'])
print('Training source SHA256:', study['manifest']['source_sha256'])
print('Coverage:', study['runs'].status.value_counts().to_dict())
print('Hardware:', study['runs'].hardware.unique().tolist())
print('Exports:', OUTPUT_DIR)
for warning in study['warnings']:
    print('Data note:', warning)
display(summary.round(4))
display(endpoints[['optimizer', 'lr', 'seed', 'status', 'last_step', 'final_pass1_pct',
    'final_pass4_pct', 'peak_dev_pass1_pct', 'peak_dev_step', 'wall_gpu_hours',
    'gradient_records', 'nonfinite_gradients', 'skipped_updates']].round(4))
""")
    md(r"""
## Development success and final endpoints

Thick lines are four-seed means at common evaluation steps. Shaded bands span the seed minimum and maximum;
thin lines show the individual seeds. **Bands are not confidence intervals.** Development data are unsmoothed.
Endpoint plots show individually labeled seeds and mean ± one sample SD.
""")
    code(r"""
show(report.plot_development(study), '01_development_vs_updates')
show(report.plot_endpoints(study, endpoints), '02_final_development_endpoints')
""")
    md(r"""
## Individual seeds: inspect the mid-training deterioration

Display every seed to assess whether a mean trend is shared or driven by one run.
A late drop in success is a training observation, not evidence by itself for a particular failure mechanism.
Use the gradient, KL, reward-group and length panels below to investigate coincident changes.
""")
    code(r"""
show(report.plot_seeds(study), '03_individual_seed_learning_curves')
""")
    md(r"""
## Success at matched generated-token and compute budgets

Generated tokens include backend model tokens subsequently discarded by multi-turn processing, and exclude
development/probe generation. Four-seed means are interpolated only inside the common observed range
of **all eight runs**; no extrapolation or endpoint filling occurs. Faint individual traces retain their full ranges.
Interpolation adds no new evaluations.

Recorded training GPU-hours sum update cycles minus development testing. They include recorded checkpoint work,
but exclude initial evaluation, startup, queueing and idle allocation tails. They are **not billed allocation hours**.
All current runs use H200; compare hardware separately if changing the configuration.
""")
    code(r"""
show(report.plot_efficiency(study), '04_development_vs_tokens_and_gpu_hours')
""")
    md(r"""
## Training reward, GRPO groups and sequence behavior

These panels apply EMA weight 0.05 **within each seed**, then compute the four-seed mean and range.
Training success is binary correctness of a complete puzzle solution. Mixed groups contain both successful
and failed responses; all-fail groups have zero outcome-advantage signal. Surprisal is a sampled-token entropy proxy.
The repository's response-length metrics include environment tokens; clipping rate is the repository's length-limit metric.
""")
    code(r"""
show(report.dashboard(study, [
    ('critic/score/mean', r'Training success (\%)', True, False),
    ('gradient_study/mixed_group_fraction', r'Mixed groups (\%)', True, False),
    ('training/ref_solve_none_ratio', r'All-fail groups (\%)', True, False),
    ('response_length/mean', 'Mean response length', False, False),
    ('response_length/clip_ratio', r'Length clipping (\%)', True, False),
    ('rollout_corr/rollout_neg_log_prob_mean', 'Sampled-token surprisal', False, False),
], ema=EMA_ALPHA), '05_reward_groups_lengths')
""")
    md(r"""
## Raw gradient and optimizer-update diagnostics

Gradient norm and maximum absolute entry are measured **before clipping**. Update norms measure the actual
parameter change. Consecutive-gradient cosine describes temporal alignment across different training batches.
Log scales are used for positive norms. These EMA traces are **nonstationary** and cannot establish
Gaussianity or heavy tails. Use frozen resampling below for distributional claims.
""")
    code(r"""
show(report.dashboard(study, [
    ('diagnostics/gradient_norm', 'Pre-clipping gradient norm', False, True),
    ('diagnostics/gradient_abs_max', 'Maximum absolute gradient', False, True),
    ('actor/kl_loss', 'Reference KL penalty', False, False),
    ('diagnostics/update_norm', 'Parameter update norm', False, True),
    ('diagnostics/relative_update_norm', 'Update / parameter norm', False, True),
    ('diagnostics/cosine_previous', 'Consecutive gradient cosine', False, False),
], ema=EMA_ALPHA), '06_gradient_and_update_diagnostics')

audit = study['diagnostics'].groupby(['optimizer', 'seed']).agg(
    recorded_updates=('step', 'nunique'), finite_fraction=('finite', 'mean'),
    clipping_fraction=('clipped', 'mean'), skipped_updates=('update_skipped', 'sum'),
    largest_gradient_norm=('gradient_norm', 'max'), largest_update_norm=('update_norm', 'max'))
display(audit)
""")
    md(r"""
## Which matrix blocks change scale?

Representative attention and MLP matrices from the first and last transformer layers.
Within each seed, take the median raw gradient block norm in each 100-update window; then average those
four seed medians. Both panels share the same logarithmic color scale. These are **norms**, not covariance
eigenvalues, whitening diagnostics or tail estimates. The CSV export retains every recorded parameter block.
""")
    code(r"""
show(report.plot_blocks(study), '07_gradient_block_norms')
""")
    md(r"""
## Compute cost and phase timing

Run wall time comes from completed result files, includes run initialization and evaluations, and excludes
queueing and allocation idle tails. Each run uses one GPU. Phase bars average within each seed, then across
seeds; they are not an additive decomposition of total wall time. Rollout and training execute sequentially.

PyTorch allocator memory counters include vLLM sleep-mode allocations and must **not** be read as physical
resident GPU memory. No physical-memory inference is made from those counters here.
""")
    code(r"""
show(report.plot_timing(study, endpoints), '08_wall_time_and_phase_timing')
""")
    md(r"""
## Frozen probes: Q-Q plots and gradient-estimator distributions

The design has **17 frozen checkpoints**: one shared SFT checkpoint, plus steps 500 and 2,000 for eight runs.
Each uses the same fixed 64 puzzles and 128 independently resampled eight-response groups, with no optimizer updates.
These measure rollout noise conditional on the fixed prompt set, not noise from drawing different prompts.

**Training completion does not imply probes were run.** Until frozen outputs exist, no Q-Q plots, kurtosis or
tail conclusions are fabricated from the training traces. The coverage table below reports actual probe completion.
On refresh, completed probes are analyzed individually, without combining checkpoints, seeds or attempts.
Q-Q plots use the first fixed sampled coordinate in each representative block, not coordinates selected for unusual tails.
Shading is a 95% simultaneous Gaussian simulation envelope. With only 128 batches, tail statistics are exploratory;
increase selected probes to 1,024 batches before stronger tail claims. Coordinate summaries describe the saved sketch.
""")
    code(r"""
frozen_rows = []
coverage = study['probe_coverage']
display(coverage.drop(columns=['attempt_directory'], errors='ignore'))
completed = coverage.loc[coverage.completed] if len(coverage) else pd.DataFrame()
if completed.empty:
    print('FROZEN PROBES PENDING: no completed repeated-sampling outputs found.')
    print('Gradient distribution, noise-to-signal and Q-Q results are not yet available.')
else:
    for entry in completed.itertuples(index=False):
        row, fig = report.frozen_report(study, entry)
        frozen_rows.append(row)
        show(fig, '09_frozen_qq_' + entry.checkpoint)
    display(pd.DataFrame(frozen_rows))
""")
    md(r"""
## Export and refresh

Each execution creates a timestamped Ceph export directory containing vector PDF/SVG figures, PNG previews,
per-seed endpoints, optimizer summaries, metric snapshots, raw diagnostic records, all block-norm traces,
probe coverage and provenance hashes. Earlier snapshots are preserved. No final test scores are inferred from development.

Use Run All to refresh, or execute from the repository root:
`PYTHONPATH=rl rl/.venv/bin/python -m gradient_reports.main_notebook execute notebooks/grpo_main_results.ipynb`.
""")
    code(r"""
if EXPORT:
    report.export_tables(study, endpoints, summary, OUTPUT_DIR)
    audit.to_csv(OUTPUT_DIR / 'gradient_audit.csv')
    if frozen_rows:
        pd.DataFrame(frozen_rows).to_csv(OUTPUT_DIR / 'frozen_summary.csv', index=False)
    print('Saved figures, tables and provenance:', OUTPUT_DIR)
print('Finished snapshot:', study['snapshot_utc'])
""")
    notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python", version="3.11")), nbformat=4, nbformat_minor=5)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, indent=1) + "\n")
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "execute"])
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    (build if args.command == "build" else execute)(args.notebook)


if __name__ == "__main__":
    main()
