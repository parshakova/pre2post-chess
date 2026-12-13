"""Build/execute the reporting notebook without changing the training environment."""
import argparse
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import traceback
import uuid


def cell(kind, source):
    value = dict(cell_type=kind, id=uuid.uuid4().hex[:12], metadata={}, source=source.strip() + "\n")
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


def build(path):
    cells = []
    md = lambda source: cells.append(cell("markdown", source))
    code = lambda source: cells.append(cell("code", source))
    md(r"""
# Chess GRPO: learning-rate sweep

**20M released SFT checkpoint · AdamW vs. Muon · 3 seeds × 6 rates.**

Live results are read from Ceph. **Run All** refreshes the snapshot and exports vector PDF/SVG figures,
PNG previews, and CSV tables. Embedded outputs reflect the snapshot timestamp printed below.

The visual style follows [*A Statistical Viewpoint on Adam, Shampoo and Muon*](https://arxiv.org/abs/2610.24839),
using the actual settings in `../GPT-opt/sweeps/paper_style.py`: LaTeX serif typography, small multiples,
thin dashed grids, open markers, and three-seed minimum–maximum bands. AdamW is green; Muon is blue.
""")
    code(r"""
from pathlib import Path
import os, sys, re

PROJECT = next(p for p in [Path.cwd(), Path.cwd().parent,
    Path('/mnt/home/tparshakova/Documents/pre2post-chess')]
    if (p / 'rl/gradient_reports/sweep.py').is_file())
sys.path.insert(0, str(PROJECT / 'rl'))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/chess-sweep-matplotlib')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gradient_reports import sweep as report
from gradient_reports.style import apply_style, export_figure

STUDY_ROOT = Path(os.environ.get('CHESS_STUDY_ROOT',
    '/mnt/ceph/users/tparshakova/chess-gradient-study-20m/revisions/polar-express-20261101'))
USE_TEX = 'auto'              # True: require LaTeX; False: portable serif/mathtext fallback.
LOAD_GRADIENT_RECORDS = True  # Only small diagnostic records; coordinate arrays are not loaded.
EMA_ALPHA = 0.05              # Training/diagnostic curves only; development points remain unsmoothed.
LIVE_CHECKPOINT = None        # None: latest checkpoint with at least one complete three-seed LR group.
EXPORT = True
OUTPUT_ROOT = STUDY_ROOT / 'reports/lr_sweep'

style = apply_style(USE_TEX)
pd.set_option('display.max_rows', 40)
pd.set_option('display.max_columns', 14)
print('LaTeX rendering:', style['usetex'])
""")
    md(r"""
## Snapshot and coverage

The sweep uses 64 prompts × 8 responses = **512 trajectories/update**, one full-batch update,
and 200 updates/run. Development success uses 512 fixed puzzles × 4 samples at steps 0, 100, and 200.
Missing evaluations remain missing. Progress below comes from result files/pool state rather than a Slurm query.
""")
    code(r"""
study = report.load_study(STUDY_ROOT, load_gradients=LOAD_GRADIENT_RECORDS)
summary = report.lr_summary(study)
selected = report.selected_rates(study, summary)
snapshot = pd.Timestamp(study['snapshot_utc'])
OUTPUT_DIR = OUTPUT_ROOT / snapshot.strftime('%Y%m%dT%H%M%SZ')

def show(fig, stem):
    if EXPORT:
        export_figure(fig, OUTPUT_DIR, stem)
    display(fig)
    plt.close(fig)

print('Snapshot UTC:', study['snapshot_utc'])
print('Manifest:', STUDY_ROOT / 'manifests/sweep.json')
print('Training source SHA256:', study['manifest']['source_sha256'])
print('Coverage:', study['runs'].status.value_counts().to_dict())
print('Exports:', OUTPUT_DIR)
for message in study['warnings']:
    print('Data note:', message)
show(report.plot_progress(study), '01_progress')

coverage = study['runs'][['optimizer', 'lr', 'seed', 'status', 'last_step',
    'pass1_100', 'pass1_200', 'hardware', 'partition']].copy()
coverage[['pass1_100', 'pass1_200']] *= 100
display(coverage.rename(columns={'pass1_100': 'pass1_100_pct', 'pass1_200': 'pass1_200_pct'}))
""")
    md(r"""
## Learning-rate response and selection

The prespecified selection score for each seed is

\[
S_{\eta,s}=\tfrac12\bigl(\widehat p_{\eta,s}(100)+\widehat p_{\eta,s}(200)\bigr),
\qquad \bar S_\eta=\tfrac13\sum_{s\in\{101,202,303\}}S_{\eta,s}.
\]

**Left:** a fixed-checkpoint live comparison. **Right:** the formal score, available only after both evaluations.
Small dots are individual available seeds; solid points/bands require all three seeds. Bands are seed ranges,
**not confidence intervals**. No winning LR is declared until every rate for that optimizer has three scores.
Exact ties choose the smaller LR; a winner at the grid boundary is flagged. No test data enter selection.
""")
    code(r"""
show(report.plot_lr_sweep(study, summary, LIVE_CHECKPOINT), '02_lr_response')
score_table = summary.copy()
score_columns = ['mean_score', 'sample_sd', 'min_score', 'max_score', 'seed_101', 'seed_202', 'seed_303']
score_table[score_columns] *= 100
display(score_table.rename(columns={name: name + '_pct' for name in score_columns}))
if selected:
    display(pd.DataFrame(selected).T)
else:
    print('Final LR selection pending: the complete six-rate, three-seed grids are not yet available.')
""")
    md(r"""
## Development learning curves

Colors identify rates within each optimizer. Thin lines retain individual seed observations; thick curves
and shaded ranges use **all three seeds at matching checkpoints**. An incomplete group has only thin/dotted
curves. Curves stop where observations stop; no endpoint filling, extrapolation, or development smoothing.
""")
    code(r"""
show(report.plot_learning(study, metric=report.PASS1), '03_development_vs_updates')
""")
    md(r"""
## Training solution success

Per-update binary complete-solution reward, smoothed **within each seed** using EMA weight 0.05 before
computing the three-seed mean/range, as in the paper's training figures. Training success is not development success.
""")
    code(r"""
show(report.plot_learning(study, metric='critic/score/mean', ema=EMA_ALPHA), '04_training_success')
""")
    md(r"""
## Generated-token efficiency

The horizontal axis sums recorded `gradient_study/generated_tokens`: generated model tokens, including
backend tokens subsequently discarded by multi-turn processing. It excludes development/probe generation.
Sparse development observations are linearly interpolated **only on the common token range of three seeds**;
interpolation adds no observations. Runs with incomplete token traces are omitted from this view.
""")
    code(r"""
show(report.plot_learning(study, metric=report.PASS1, x='generated_tokens_cumulative'), '05_development_vs_tokens')
""")
    md(r"""
## Compute efficiency, separated by GPU hardware

Recorded training GPU-hours sum per-update cycle time **minus development evaluation time**, on one GPU/run.
They include checkpoint time within recorded cycles but exclude initialization, initial evaluation, scheduler
wait, and allocation tail idle time. These are **not Slurm-billed allocation GPU-hours**.
SXM/PCIe hardware is plotted separately; timings are not pooled across GPU models. Each timing dot is one seed.
""")
    code(r"""
for hardware in sorted(study['runs'].loc[study['runs'].hardware.ne('unknown'), 'hardware'].unique()):
    subset = dict(study, metrics=study['metrics'].loc[study['metrics'].hardware.eq(hardware)].copy())
    fig = report.plot_learning(subset, metric=report.PASS1, x='recorded_training_gpu_hours')
    fig.suptitle(hardware, y=1.08, fontsize=10)
    slug = re.sub(r'[^a-z0-9]+', '_', hardware.lower()).strip('_')
    show(fig, '06_development_vs_hours_' + slug)
show(report.plot_timing(study), '07_update_timing_by_hardware')
""")
    md(r"""
## Stability and gradient/update scale

All rates are shown separately. Diagnostics use the same EMA/three-seed convention. The gradient norm is
measured before clipping; the parameter update norm comes from `diagnostics/*/samples_*.npz` records.
Those files flush every 32 updates, so update-norm plots can lag the live metrics. Sampled-token surprisal
is an entropy proxy. Mixed-reward groups contain both successes and failures among eight responses.
These training traces are nonstationary and do not establish Gaussianity or heavy tails.
""")
    code(r"""
for optimizer in ('adamw', 'muon'):
    show(report.plot_diagnostics(study, optimizer, ema=EMA_ALPHA), '08_stability_' + optimizer)
""")
    md(r"""
## Export and refresh

Each refresh gets a timestamped output directory with PDF/SVG/PNG figures, per-run and per-LR CSV tables,
the metric snapshot, and provenance hashes. Missing values stay empty in CSV exports. The notebook never
changes manifests, optimizer state, checkpoints, or Slurm jobs.

Use **Run All** again to refresh. From a terminal, an environment with NumPy, pandas, and Matplotlib can
also execute the existing notebook using `PYTHONPATH=rl rl/.venv/bin/python -m gradient_reports.notebook
execute notebooks/grpo_lr_sweep.ipynb`. A normal Jupyter Python kernel can run it directly; LaTeX rendering
automatically falls back to serif/mathtext if a working TeX installation is unavailable.
""")
    code(r"""
if EXPORT:
    report.export_tables(study, summary, OUTPUT_DIR)
    print('Saved figures, CSV tables, and provenance to:', OUTPUT_DIR)
print('Finished snapshot:', study['snapshot_utc'])
""")
    notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python", version="3.11")), nbformat=4, nbformat_minor=5)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, indent=1) + "\n")
    return notebook


def execute(path):
    """Execute plain Python notebook cells and embed standard notebook outputs.

    Avoids installing Jupyter packages into the pinned, actively used RL venv.
    The generated notebook uses no magics and also runs normally under Jupyter.
    """
    os.environ.setdefault("MPLBACKEND", "Agg")
    path = Path(path)
    notebook = json.loads(path.read_text())
    namespace = dict(__name__="__main__")
    count = 0
    for value in notebook["cells"]:
        if value["cell_type"] != "code":
            continue
        count += 1
        outputs = []

        def display(item):
            import matplotlib.figure

            if isinstance(item, matplotlib.figure.Figure):
                stream = io.BytesIO()
                item.savefig(stream, format="png", dpi=180)
                data = {"image/png": base64.b64encode(stream.getvalue()).decode(), "text/plain": repr(item)}
            elif hasattr(item, "_repr_html_"):
                data = {"text/html": item._repr_html_(), "text/plain": repr(item)}
            else:
                data = {"text/plain": repr(item)}
            outputs.append(dict(output_type="display_data", data=data, metadata={}))

        namespace["display"] = display
        stdout, stderr = io.StringIO(), io.StringIO()
        value.update(execution_count=count, outputs=outputs)
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exec(compile(value["source"], f"{path.name}:cell-{count}", "exec"), namespace)
        except BaseException as error:
            outputs.append(dict(output_type="error", ename=type(error).__name__, evalue=str(error),
                                traceback=traceback.format_exc().splitlines()))
            path.write_text(json.dumps(notebook, indent=1) + "\n")
            raise
        if stdout.getvalue():
            outputs.insert(0, dict(output_type="stream", name="stdout", text=stdout.getvalue()))
        if stderr.getvalue():
            outputs.append(dict(output_type="stream", name="stderr", text=stderr.getvalue()))
        print(f"Executed cell {count}", flush=True)
    path.write_text(json.dumps(notebook, indent=1) + "\n")
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "execute"])
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.notebook)
    else:
        execute(args.notebook)


if __name__ == "__main__":
    main()
