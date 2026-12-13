"""Build and execute the frozen-gradient estimation pilot notebook."""
import argparse
import json
from pathlib import Path

from .notebook import cell, execute


def build(path):
    cells=[]
    def md(text):cells.append(cell('markdown',text))
    def code(text):
        item=cell('code',text);item['metadata']['jupyter']={'source_hidden':True};cells.append(item)
    md(r'''
# Does robust momentum estimate GRPO gradients better?

**CPU pilot; saved frozen probes; no training or new rollouts.** Compare Gaussian momentum with
Student-t weighted momentum on identical samples. This tests estimation, not final policy performance.
The existing **25 checkpoints × 128 batches** each provide 4,096 saved coordinates; each batch used
64 fixed puzzles × 8 fresh responses. These are on-policy gradients of GRPO + 0.001 KL, before norm clipping.

| Experiment | What would support robustness? |
|---|---|
| Frozen mean estimation | Lower squared error to an independent reference mean |
| Matched averaging / shuffled weights | Benefit beyond a different averaging window |
| Reward-group diagnostics | No systematic suppression of useful rare-success contributions |
| Synthetic Gaussian / extreme noise | Efficiency on clean noise and resistance to large fluctuations |
| Synthetic rare signal / mean shift | Limited bias and reasonable adaptation to real changes |
''')
    code(r'''
from pathlib import Path
import os,sys,json
PROJECT=next(p for p in [Path.cwd(),Path.cwd().parent,Path('/mnt/home/tparshakova/Documents/pre2post-chess')]
             if (p/'rl/gradient_reports/robust_estimation.py').exists())
sys.path.insert(0,str(PROJECT/'rl'))
os.environ.setdefault('MPLCONFIGDIR','/tmp/chess-robust-mpl')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gradient_reports import robust_estimation as report
from gradient_reports.style import apply_style,export_figure
ROOT=Path(os.environ.get('CHESS_ESTIMATOR_PILOT_ROOT',
 '/mnt/ceph/users/tparshakova/chess-gradient-study-20m/revisions/main-4seeds-gpuxl-20261101/estimator_pilot/robust-momentum-v1'))
style=apply_style('auto')
config,tables,coverage=report.load_results(ROOT)
SNAPSHOT=pd.Timestamp.now(tz='UTC')
OUTPUT=ROOT/'reports'/SNAPSHOT.strftime('%Y%m%dT%H%M%SZ')
def show(fig,name):
    export_figure(fig,OUTPUT,name)
    display(fig)
    plt.close(fig)
print('Snapshot UTC:',SNAPSHOT.isoformat(),'| LaTeX:',style['usetex'])
print('Study:',ROOT)
print('Mode:',config.get('mode','not prepared'))
print('Completed checkpoints:',int(coverage.completed.sum()) if len(coverage) else 0,'/',len(coverage))
if not len(coverage) or not coverage.completed.any():
    print('RESULTS PENDING: launch the prepared CPU Slurm job; Run All refreshes completed outputs.')
else:
    display(coverage)
pd.set_option('display.max_rows',30)
pd.set_option('display.max_columns',12)
''')
    md(r'''
## Protocol and estimators

Each of **20 predetermined random splits** uses **64 fitting / 32 validation / 32 test** gradients,
with no overlap within a split. The first 16 fitting gradients initialize every candidate identically;
the remaining 48 are filtered in the same order. The same samples are reused across splits, so splits
are **sensitivity checks, not independent replications**.

Use a common, past-only **diagonal covariance path on the saved coordinates**, with EMA beta 0.95,
10% shrinkage toward each block's mean variance, and a relative numerical floor. This isolates changes
in mean filtering. It is not the full-matrix MND optimizer or robust covariance estimation.
For a block with $k$ saved entries and covariance $\Sigma_{t-1}$, variance-match the Student scale:
$$S_{\nu,t-1}=\frac{\nu-2}{\nu}\Sigma_{t-1},\quad
q_t=\frac{\nu+k}{\nu+(g_t-m_{t-1})^\top S_{\nu,t-1}^{-1}(g_t-m_{t-1})},\quad
a_t=\frac{q_t}{\frac{\beta}{1-\beta}+q_t},\quad m_t=m_{t-1}+a_t(g_t-m_{t-1}).$$
Gaussian momentum sets $q_t=1$. Both tune beta in **{0.5, 0.9, 0.95, 0.98}** on validation error;
robust momentum additionally selects nu in **{4,16}**. Test samples never select a setting.
Settings are selected separately for each checkpoint/split; later training must lock its settings
using development data. This offline comparison does not establish a single best setting for all training.
The sample mean uses all 64 fitting observations. Matched averaging replays the robust filter's mean
per-block rate as a constant; shuffled weights permute its rate sequence across fitting observations.
These controls use fitting data only and are retrospective diagnostics, not online optimizers.
''')
    md(r'''
## Primary result: independent mean-estimation error

Let $\mu=\mathbb E[g]$ denote the expected **implemented GRPO estimator**, conditional on the fixed puzzles.
The test reference is $\bar g_{\rm test}=32^{-1}\sum_{b\in\rm test}g_b$.
$$\Delta=\|\hat m_{\rm method}-\bar g_{\rm test}\|^2
-\|\hat m_{\rm Gaussian}-\bar g_{\rm test}\|^2.$$
**Negative favors the method.** Independence makes its expected value the difference in true mean-estimation
MSE; reference noise cancels in expectation, not for each split. Plot values divide by the same initial
fitting-covariance trace, which is fixed before test scoring. Dots are per-checkpoint split averages;
squares average the four RL seeds. SFT is a shared reference shown in both panels, not two experiments.
''')
    code(r'''
losses=tables.get('losses',pd.DataFrame())
summary=report.checkpoint_summary(losses) if len(losses) else pd.DataFrame()
if len(summary):
    robust=summary.loc[summary.method.eq('robust')]
    display(robust[['optimizer','seed','step','mean_delta','split_min','split_max','split_win_fraction']])
    print('Lower average held-out distance at',int((robust.mean_delta<0).sum()),'of',len(robust),
          'checkpoints. This is descriptive, not a significance test.')
    show(report.plot_deltas(summary),'01_paired_estimation_error')
''')
    md(r'''
## Averaging budget and matrix blocks

The first figure scores intermediate fitting prefixes against the same independent test reference,
using hyperparameters selected at 64 fitting observations. Bands span the four-seed checkpoint means,
not confidence intervals. The test mean creates a noise floor in these curves.

The second figure shows robust-minus-Gaussian error by **layer-0 matrix**, including query, key, value,
output and MLP matrices. Each dot averages splits for one checkpoint; squares average those checkpoints.
Each matrix has roughly 60 saved entries spanning its heads. These are coordinate sketches, not full-matrix
or per-head results. Other layers are retained in the exported block table.
''')
    code(r'''
if len(losses):
    show(report.plot_learning(tables['curves']),'02_error_vs_fitting_samples')
    show(report.plot_blocks(tables['blocks']),'03_matrix_block_errors')
    choices=losses.loc[losses.method.isin(['gaussian','robust'])].groupby(['method','beta','nu'],dropna=False).size()
    display(choices.rename('Selections across dependent splits').reset_index())
''')
    md(r'''
## Does weighting suppress useful reward signals?

**Left:** robust weights versus mixed-reward groups (1--7 successes among 8 responses).
Points average repeated appearances of the same batch within each checkpoint.
**Right:** for each selected robust state, compare a robust step with an ordinary step at the same beta:
$$\mathrm{gain}(a)=\|m-\bar g_{\rm test}\|^2
-\|m+a(g-m)-\bar g_{\rm test}\|^2.$$
Positive means moving closer to the held-out reference. Curves bin mean block weights; they use test
data only for retrospective diagnostics, never tuning. The reference is noisy, so these are not labels
of whether individual gradients are truly useful. Group counts can explain weights but cannot alone
establish causation. Detailed batch records include reward, generated tokens and low-weight fractions.
''')
    code(r'''
if len(losses):
    show(report.plot_weights(tables['diagnostics']),'04_weights_and_reward_groups')
''')
    md(r'''
## Synthetic tests: known truth, including failure cases

Use 16-dimensional streams of length 192. Select each momentum method's settings on **16 separate tuning
streams**, then score **64 new streams** against the known current mean (not a noisy reference).
Both methods use the same beta grid; robust momentum also tunes nu. The sample mean is a reference.

| Scenario | Generator and target |
|---|---|
| Gaussian | $g_t\sim N(0,I)$; target zero |
| Symmetric extreme noise | With probability 0.05 multiply Gaussian noise by 15; target still zero |
| Rare signal | Add $15\,\mathrm{Bernoulli}(0.02)$ to coordinate 1; target $0.3e_1$ |
| Mean shift | Gaussian noise; target changes from zero to $2e_1$ at step 96 |

The rare-signal test asks whether robustness introduces bias by rejecting informative events.
The shift test asks whether it confuses real learning dynamics with bad observations.
Lines are mean squared errors; bands show the 10th--90th percentiles across independent simulation repeats,
not confidence intervals. Scores average steps 16--192. Also report final error, signed final coordinate-1
bias, and mean error in the first 32 observations after the shift (other scenarios leave this column blank).
''')
    code(r'''
synthetic=tables.get('synthetic_summary',pd.DataFrame())
if len(synthetic):
    display(synthetic.groupby(['scenario','method']).agg(mean_error=('error','mean'),
        final_error=('final_error','mean'),bias_coordinate1=('final_bias_coordinate1','mean'),
        post_shift_error=('post_change_error','mean')).reset_index())
    display(tables['synthetic_choices'])
    show(report.plot_synthetic(tables['synthetic_curves']),'05_synthetic_known_mean')
''')
    md(r'''
## Decision and reproducibility

Advance only if robustness improves independent mean estimation beyond averaging controls and does not
show substantial rare-signal bias or tracking failure. Better likelihood fit alone is insufficient.
No result here demonstrates improved GRPO policy training, a power-law tail, or off-policy robustness.
The real-data pilot is conditional on fixed prompts and sampled coordinates; full-matrix confirmation
requires new gradient collection. A high-noise 128-batch pilot may be inconclusive.

The manifest pins all input NPZ/schema checksums and analysis code. Split indices, selected settings,
per-block scores and batch diagnostics are saved on Ceph. This notebook reads results; it submits no jobs.
''')
    code(r'''
if len(summary):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    summary.to_csv(OUTPUT/'checkpoint_summary.csv',index=False)
    coverage.to_csv(OUTPUT/'coverage.csv',index=False)
    for name,table in tables.items():
        if len(table):table.to_csv(OUTPUT/(name+'.csv'),index=False)
    (OUTPUT/'provenance.json').write_text(json.dumps(dict(snapshot_utc=SNAPSHOT.isoformat(),
        manifest=config,latex=style['usetex']),indent=2)+'\n')
    print('Exports:',OUTPUT)
''')
    notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python',version='3.11')),nbformat=4,nbformat_minor=5)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(notebook,indent=1)+'\n')
    return notebook


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['build','execute']);parser.add_argument('notebook',type=Path)
    args=parser.parse_args()
    (build if args.command=='build' else execute)(args.notebook)


if __name__=='__main__':main()
