"""Concise gradient-study results notebook in the LR-sweep LaTeX style."""
import argparse
import json
from pathlib import Path

from .notebook import cell, execute


def build(path):
    cells = []
    def md(text):
        cells.append(cell('markdown', text))
    def code(text):
        value = cell('code', text)
        value['metadata']['jupyter'] = {'source_hidden': True}
        cells.append(value)

    md(r"""
# GRPO gradient properties: AdamW vs. Muon

**Goal:** measure how gradients vary when the same model generates fresh responses to the same puzzles.
Weights stay fixed during each measurement.

| Setting | Value |
|---|---|
| Model | 20M SFT model, then AdamW or Muon training |
| Training seeds | Four per optimizer |
| Checkpoints | Shared SFT; steps 1, 500 and 2,000 when available |
| Repeated measurements | 128 batches per checkpoint and seed |
| Each batch | Same 64 puzzles × 8 fresh responses |
| Saved measurements | 4,096 gradient coordinates and full-gradient noise statistics |

**Terms used below:**

- **Coordinate:** the gradient for one model parameter.
- **Projection:** a fixed weighted sum of coordinates from one parameter block.
- **Series:** one coordinate or projection tracked across all 128 batches at one checkpoint and seed.
- **Location:** one checkpoint from one training seed.

Each series is analyzed separately. Gradients include the GRPO loss plus 0.001 times the KL loss,
measured before gradient-norm clipping. These measurements capture response-sampling noise for the
fixed puzzles. See the [main-results notebook](grpo_main_results.ipynb) for training curves.
""")
    code(r"""
from pathlib import Path
import os, sys, json
PROJECT = next(p for p in [Path.cwd(), Path.cwd().parent,
    Path('/mnt/home/tparshakova/Documents/pre2post-chess')]
    if (p / 'rl/gradient_reports/properties.py').is_file())
sys.path.insert(0, str(PROJECT / 'rl'))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/chess-properties-mpl')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gradient_reports import properties as gp
from gradient_reports.style import apply_style, export_figure

STUDY_ROOT = Path(os.environ.get('CHESS_MAIN_STUDY_ROOT',
    '/mnt/ceph/users/tparshakova/chess-gradient-study-20m/revisions/main-4seeds-gpuxl-20261101'))
PROBE_MANIFESTS = [STUDY_ROOT / 'manifests/probes.json', STUDY_ROOT / 'manifests/probes_1024.json',
                   STUDY_ROOT / 'manifests/probes_step1.json']
EXPORT = True
DISPLAY_ALL_CHECKPOINT_PLOTS = False
style = apply_style('auto')
SNAPSHOT = pd.Timestamp.now(tz='UTC')
OUTPUT_DIR = STUDY_ROOT / 'reports/gradient_properties' / SNAPSHOT.strftime('%Y%m%dT%H%M%SZ')
pd.set_option('display.max_rows', 12)
pd.set_option('display.max_columns', 12)
pd.set_option('display.max_colwidth', 180)

def show(fig, stem):
    if EXPORT:
        export_figure(fig, OUTPUT_DIR, stem)
    display(fig)
    plt.close(fig)

print('Snapshot UTC:', SNAPSHOT.isoformat(), '| LaTeX:', style['usetex'])
""")
    md(r"""
## Observations

The table summarizes completed measurements. The coverage line shows how many locations are available.
If a location has several probe budgets, we use the largest completed one.

With 128 batches per series, rare extremes are poorly measured. Treat tail findings as preliminary.
""")
    code(r"""
manifest, checkpoints, inventory = gp.inventory(STUDY_ROOT, PROBE_MANIFESTS)
selected = gp.choose_probes(inventory)
analyses, frozen_rows, fit_rows, tail_rows, covariance_rows, component_rows = {}, [], [], [], [], []
probe_digests = {}
for entry in selected.itertuples(index=False):
    probe = gp.load_probe(entry, manifest)
    result = gp.cached_analysis(probe, STUDY_ROOT / 'reports/gradient_properties_cache')
    analyses[entry.checkpoint] = (probe, result)
    frozen_rows.append(gp.probe_summary(probe, result))
    probe_digests.update(probe['digests'])
    for table, destination in [(result['fits'], fit_rows), (result['conditional'], tail_rows),
            (result['covariance'], covariance_rows), (result['components'], component_rows)]:
        if len(table):
            destination.append(table.assign(checkpoint=entry.checkpoint, optimizer=entry.optimizer,
                                            seed=entry.seed, step=entry.step))
def combine(rows):
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
frozen_summary = pd.DataFrame(frozen_rows)
fits, conditional, covariances, components = map(combine, (fit_rows, tail_rows, covariance_rows, component_rows))
overview = gp.concise_tables(frozen_summary, fits, conditional) if len(frozen_summary) else pd.DataFrame()
observation_table = gp.observations(frozen_summary, fits, conditional)
display(observation_table)
expected_locations = inventory.checkpoint.nunique() if len(inventory) else 0
print(f'Coverage: {len(selected)}/{expected_locations} frozen locations; {int(checkpoints.available.sum())}/{len(checkpoints)} saved main-training checkpoints.')
step1 = inventory.loc[inventory.step.eq(1)] if len(inventory) else inventory
if len(step1):
    print(f'Checkpoint 1 replay probes: {int(step1.completed.sum())}/{len(step1)} complete. '
          'Each replay starts from SFT and saves weights after exactly one optimizer update.')
""")
    md(r"""
## AdamW vs. Muon across checkpoints

**What changes during training: noise size, extreme values, or exact zeros?**

| Measure | Meaning | How to read it |
|---|---|---|
| Noise/signal | Total gradient noise variance ÷ estimated squared mean-gradient strength | Larger means more noise relative to signal |
| Excess kurtosis | Strength of extreme deviations relative to variance | Gaussian reference: **0** |
| Q95/Q50 | 95th percentile ÷ median of absolute deviations from the median | Gaussian reference: **2.91** |
| Zero fraction | Fraction of saved coordinate–batch entries exactly zero | Larger means more exact zeros |
| Mixed-reward fraction | Fraction of puzzle groups with both successes and failures | Larger means more groups with a reward contrast |

Noise/signal uses the **full gradient**. Shape measures are computed per coordinate, then summarized
by their median across 4,096 coordinates. Larger kurtosis or Q95/Q50 suggests stronger extremes;
neither identifies a distribution by itself.

For noise/signal, $T$ is total noise variance and $\bar g$ is the mean over $B$ batches:
$$S=\|\bar g\|^2-T/B,\qquad R=T/S.$$
The correction removes sampling noise from estimated signal strength. We report $R$ only when $S>0$.

Thin lines show individual seeds. Thick lines show the four-seed mean; bands show the minimum–maximum,
not confidence intervals. SFT is a shared baseline. Lines connect measured checkpoints only.
“Heavier” and “lighter” counts use the eight selected series and the rule in the final section.
""")
    code(r"""
if len(overview):
    table = overview[['model', 'step', 'noise_signal', 'kurtosis', 'q95_q50', 'heavier', 'lighter', 'series']].copy()
    display(table.rename(columns={'noise_signal':'Noise/signal', 'kurtosis':'Excess kurtosis',
        'q95_q50':'Q95/Q50', 'heavier':'Heavier', 'lighter':'Lighter', 'series':'Series tested'}).round(2))
    show(gp.plot_across_checkpoints(frozen_summary), '01_properties_across_checkpoints')
""")
    md(r"""
## Which approximation predicts best?

**We compare five distributions:** Gaussian, Laplace, Student-t, generalized normal and skew normal.

**Data:** four coordinates and four projections, one pair from each selected query/value/MLP-up/MLP-down block.

| Source | Number of series |
|---|---:|
| Shared SFT | 8 |
| AdamW: 4 seeds × 3 checkpoints × 8 series | 96 |
| Muon: 4 seeds × 3 checkpoints × 8 series | 96 |
| **Total with all checkpoints available** | **200** |

Each series contains 128 batch observations. All five distributions are fitted to the same series.
In the saved snapshot, generalized normal has 197 scored series because three fits were omitted;
the others have 200 each.

**Prediction test:** split each series into three parts. Fit on two and score the remaining part.
Repeat until every observation has been scored without being used to fit its predictor.
The score is the average log predictive density/probability; **higher is better**.
Scaling and exact-zero probability are estimated from the training parts only.

**First plot — prediction quality:** candidate score minus Gaussian score, averaged across series.

- **Above zero:** better than Gaussian.
- **Below zero:** worse than Gaussian.
- **Near zero:** similar predictions.

Each available series has equal weight. The exported `score_summary` gives score ranges and counts;
check counts when fits are missing. Series are dependent, so these are descriptive averages.

**Second plot — frequency of first place:** each series gives one win to its highest-scoring family.
Winning 8 of 32 series gives **25%**. A tiny win counts as much as a large win; a close second gets
no win. Use the first plot to judge predictive quality and the second to see how often a family wins.

**Why can generalized normal lose?** It includes Laplace at $\beta=1$ and Gaussian at $\beta=2$.
Estimating the extra shape parameter can improve the training fit but worsen predictions on unseen data.
The numerical fitter can also miss the best fit. Few wins alone do not mean worst predictions.
""")
    code(r"""
if len(fits):
    score_summary = gp.predictive_score_summary(fits)
    with pd.option_context('display.max_rows', None):
        display(score_summary.round(4))
    show(gp.plot_predictive_scores(fits), '02_predictive_score_differences')
    show(gp.plot_fit_winners(fits), '02_predictive_model_comparison')
""")
    md(r"""
## Q-Q checks

**Do the observed gradients have a Gaussian shape?**

The horizontal axis shows expected Gaussian values. The vertical axis shows sorted observed gradients,
centered and divided by their sample SD.

- **Near the diagonal:** close to Gaussian shape.
- **Left end below and right end above the diagonal:** larger extremes than Gaussian.
- **Different departures on the two sides:** possible asymmetry.

Shading is a simulated 95% envelope for the whole curve **within each panel**. Departures outside it
suggest non-Gaussian shape. Exact zeros are included.

The two figures show a fixed query coordinate and MLP-down projection: seed 11 at steps 500 and 2,000,
plus shared SFT.
""")
    code(r"""
if analyses:
    show(gp.plot_representative_qq(analyses, 0), '03_qq_fixed_query_coordinate')
    show(gp.plot_representative_qq(analyses, 7), '04_qq_fixed_mlp_projection')
""")
    md(r"""
## Fitted densities and observed tails

**Both rows use the same query coordinate at step 2,000, seed 11.** Columns compare AdamW and Muon.
Exact zeros are excluded.

**Top row:** histograms and fitted densities, after centering and dividing by the nonzero SD.
Look for agreement near the peak and at the edges. Curves use all observations for illustration;
the earlier prediction scores use held-out observations.

**Bottom row:** the fraction of observations beyond each distance from the median, using robust scale
$1.4826\times\operatorname{median}|x-\operatorname{median}(x)|$.
A height of 0.05 at distance 3 means **5% lie at least three robust scale units from the median**.

- **Above the dashed Gaussian curve:** more extreme observations at that distance.
- **Below it:** fewer extreme observations.

The vertical axis is logarithmic to show rare events. Staircases are observed counts, with both signs
combined. The last steps depend on very few observations; they do not establish behavior beyond the data.
""")
    code(r"""
if analyses:
    show(gp.plot_final_fit_and_tail(analyses), '05_final_density_and_tail_comparison')
""")
    md(r"""
## Covariance structure

**Does noise concentrate in a few directions?** We analyze up to 64 saved query-matrix coordinates together.
A direction is a weighted combination of those coordinates.

The horizontal axis orders directions from most to least variable. The vertical axis shows each
direction's share of total noise variance, on a log scale.

- **Steep drop:** a few directions dominate.
- **Flatter curve:** noise is spread more evenly.

Lines show four-seed means; bands show minimum–maximum. The table summarizes all recorded blocks:

| Measure | Meaning | Example |
|---|---|---|
| Top share | Fraction of variance in the leading direction | 0.6 means 60% |
| Participation rank | Effective number of equally variable directions | 5 means concentration equivalent to five equal directions |

For variance shares $p_i$, participation rank is $1/\sum_i p_i^2$; it ranges from 1 to the number
of measured coordinates. The table takes medians across blocks and seeds.
These results describe the saved coordinate subspaces, not the full model.
""")
    code(r"""
if analyses:
    show(gp.plot_covariance_comparison(analyses), '06_covariance_comparison')
    covariance_overview = covariances.groupby(['optimizer', 'step']).agg(
        median_top_share=('top_eigenvalue_share', 'median'), median_participation_rank=('effective_rank', 'median'))
    display(covariance_overview.round(3))
""")
    md(r"""
## Reward vs. KL

**Which loss contribution varies more?** Compare gradients from the reward objective and the KL penalty
using the first 32 batches. KL already includes its **0.001 weight**.

- **Sketch trace:** total variance across the 4,096 saved coordinates; larger means more variation.
- **Kurtosis:** prominence of extremes relative to variance.
- **Zero fraction:** fraction of entries exactly zero.

The table reports medians across seeds for trace and coordinate-median kurtosis, and means for zero
fraction. Traces cover saved coordinates, not the full gradient.

Reward and KL variances need not add: their fluctuations can reinforce or cancel each other.
A small reconstruction error confirms that their vector sum matches the total gradient.
Only 32 batches are available here, so tail estimates are especially uncertain.
""")
    code(r"""
if len(components):
    component_summary = components.groupby(['optimizer', 'step', 'component']).agg(
        batches=('batches', 'min'), mean_zero_fraction=('zero_fraction', 'mean'),
        median_kurtosis=('excess_kurtosis_median', 'median'), median_noise_trace=('sketch_covariance_trace', 'median')).reset_index()
    component_summary['median_noise_trace'] = component_summary.median_noise_trace.map(lambda x: f'{x:.2e}')
    component_summary['mean_zero_fraction'] = component_summary.mean_zero_fraction.map(lambda x: f'{x:.4%}')
    display(component_summary.round(3))
    print('Largest reward + KL reconstruction relative error:',
          f"{frozen_summary.component_reconstruction_max.max():.3g}")
""")
    md(r"""
## Interpretation and reproducibility

- **Prediction:** compare average held-out score gains first; use win shares as a secondary summary.
- **Tail flags:** label a selected series heavier or lighter only when both kurtosis and Q95/Q50
  exceed the corresponding Gaussian reference limits in the same direction. Limits come from 2,000
  same-size simulations; at least 64 nonzero observations are required.
- **Limits:** flags describe observed values, not power-law tails or infinite variance. They are not
  corrected for testing many series. Distributions can differ across coordinates and checkpoints.
- **Extra diagnostics:** exports include Shapiro normality tests, BH-adjusted q-values, BIC and fit details.
  Lower BIC is better; higher held-out score is better. Rejecting Gaussian shape does not identify an alternative.
- **Reproducibility:** folds use seed 1701. Data sources and settings are exported with the results.

Expand code cells for implementation details. Set `DISPLAY_ALL_CHECKPOINT_PLOTS=True` for all diagnostic plots.
""")
    code(r"""
if DISPLAY_ALL_CHECKPOINT_PLOTS:
    for name, (probe, result) in analyses.items():
        show(gp.plot_qq(probe), 'detail_qq_' + name)
        show(gp.plot_fits(probe, result), 'detail_density_' + name)
        show(gp.plot_survival(probe), 'detail_tail_' + name)
        show(gp.plot_covariance(probe, result), 'detail_covariance_' + name)
if EXPORT:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tables = dict(observations=observation_table, overview=overview, checkpoint_inventory=checkpoints,
        probe_inventory=inventory, frozen_summary=frozen_summary, distribution_comparison=fits,
        conditional_tail_diagnostics=conditional, covariance_sketches=covariances, reward_kl_components=components)
    if len(fits):
        tables['predictive_score_summary'] = gp.predictive_score_summary(fits)
    for name, table in tables.items():
        table.to_csv(OUTPUT_DIR / (name + '.csv'), index=False)
    for name, (probe, result) in analyses.items():
        path = OUTPUT_DIR / 'checkpoints' / name
        path.mkdir(parents=True, exist_ok=True)
        result['coordinates'].to_csv(path / 'all_coordinate_statistics.csv', index=False)
    provenance = dict(snapshot_utc=SNAPSHOT.isoformat(), source_sha256=manifest['source_sha256'],
        main_manifest=manifest, probe_sha256=probe_digests, model_comparison=dict(families=gp.FAMILIES,folds=3,split_seed=1701),
        distribution_status='available' if analyses else 'pending',
        limitations=['fixed-prompt rollout noise', 'coordinate sketches', 'no asymptotic-tail inference'])
    (OUTPUT_DIR / 'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print('Exports:', OUTPUT_DIR)
""")
    notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
        language_info=dict(name='python', version='3.11')), nbformat=4, nbformat_minor=5)
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(notebook,indent=1)+'\n')
    return notebook


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['build','execute'])
    parser.add_argument('notebook',type=Path)
    args=parser.parse_args()
    (build if args.command=='build' else execute)(args.notebook)


if __name__=='__main__':
    main()
