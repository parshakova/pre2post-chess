import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest

from gradient_reports import properties as gp
from gradient_reports.properties_notebook import build
from gradient_reports.style import apply_style


def test_heavy_t_predicts_better_than_gaussian_with_zero_atom():
    rng = np.random.default_rng(41)
    x = rng.standard_t(3, size=2048)*1e-6
    x[rng.random(len(x)) < .35] = 0
    table, models = gp.compare_families(x)
    rows = table.set_index('family')
    assert rows.loc['Student-t', 'delta_vs_gaussian'] > .05
    assert models['Student-t']['p_zero_mle'] == pytest.approx(np.mean(x == 0))
    assert 1 < models['Student-t']['params'][0] < 8
    assert table.winner.sum() == 1
    assert np.isfinite(gp.hurdle_logpdf('Gaussian', models['Gaussian'], x)).all()


def test_gaussian_is_competitive_and_zero_prediction_is_finite():
    rng = np.random.default_rng(7)
    x = rng.normal(size=1536)
    table, models = gp.compare_families(x)
    baseline = table.loc[table.family.eq('Gaussian'), 'cv_log_score'].iloc[0]
    assert table.cv_log_score.max()-baseline < .02
    assert np.isfinite(gp.hurdle_logpdf('Gaussian', models['Gaussian'], [0, 1, -1])).all()
    assert gp.compare_families(np.zeros(128))[0].empty
    assert gp.compare_families(np.arange(8.))[0].empty


def test_generalized_normal_can_represent_light_tails():
    x = np.random.default_rng(19).uniform(-np.sqrt(3), np.sqrt(3), size=1024)
    params, converged, boundary = gp.fit_family('Generalized normal', x)
    assert converged and params[0] > 2
    measures = gp.distribution_statistics(x[:, None])
    reference = gp.gaussian_tail_reference(len(x))
    assert measures['excess_kurtosis'][0] < reference['excess_kurtosis'][0]
    assert measures['q95_q50'][0] < reference['q95_q50'][0]


def test_heldout_model_scores_are_invariant_to_gradient_units():
    x = np.random.default_rng(8).normal(size=256)
    x[::5] = 0
    a, _ = gp.compare_families(x)
    b, _ = gp.compare_families(x*100)
    for family in ('Gaussian', 'Laplace'):
        aa = a.loc[a.family.eq(family)].iloc[0]
        bb = b.loc[b.family.eq(family)].iloc[0]
        assert aa.delta_vs_gaussian == pytest.approx(bb.delta_vs_gaussian, abs=1e-7)


def test_predictive_summary_preserves_loss_magnitude_despite_more_wins():
    import pandas as pd
    fits = pd.DataFrame([
        dict(optimizer='shared', step=0, family=family, delta_vs_gaussian=delta)
        for family, deltas in [('Gaussian', [0., 0., 0.]),
                                ('Generalized normal', [.01, .01, -1.])]
        for delta in deltas])
    summary = gp.predictive_score_summary(fits).set_index('family')
    row = summary.loc['Generalized normal']
    assert row.mean_delta == pytest.approx(-.98/3)
    assert (row.min_delta, row.max_delta, row.series_scored) == (-1., .01, 3)
    apply_style(False)
    fig = gp.plot_predictive_scores(fits)
    fig.canvas.draw()
    plt.close(fig)


@pytest.fixture
def frozen(tmp_path):
    directory = tmp_path / 'probe'
    directory.mkdir()
    blocks = [dict(name='model.layers.0.'+name, indices=[0, 1], start=2*i, stop=2*i+2)
              for i, name in enumerate(('self_attn.q_proj.weight', 'self_attn.v_proj.weight',
                                         'mlp.up_proj.weight', 'mlp.down_proj.weight'))]
    model = tmp_path / 'model'
    schema = dict(mode='probe', provenance=dict(source_sha256='fixture', trial='muon_seed11_step500', model=str(model)), blocks=blocks)
    (directory / 'schema.json').write_text(json.dumps(schema))
    rng = np.random.default_rng(12)
    x = rng.normal(size=(128, 8)).astype('float32')*1e-6
    x[::4] = 0
    records = [dict(step=i+1, gradient_norm=float(np.linalg.norm(x[i])),
                    metadata=dict(reward_mean=.1, mixed_group_fraction=.2, generated_tokens=100),
                    component_reconstruction_relative_error=0) for i in range(128)]
    for start, stop in ((0, 32), (32, 128)):
        payload = dict(coordinates=x[start:stop], records=np.array([json.dumps(r) for r in records[start:stop]]))
        if start == 0:
            payload.update(reward_coordinates=x[:32]*.8, kl_coordinates=x[:32]*.2)
        np.savez_compressed(directory / f'samples_{start+1}_{stop}.npz', **payload)
    (directory / 'noise_summary.json').write_text(json.dumps(dict(batches=128, covariance_trace=.1,
        mean_gradient_norm_squared=.02, debiased_signal_squared=.019, noise_to_signal=.1/.019)))
    entry = SimpleNamespace(attempt_directory=str(directory), checkpoint='muon_seed11_step500',
                            optimizer='muon', seed=11, step=500, batches=128, model=str(model))
    return gp.load_probe(entry, dict(source_sha256='fixture'))


def test_frozen_analysis_separates_atoms_and_sketch_covariance(frozen):
    result = gp.analyze_probe(frozen)
    assert len(result['coordinates']) == 8
    assert np.allclose(result['coordinates'].zero_fraction, .25)
    assert result['conditional'].nonzero_samples.eq(96).all()
    assert result['covariance'].effective_rank.le(2).all()
    assert result['components'].batches.eq(32).all()
    summary = gp.probe_summary(frozen, result)
    assert summary['batches'] == 128 and summary['full_zero_gradient_fraction'] == .25
    assert summary['covariance_trace'] == .1
    apply_style(False)
    for fig in (gp.plot_qq(frozen), gp.plot_fits(frozen, result), gp.plot_survival(frozen),
                gp.plot_covariance(frozen, result)):
        fig.canvas.draw()
        plt.close(fig)
    import pandas as pd
    summaries = [dict(summary, optimizer=method, seed=seed, step=step) for method in ('adamw', 'muon')
                 for seed in (11, 22, 33, 44) for step in (500, 2000)]
    summaries.append(dict(summary, optimizer='shared', seed=0, step=0))
    fig = gp.plot_across_checkpoints(pd.DataFrame(summaries))
    fig.canvas.draw()
    plt.close(fig)


def test_loader_rejects_training_and_duplicate_probe_batches(frozen):
    entry = frozen['entry']
    directory = Path(entry.attempt_directory)
    schema = frozen['schema'].copy();schema['mode'] = 'train'
    (directory / 'schema.json').write_text(json.dumps(schema))
    with pytest.raises(ValueError, match='frozen probes'):
        gp.load_probe(entry, dict(source_sha256='fixture'))
    schema['mode'] = 'probe'
    (directory / 'schema.json').write_text(json.dumps(schema))
    np.savez_compressed(directory / 'samples_duplicate.npz', coordinates=np.zeros((1, 8)),
                        records=np.array([json.dumps(dict(step=1))]))
    with pytest.raises(ValueError, match='Duplicate frozen batch'):
        gp.load_probe(entry, dict(source_sha256='fixture'))


def test_all_zero_probe_has_no_continuous_tail_verdict(frozen):
    frozen['x'] = np.zeros_like(frozen['x'])
    result = gp.analyze_probe(frozen)
    assert result['fits'].empty
    assert result['coordinates'].constant.all()
    assert result['conditional'].zero_fraction.eq(1).all()
    assert result['conditional'].q95_q50.isna().all()
    assert result['conditional'].tail_indication.eq('constant or insufficient nonzero variation').all()


def test_largest_completed_budget_selected_without_combining():
    import pandas as pd
    frame = pd.DataFrame([dict(checkpoint='a', batches=128, completed=True, attempt_directory='pilot'),
                          dict(checkpoint='a', batches=1024, completed=False, attempt_directory=None),
                          dict(checkpoint='b', batches=128, completed=True, attempt_directory='small'),
                          dict(checkpoint='b', batches=1024, completed=True, attempt_directory='large')])
    selected = gp.choose_probes(frame).set_index('checkpoint')
    assert selected.loc['a', 'attempt_directory'] == 'pilot'
    assert selected.loc['b', 'attempt_directory'] == 'large'


def test_properties_notebook_does_not_fit_nonstationary_training_gradients(tmp_path):
    notebook = build(tmp_path / 'properties.ipynb')
    source = '\n'.join(c['source'] for c in notebook['cells'] if c['cell_type'] == 'code')
    assert 'gp.load_probe' in source and 'gp.cached_analysis' in source
    assert 'gp.compare_families(coordinate_traces' not in source
    assert 'subprocess' not in source and 'sbatch' not in source


def test_cached_results_and_concise_seed_aggregation(frozen, tmp_path, monkeypatch):
    import pandas as pd
    analyze = gp.analyze_probe
    calls = []
    def counted(probe):
        calls.append(1)
        return analyze(probe)
    monkeypatch.setattr(gp, 'analyze_probe', counted)
    a = gp.cached_analysis(frozen, tmp_path / 'cache')
    b = gp.cached_analysis(frozen, tmp_path / 'cache')
    assert len(calls) == 1
    pd.testing.assert_frame_equal(a['coordinates'], b['coordinates'], check_dtype=False, check_exact=False)
    assert b['models'][0]['Gaussian']['params'] == pytest.approx(a['models'][0]['Gaussian']['params'])
    analyses, summary, fits, tails = {}, [], [], []
    for method in ('adamw', 'muon'):
        for seed in (11, 22, 33, 44):
            for step in (500, 2000):
                entry = SimpleNamespace(checkpoint=f'{method}_{seed}_{step}', optimizer=method, seed=seed, step=step)
                probe = dict(frozen, entry=entry)
                analyses[entry.checkpoint] = (probe, b)
                summary.append(gp.probe_summary(probe, b))
                fits.append(b['fits'].assign(optimizer=method, step=step))
                tails.append(b['conditional'].assign(optimizer=method, step=step))
    entry = SimpleNamespace(checkpoint='shared_sft_step0', optimizer='shared', seed=0, step=0)
    probe = dict(frozen, entry=entry);analyses[entry.checkpoint] = (probe, b)
    summary.append(gp.probe_summary(probe, b))
    fits.append(b['fits'].assign(optimizer='shared', step=0))
    tails.append(b['conditional'].assign(optimizer='shared', step=0))
    summary, fits, tails = pd.DataFrame(summary), pd.concat(fits), pd.concat(tails)
    overview = gp.concise_tables(summary, fits, tails)
    assert overview.checkpoints.tolist() == [1, 4, 4, 4, 4]
    assert overview.series.tolist() == [8, 32, 32, 32, 32]
    assert len(gp.observations(summary, fits, tails)) == 5
    apply_style(False)
    for fig in (gp.plot_fit_winners(fits), gp.plot_representative_qq(analyses, 0),
                gp.plot_final_fit_and_tail(analyses), gp.plot_covariance_comparison(analyses)):
        fig.canvas.draw()
        plt.close(fig)
