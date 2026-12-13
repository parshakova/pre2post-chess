import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from gradient_reports import main
from gradient_reports.main_notebook import build
from gradient_reports.style import apply_style


@pytest.fixture
def main_root(tmp_path):
    root = tmp_path / "study"
    (root / "manifests").mkdir(parents=True)
    trials = []
    for method in ("adamw", "muon"):
        for i, seed in enumerate((11, 22, 33, 44)):
            output = root / "runs" / f"{method}_{seed}"
            output.mkdir(parents=True)
            trial = dict(id=f"{method}_{seed}", output=str(output), optimizer=method, seed=seed, lr=1e-5, steps=2)
            trials.append(trial)
            rows = [dict(step=s, metrics={main.PASS1: .01*(i+1)*(s+1), main.PASS4: .1,
                     "gradient_study/generated_tokens": 100, "timing_s/step": 12,
                     "timing_s/gen": 8, "timing_s/ref": 1, "timing_s/update_actor": 2}) for s in (0, 1, 2)]
            (output / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            (output / "run_1.json").write_text(json.dumps(dict(source_sha256="fixture", gpu="H200")))
            (output / "result.json").write_text(json.dumps(dict(completed=True, wall_seconds=3600)))
            diagnostics = output / "diagnostics/attempt1"
            diagnostics.mkdir(parents=True)
            schema = dict(mode="train", provenance=dict(source_sha256="fixture"),
                          blocks=[dict(name="model.layers.0.self_attn.q_proj.weight", shape=[2, 2], indices=[0], start=0, stop=1)])
            (diagnostics / "schema.json").write_text(json.dumps(schema))
            records = [dict(step=s, gradient_norm=.1, gradient_abs_max=.02, cosine_previous=.2,
                           finite=True, update_norm=.01, relative_update_norm=.001, clipped=False,
                           update_skipped=False, block_norms=[.1]) for s in (1, 2)]
            np.savez_compressed(diagnostics / "samples_1_2.npz", records=np.array([json.dumps(r) for r in records]))
    manifest = dict(trials=trials, source_sha256="fixture", main_seeds=[11, 22, 33, 44], selection_steps=[100, 200])
    (root / "manifests/main.json").write_text(json.dumps(manifest))
    (root / "manifests/probes.json").write_text(json.dumps(dict(trials=[dict(id="shared_sft_step0",
        optimizer="adamw", output=str(root / "probes/step0"), source_step=0, steps=128)])))
    return root


def test_four_seed_means_require_every_prescribed_seed_and_common_support():
    seeds = [11, 22, 33, 44]
    curves = [(s, np.array([0, 100+i*10]), np.array([0., i+1.])) for i, s in enumerate(seeds)]
    assert main.align(curves[:3], seeds) is None
    assert main.align(curves[:3]+[curves[0]], seeds) is None
    grid, values = main.align(curves, seeds, interpolate=True, support=(20, 80))
    assert grid.min() == 20 and grid.max() == 80
    assert values.shape == (4, 160)
    assert values[3, -1] == pytest.approx(4*80/130)


def test_endpoints_are_final_not_best_and_sd_uses_four_seeds(main_root):
    study = main.load_study(main_root)
    endpoints = main.endpoint_table(study)
    assert len(endpoints) == 8
    assert endpoints.gradient_records.eq(2).all()
    assert endpoints.nonfinite_gradients.eq(0).all()
    summary = main.summary_table(endpoints)
    assert summary.final_pass1_pct_mean.tolist() == pytest.approx([7.5, 7.5])
    assert summary.final_pass1_pct_sd.tolist() == pytest.approx([np.std([3, 6, 9, 12], ddof=1)]*2)
    assert summary.completed.eq(4).all()
    assert not study['probe_coverage'].completed.any()
    mask = study['metrics'].trial_id.eq('adamw_11') & study['metrics'].step.eq(2)
    study['metrics'].loc[mask, main.PASS1] = np.nan
    assert np.isnan(main.endpoint_table(study).loc[lambda d: d.trial_id.eq('adamw_11'), 'final_pass1_pct'].iloc[0])


def test_diagnostic_source_mismatch_is_rejected(main_root):
    path = main_root / "runs/adamw_11/diagnostics/attempt1/schema.json"
    schema = json.loads(path.read_text())
    schema['provenance']['source_sha256'] = 'wrong'
    path.write_text(json.dumps(schema))
    with pytest.raises(ValueError, match='provenance'):
        main.load_study(main_root)


def test_main_figures_render_and_exports_preserve_snapshot(main_root, tmp_path):
    apply_style(False)
    study = main.load_study(main_root)
    endpoints = main.endpoint_table(study)
    summary = main.summary_table(endpoints)
    figures = [main.plot_development(study), main.plot_seeds(study), main.plot_endpoints(study, endpoints),
               main.plot_efficiency(study), main.plot_timing(study, endpoints), main.plot_blocks(study),
               main.dashboard(study, [('diagnostics/gradient_norm', 'Gradient norm', False, True)])]
    for fig in figures:
        fig.canvas.draw()
        plt.close(fig)
    main.export_tables(study, endpoints, summary, tmp_path / 'export')
    provenance = json.loads((tmp_path / 'export/provenance.json').read_text())
    assert provenance['diagnostic_sha256'] and provenance['manifest']['main_seeds'] == [11, 22, 33, 44]
    assert (tmp_path / 'export/gradient_records.csv').exists()


def test_main_notebook_has_no_training_or_slurm_actions(tmp_path):
    notebook = build(tmp_path / 'main.ipynb')
    code = '\n'.join(c['source'] for c in notebook['cells'] if c['cell_type'] == 'code')
    assert 'report.frozen_report' in code
    assert 'FROZEN PROBES PENDING' in code
    assert 'sbatch' not in code and 'run_ppo' not in code


def test_frozen_qq_requires_a_single_complete_frozen_attempt(main_root, tmp_path):
    apply_style(False)
    study = main.load_study(main_root)
    directory = tmp_path / 'probe'
    directory.mkdir()
    schema = dict(mode='probe', provenance=dict(source_sha256='fixture'),
                  blocks=[dict(name='model.layers.0.self_attn.q_proj.weight', indices=[0], start=0, stop=1)])
    (directory / 'schema.json').write_text(json.dumps(schema))
    samples = np.random.default_rng(7).normal(size=(128, 1)).astype('float32')
    np.savez_compressed(directory / 'samples_1_128.npz', coordinates=samples,
                        records=np.array([json.dumps(dict(step=i+1)) for i in range(128)]))
    entry = SimpleNamespace(attempt_directory=str(directory), requested_batches=128,
                            optimizer='adamw', checkpoint='adamw_seed11_step500')
    row, fig = main.frozen_report(study, entry)
    assert row['batches'] == 128 and row['constant_coordinate_fraction'] == 0
    fig.canvas.draw()
    plt.close(fig)
    entry.requested_batches = 129
    with pytest.raises(ValueError, match='unexpected number'):
        main.frozen_report(study, entry)
    entry.requested_batches = 128
    schema['mode'] = 'train'
    (directory / 'schema.json').write_text(json.dumps(schema))
    with pytest.raises(ValueError, match='Frozen probe mode/source'):
        main.frozen_report(study, entry)
