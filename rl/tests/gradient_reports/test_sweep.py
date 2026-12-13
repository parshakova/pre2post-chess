import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from gradient_reports import sweep
from gradient_reports.notebook import build, execute
from gradient_reports.style import apply_style, rate_axis


@pytest.fixture
def study_root(tmp_path):
    root = tmp_path / "study"
    (root / "manifests").mkdir(parents=True)
    trials = [dict(id=f"{method}_{rate}_{seed}", optimizer=method, lr=rate, seed=seed, steps=200,
                   output=str(root / "runs" / f"{method}_{rate}_{seed}"))
              for method in ("adamw", "muon") for rate in (1e-6, 3e-6, 1e-5, 3e-5)
              for seed in (101, 202, 303)]
    (root / "manifests/sweep.json").write_text(json.dumps(dict(trials=trials, source_sha256="fixture",
        tuning_seeds=[101, 202, 303], selection_steps=[100, 200], selection_metric=sweep.PASS1)))
    return root


def put_metrics(trial, rows):
    output = Path(trial["output"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_live_jsonl_deduplicates_steps_and_handles_partial_tail(tmp_path):
    path = tmp_path / "metrics.jsonl"
    rows = [dict(step=0, metrics={sweep.PASS1: .1}),
            dict(step=1, metrics={"gradient_study/generated_tokens": 100, "timing_s/step": 12}),
            dict(step=1, metrics={"gradient_study/generated_tokens": 110, "timing_s/step": 13}),
            dict(step=2, metrics={"gradient_study/generated_tokens": 200, "timing_s/step": 25, "timing_s/testing": 10})]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + '{"step":')
    frame, digest, notes = sweep.read_metrics(path)
    assert frame.step.tolist() == [0, 1, 2]
    assert frame.generated_tokens_cumulative.iloc[-1] == 310
    assert frame.recorded_training_gpu_hours.iloc[-1] == 28/3600
    assert frame.complete_token_trace.all() and digest and len(notes) == 1
    path.write_text('{broken}\n' + json.dumps(rows[0]) + '\n')
    with pytest.raises(ValueError, match="Malformed metric"):
        sweep.read_metrics(path)


def test_missing_updates_do_not_claim_complete_token_accounting(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(json.dumps(dict(step=2, metrics={"gradient_study/generated_tokens": 100})) + "\n")
    frame, _, notes = sweep.read_metrics(path)
    assert not frame.complete_token_trace.any()
    assert notes


def test_selection_requires_three_seeds_and_complete_lr_grid(study_root):
    manifest = json.loads((study_root / "manifests/sweep.json").read_text())
    for trial in manifest["trials"]:
        if trial["optimizer"] == "muon" or trial["lr"] == 3e-5:
            continue
        put_metrics(trial, [dict(step=s, metrics={sweep.PASS1: .1}) for s in (0, 100, 200)])
    study = sweep.load_study(study_root, load_gradients=False)
    summary = sweep.lr_summary(study)
    assert not sweep.selected_rates(study, summary)
    assert summary.loc[summary.optimizer.eq("muon"), "mean_score"].isna().all()
    for trial in manifest["trials"]:
        if trial["optimizer"] == "adamw" and trial["lr"] == 3e-5:
            put_metrics(trial, [dict(step=s, metrics={sweep.PASS1: .1}) for s in (0, 100, 200)])
    study = sweep.load_study(study_root, load_gradients=False)
    selected = sweep.selected_rates(study, sweep.lr_summary(study))
    assert selected["adamw"]["lr"] == 1e-6
    assert selected["adamw"]["grid_edge"]
    assert "muon" not in selected


def test_curve_alignment_never_extrapolates_or_shrinks_seed_count():
    curves = [(101, np.array([0, 100]), np.array([0., .1])),
              (202, np.array([0, 200]), np.array([0., .2])),
              (303, np.array([0, 100]), np.array([0., .3]))]
    assert sweep.aligned(curves[:2]) is None
    grid, mean, low, high = sweep.aligned(curves, interpolate=True)
    assert grid.min() == 0 and grid.max() == 100
    assert mean[-1] == pytest.approx((.1 + .1 + .3)/3)
    assert low[-1] == pytest.approx(.1) and high[-1] == pytest.approx(.3)
    assert sweep.aligned(curves)[0].tolist() == [0]


def test_all_pending_study_renders_without_fabricating_results(study_root):
    apply_style(False)
    study = sweep.load_study(study_root, load_gradients=False)
    summary = sweep.lr_summary(study)
    assert study["runs"].status.eq("pending").all()
    assert summary.mean_score.isna().all()
    figures = [sweep.plot_progress(study), sweep.plot_lr_sweep(study, summary),
               sweep.plot_learning(study), sweep.plot_timing(study), sweep.plot_diagnostics(study, "muon")]
    for figure in figures:
        figure.canvas.draw()
        plt.close(figure)


def test_learning_rate_ticks_remain_readable_in_paper_sized_panel():
    apply_style(False)
    figure, axis = plt.subplots(figsize=(3.2, 2.3))
    rate_axis(axis, [1e-6, 3e-6, 5e-6, 1e-5, 1.5e-5, 3e-5, 5e-5, 1e-4, 1.5e-4, 3e-4, 5e-4, 1.5e-3])
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    labels = [label.get_window_extent(renderer) for label in axis.get_xticklabels()]
    assert len(labels) == 4
    assert all(left.x1 < right.x0 for left, right in zip(labels, labels[1:]))
    plt.close(figure)


def test_notebook_builder_and_plain_python_execution(tmp_path):
    path = tmp_path / "report.ipynb"
    notebook = build(path)
    assert notebook["nbformat"] == 4
    assert all("id" in cell for cell in notebook["cells"])
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile(cell["source"], "notebook-cell", "exec")
    notebook["cells"] = [dict(cell_type="code", id="testcell", metadata={}, execution_count=None,
                             outputs=[], source="answer = 42\nprint(answer)\ndisplay(answer)\n")]
    path.write_text(json.dumps(notebook))
    executed = execute(path)
    assert executed["cells"][0]["execution_count"] == 1
    outputs = executed["cells"][0]["outputs"]
    assert outputs[0]["text"] == "42\n" and outputs[1]["data"]["text/plain"] == "42"
