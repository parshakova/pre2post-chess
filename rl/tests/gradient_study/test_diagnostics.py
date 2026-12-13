import json

import numpy as np
import pytest
import torch

from gradient_study.analyze import analyze, covariance_summary, distribution_statistics, fdr_adjust, load_samples
from gradient_study.diagnostics import GradientRecorder, group_statistics
from gradient_study.runtime import evaluation_summary
from gradient_study.seeding import request_seed


def test_group_histogram_respects_uid():
    scores = np.concatenate([np.r_[np.ones(k), np.zeros(8-k)] for k in range(9)])
    ids = np.repeat(np.arange(9), 8)
    indices = np.random.default_rng(1).permutation(len(scores))
    result = group_statistics(scores[indices], uids=ids[indices])
    assert result["success_histogram"] == [1] * 9
    assert result["mixed_group_fraction"] == 7 / 9
    with pytest.raises(ValueError, match="Incomplete"):
        group_statistics(scores[:-1], uids=ids[:-1])


def test_request_seeds_are_unique_and_reproducible():
    seeds = [request_seed(11, "train", 100, i, turn) for i in range(512) for turn in range(6)]
    assert len(set(seeds)) == len(seeds)
    assert seeds[0] == request_seed(11, "train", 100, 0, 0)
    assert seeds[0] != request_seed(11, "validation", 100, 0, 0)
    assert seeds[0] != request_seed(11, "train", 101, 0, 0)


def test_recording_welford_and_analysis(policy, tmp_path):
    recorder = GradientRecorder(policy, dict(directory=str(tmp_path / "probe"), mode="probe",
                                            coordinates=200, flush_every=4))
    generator = torch.Generator().manual_seed(44)
    reference = []
    before = {name: p.clone() for name, p in policy.named_parameters()}
    for step in range(1, 33):
        for p in policy.parameters():
            p.grad = torch.randn(p.shape, generator=generator)
        reference.append(torch.cat([p.grad.reshape(-1) for p in policy.parameters()]).clone())
        recorder.capture(step)
        recorder.finish(clipped=False)
    recorder.flush()
    assert len(list((tmp_path / "probe").glob("samples_*.npz"))) == 8
    summary = json.loads((tmp_path / "probe/noise_summary.json").read_text())
    reference = torch.stack(reference).double()
    assert summary["batches"] == 32
    assert summary["covariance_trace"] == pytest.approx(reference.var(dim=0, unbiased=True).sum().item(), rel=1e-6)
    for name, p in policy.named_parameters():
        torch.testing.assert_close(p, before[name])
    result = analyze([tmp_path / "probe"], tmp_path / "analysis")
    assert result["batches"] == 32
    assert list((tmp_path / "analysis").glob("qq_*.svg"))


def test_gaussian_and_student_t_diagnostics():
    rng = np.random.default_rng(77)
    gaussian = distribution_statistics(rng.normal(size=(20000, 8)))
    student = distribution_statistics(rng.standard_t(3, size=(20000, 8)))
    assert np.median(gaussian["excess_kurtosis"]) == pytest.approx(0, abs=.15)
    assert np.median(gaussian["q99_q50"]) == pytest.approx(3.819, rel=.04)
    assert np.median(student["excess_kurtosis"]) > 5
    assert np.median(student["q99_q50"]) > 6
    np.testing.assert_allclose(fdr_adjust([.01, .04, .03]), [.03, .04, .04])
    cov = covariance_summary(np.outer(rng.normal(size=500), np.arange(1, 11)))
    assert cov["effective_rank"] == pytest.approx(1)


def test_constants_nonstationarity_and_exact_pass16(policy, tmp_path):
    output = distribution_statistics(np.zeros((32, 5)))
    assert output["constant"].all()
    assert np.isnan(output["q99_q50"]).all()
    recorder = GradientRecorder(policy, dict(directory=str(tmp_path / "train"), mode="train", coordinates=200))
    for step in range(1, 9):
        for p in policy.parameters():
            p.grad = torch.randn_like(p)
        recorder.capture(step)
        recorder.finish(False)
    recorder.flush()
    with pytest.raises(ValueError, match="nonstationary"):
        analyze([tmp_path / "train"], tmp_path / "analysis")
    metrics = evaluation_summary(["B1"] * 16 + ["B2"] * 16,
                                 ["a"] * 16 + ["b"] * 16, [1] + [0] * 31)
    assert metrics["evaluation/all/pass@16"] == .5
    assert metrics["evaluation/all/pass@1"] == 1 / 32
