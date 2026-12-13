import copy

import pytest
import torch

from gradient_study.optimizers import MuonAdamW, build_optimizer, newton_schulz


def test_auxiliary_adamw_matches_torch():
    torch.manual_seed(1)
    a = torch.nn.Parameter(torch.randn(5, 7, dtype=torch.float64))
    b = torch.nn.Parameter(a.detach().clone())
    reference = torch.optim.AdamW([a], lr=3e-5, weight_decay=.02)
    hybrid = MuonAdamW([dict(params=[b], use_muon=False, lr=3e-5)], weight_decay=.02)
    for _ in range(5):
        grad = torch.randn_like(a)
        a.grad, b.grad = grad.clone(), grad.clone()
        reference.step()
        hybrid.step()
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


def test_muon_group_assignment_and_resume(policy):
    config = dict(name="muon", lr=5e-5, aux_lr=1e-5)
    optimizer = build_optimizer(policy, config)
    assert optimizer.param_groups[0]["param_names"] == ["hidden.weight"]
    assert set(optimizer.param_groups[1]["param_names"]) == {
        "embed.weight", "lm_head.weight", "norm.weight", "norm.bias"}
    for p in policy.parameters():
        p.grad = torch.randn_like(p)
    optimizer.step()
    restored = copy.deepcopy(policy)
    resumed = build_optimizer(restored, config)
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    for a, b in zip(policy.parameters(), restored.parameters()):
        a.grad = torch.randn_like(a)
        b.grad = a.grad.clone()
    optimizer.step()
    resumed.step()
    for a, b in zip(policy.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(5, 11), (11, 5), (8, 8)])
def test_muon_direction_scale_and_zero(shape):
    torch.manual_seed(8)
    matrix = torch.randn(shape)
    direction = newton_schulz(matrix)
    assert direction.shape == matrix.shape
    assert torch.isfinite(direction).all()
    torch.testing.assert_close(direction, newton_schulz(matrix * 100), rtol=2e-4, atol=2e-4)
    assert torch.count_nonzero(newton_schulz(torch.zeros(shape))) == 0


@pytest.mark.parametrize("shape", [(7, 12), (12, 7), (8, 8)])
def test_polar_express_converges_to_svd_polar_factor(shape):
    torch.manual_seed(25)
    rank = min(shape)
    left = torch.linalg.qr(torch.randn(shape[0], rank))[0]
    right = torch.linalg.qr(torch.randn(shape[1], rank))[0]
    singular_values = torch.logspace(-2, 0, rank)
    matrix = (left * singular_values) @ right.T
    torch.testing.assert_close(newton_schulz(matrix, steps=10), left @ right.T,
                               rtol=3e-4, atol=3e-4)


def test_polar_express_rank_deficiency_and_repeat_last_polynomial():
    matrix = torch.diag(torch.tensor([1., .1, 0., 0.]))
    expected = torch.diag(torch.tensor([1., 1., 0., 0.]))
    torch.testing.assert_close(newton_schulz(matrix, steps=12), expected, rtol=3e-4, atol=3e-4)


@pytest.mark.parametrize("steps", [0, -1, 1.5, True])
def test_polar_express_rejects_invalid_iteration_counts(steps):
    with pytest.raises(ValueError, match="positive integer"):
        newton_schulz(torch.eye(3), steps=steps)


def test_flattening_and_invalid_optimizer_rejected(policy):
    policy.hidden.weight._is_flat_param = True
    with pytest.raises(ValueError, match="flattened"):
        build_optimizer(policy, dict(name="muon", lr=1e-5))
    with pytest.raises(ValueError, match="Unknown optimizer"):
        build_optimizer(policy, dict(name="invalid", lr=1e-5))


def test_tied_embeddings_stay_in_auxiliary_adamw(policy):
    policy.lm_head.weight = policy.embed.weight
    optimizer = build_optimizer(policy, dict(name="muon", lr=5e-5))
    assert optimizer.param_groups[0]["param_names"] == ["hidden.weight"]
    assert sum(p is policy.embed.weight for group in optimizer.param_groups for p in group["params"]) == 1
    assert any(p is policy.embed.weight for p in optimizer.param_groups[1]["params"])
