import itertools

import numpy as np
import pytest
from scipy import integrate

from gradient_reports import covariance_research as cr


def test_covariance_equals_pairwise_u_statistic():
    rng = np.random.default_rng(8)
    rewards = rng.normal(size=(3, 8))
    scores = rng.normal(size=(3, 8, 4))
    pairwise = sum((rewards[:, i] - rewards[:, j])[:, None] * (scores[:, i] - scores[:, j])
                   for i in range(8) for j in range(i + 1, 8)) / (8 * 7)
    np.testing.assert_allclose(cr.group_gradients(rewards, scores), pairwise)
    np.testing.assert_allclose(cr.group_gradients(rewards + 100, scores), pairwise, atol=1e-13)


def test_binary_normalized_target_by_exact_enumeration():
    k, p = 5, .17
    expected = 0.
    for response in itertools.product((0., 1.), repeat=k):
        rewards = np.array(response)[None]
        scores = (rewards - p)[..., None]
        probability = p ** rewards.sum() * (1 - p) ** (k - rewards.sum())
        expected += probability * cr.group_gradients(rewards, scores, normalized=True)[0, 0]
    assert expected == pytest.approx(cr.binary_factor(k, p), abs=1e-14)
    assert cr.binary_factor(k, 0) == cr.binary_factor(k, 1) == 0


@pytest.mark.parametrize('normalized', [False, True])
def test_conditional_group_covariance_matches_direct_sampling(normalized):
    rng = np.random.default_rng(17)
    n, k, p = 40000, 8, .2
    direction = np.array([1., -.5])
    noise_covariance = np.diag([.3, 1.])
    rewards = rng.binomial(1, p, size=(n, k)).astype(float)
    features = direction + rng.normal(size=(n, k, 2)) * np.sqrt(np.diag(noise_covariance))
    scores = features * (rewards - p)[..., None]
    mean, covariance = cr.binary_group_moments(k, p, -p * direction, (1 - p) * direction,
        p ** 2 * noise_covariance, (1 - p) ** 2 * noise_covariance, normalized)
    values = cr.group_gradients(rewards, scores, normalized)
    assert np.all(np.abs(values.mean(0) - mean) < 4 * np.sqrt(np.diag(covariance) / n))
    np.testing.assert_allclose(np.cov(values.T, ddof=0), covariance, rtol=.04, atol=3e-4)
    coefficient = cr.binary_factor(k, p) if normalized else p * (1 - p)
    np.testing.assert_allclose(mean, coefficient * direction)


def test_score_whitened_covariance_has_intrinsic_unit_bound_even_if_rank_deficient():
    rng = np.random.default_rng(11)
    scores = rng.standard_t(2.1, size=(8, 32))
    rewards = (scores[:, 0] > 0).astype(float)
    direction = cr.score_whitened_covariance(rewards, scores)
    assert np.linalg.norm(direction) <= 1 + 1e-8
    regularized = cr.score_whitened_covariance(rewards, scores, ridge=1)
    assert np.linalg.norm(regularized) <= np.linalg.norm(direction) + 1e-8
    assert np.linalg.norm(cr.score_whitened_covariance(np.ones(8), scores)) == 0


def test_score_energy_baseline_eliminates_bernoulli_noise_in_known_case():
    p = .1
    rewards = np.array([0., 1., 0., 0., 1.])
    scores = (rewards - p)[:, None] * np.array([1., 2.])
    values = (rewards - (1 - p))[:, None] * scores
    np.testing.assert_allclose(values, np.tile(p * (1 - p) * np.array([1., 2.]), (5, 1)))


def test_crossfit_baseline_does_not_use_own_fold_rewards():
    rng = np.random.default_rng(9)
    rewards = rng.binomial(1, .4, size=(8, 8)).astype(float)
    scores = rng.normal(size=(8, 8, 3))
    _, before = cr.crossfit_contributions(rewards, scores)
    changed = rewards.copy()
    changed[:4] = 1 - changed[:4]
    _, after = cr.crossfit_contributions(changed, scores)
    assert before[0] == after[0]
    assert before[1] != after[1]


@pytest.mark.parametrize('kind,shape', [('gaussian', 0.), ('student', 4.), ('slash', 4.), ('nig', .5)])
def test_precision_weight_is_derivative_of_log_likelihood(kind, shape):
    x = np.array([2., -1., .4])
    mean = np.array([.2, .1, -.3])
    scale = np.array([.5, 2., 1.])
    _, delta = cr.log_density(x, mean, scale, kind, shape)
    q = cr.mixture_precision(kind, delta, len(x), shape)
    derivative = []
    for j in range(len(x)):
        offset = np.zeros_like(mean)
        offset[j] = 1e-6
        derivative.append((cr.log_density(x, mean + offset, scale, kind, shape)[0]
                           - cr.log_density(x, mean - offset, scale, kind, shape)[0]) / 2e-6)
    np.testing.assert_allclose(derivative, q * (x - mean) / scale, rtol=1e-6)


@pytest.mark.parametrize('kind,shape', [('gaussian', 0.), ('student', 4.), ('slash', 4.), ('nig', .5)])
def test_observation_densities_are_normalized(kind, shape):
    def density(value):
        return np.exp(cr.log_density(np.array([value]), np.zeros(1), np.ones(1), kind, shape)[0])
    mass, _ = integrate.quad(density, -np.inf, np.inf, epsabs=1e-7)
    assert mass == pytest.approx(1, abs=1e-6)


def test_gaussian_tracker_matches_regularized_joint_mode():
    tr = cr.Tracker([1., -1.], [2., 3.], 'gaussian', 0., beta=.9)
    innovation = np.array([2., 4.])
    tr.observe(tr.mean + innovation)
    np.testing.assert_allclose(tr.mean, np.array([1., -1.]) + .1 * innovation)
    np.testing.assert_allclose(tr.scale, .9 * np.array([2., 3.]) + .09 * innovation ** 2)


def test_nig_gaussian_limit_and_covariance_parameterization():
    assert cr.mixture_precision('nig', 4., 3, 1e5) == pytest.approx(1., abs=1e-4)
    for kind, shape in [('gaussian', 0.), ('student', 4.), ('slash', 4.), ('nig', .5)]:
        tr = cr.Tracker([0., 0.], [2., 3.], kind, shape)
        np.testing.assert_allclose(tr.covariance(), [2., 3.])


def test_block_median_resists_minority_of_arbitrarily_large_blocks():
    good = np.zeros((6, 3))
    outliers = np.ones((2, 3)) * 1e8
    estimate = cr.geometric_median(np.concatenate([good, outliers]))
    assert np.linalg.norm(estimate) < 1


def test_static_and_online_outputs_are_finite_and_reproducible():
    a, summary = cr.static_experiment(repeats=2, groups=16, d=3)
    b, _ = cr.static_experiment(repeats=2, groups=16, d=3)
    np.testing.assert_array_equal(a.normalized_squared_error, b.normalized_squared_error)
    assert len(summary) == 5 * 2 * 8
    online = cr.online_experiment(repeats=1)
    assert len(online) == 384 * 7
    assert np.isfinite(online[['mean_error', 'whitened_error']]).all().all()
    assert np.isfinite(a.normalized_squared_error).all()


def test_slash_precision_is_bounded_and_handles_zero_and_huge_residuals():
    assert cr.mixture_precision('slash', 0., 8, 4.) == pytest.approx(6 / 7)
    assert 0 < cr.mixture_precision('slash', 1e12, 8, 4.) < 1e-9
    assert np.isfinite(cr.log_density(np.zeros(8), np.zeros(8), np.ones(8), 'slash', 4.)[0])
