"""Bounded CPU research: covariance-aware gradient estimators and online mixtures.

Synthetic contextual Bernoulli policy at theta=0: R~Bernoulli(p),
S=H(R-p), E[H]=direction. Hence E[S]=0 and E[RS]=p(1-p)direction.
All methods use identical observations; cross-fitting splits complete groups.
No training, Slurm, saved-study writes, or claims of performance on chess.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special, stats


def binary_factor(k, p, epsilon=1e-6):
    """Exact expected coefficient of success/failure score contrast in GRPO."""
    m = np.arange(1, k)
    fraction = m / k
    sd = np.sqrt(k / (k - 1) * fraction * (1 - fraction))
    return float(np.sum(stats.binom.pmf(m, k, p) * fraction * (1 - fraction) / (sd + epsilon)))


def binary_group_moments(k, p, mean0, mean1, covariance0, covariance1, normalized=True):
    """Exact mean/covariance of a complete iid binary-reward group from class moments.

    No elliptical model for the gated whole-group gradient is needed. Covariances
    are conditional score covariances, not t scatter matrices.
    """
    mean0, mean1 = np.asarray(mean0), np.asarray(mean1)
    mean = np.zeros_like(mean0, dtype=float)
    second = np.zeros((len(mean), len(mean)))
    for count in range(1, k):
        fraction = count / k
        denominator = (k * (np.sqrt(k / (k - 1) * fraction * (1 - fraction)) + 1e-6)
                       if normalized else k - 1)
        weight1, weight0 = (1 - fraction) / denominator, -fraction / denominator
        conditional_mean = count * weight1 * mean1 + (k - count) * weight0 * mean0
        conditional_covariance = (count * weight1 ** 2 * covariance1
                                  + (k - count) * weight0 ** 2 * covariance0)
        probability = stats.binom.pmf(count, k, p)
        mean += probability * conditional_mean
        second += probability * (conditional_covariance + np.outer(conditional_mean, conditional_mean))
    return mean, second - np.outer(mean, mean)


def group_gradients(rewards, scores, normalized=False):
    rewards, scores = np.asarray(rewards), np.asarray(scores)
    if rewards.ndim != 2 or scores.shape[:2] != rewards.shape or scores.ndim != 3:
        raise ValueError('Expected rewards (groups,K) and scores (groups,K,d)')
    k = rewards.shape[1]
    if k < 2:
        raise ValueError('Need at least two responses')
    centered = rewards - rewards.mean(axis=1, keepdims=True)
    covariance = (centered[..., None] * scores).mean(axis=1)
    if normalized:
        return covariance / (rewards.std(axis=1, ddof=1)[:, None] + 1e-6)
    return k / (k - 1) * covariance  # unbiased sample cross-covariance


def score_whitened_covariance(rewards, scores, ridge=0.):
    """Empirical correlation vector. Its norm <= 1 by the Schur complement.

    This whitens policy scores, not gradient noise, and changes the update geometry.
    """
    r = np.asarray(rewards, float)
    s = np.asarray(scores, float)
    r = r - r.mean()
    s = s - s.mean(axis=0)
    cross = (r[:, None] * s).mean(axis=0)
    covariance = s.T @ s / len(r)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    threshold = max(float(eigenvalues.max()) * 1e-12, 1e-30)
    inverse_root = np.zeros_like(eigenvalues)
    valid = eigenvalues > threshold
    inverse_root[valid] = 1 / np.sqrt(eigenvalues[valid] + ridge)
    return eigenvectors @ (inverse_root * (eigenvectors.T @ cross)) / max(r.std(), 1e-30)


def geometric_median(x, iterations=80):
    """Smoothed Weiszfeld; deterministic and bounded work."""
    x = np.asarray(x, float)
    if len(x) == 1:
        return x[0].copy()
    estimate = np.median(x, axis=0)
    floor = max(np.linalg.norm(x.std(axis=0)) * 1e-9, 1e-12)
    for _ in range(iterations):
        weight = 1 / np.maximum(np.linalg.norm(x - estimate, axis=1), floor)
        updated = np.average(x, axis=0, weights=weight)
        if np.linalg.norm(updated - estimate) <= floor:
            return updated
        estimate = updated
    return estimate


def mom(x, blocks=8):
    x = np.asarray(x)
    if len(x) < 2 * blocks:
        return x.mean(axis=0)
    return geometric_median(np.stack([part.mean(axis=0) for part in np.array_split(x, blocks)]))


def location(x, kind='student', nu=4., iterations=50):
    """Exploratory diagonal M-location; fixed threshold, not an unbiased mean."""
    x = np.asarray(x, float)
    estimate = np.median(x, axis=0)
    variance = x.var(axis=0)
    mad = (1.4826 * np.median(np.abs(x - estimate), axis=0)) ** 2
    scale = np.maximum(mad, .05 * variance)
    scale = np.maximum(scale, max(float(variance.mean()) * 1e-6, 1e-12))
    for _ in range(iterations):
        delta = np.sum((x - estimate) ** 2 / scale, axis=1)
        if kind == 'student':
            weight = (nu + x.shape[1]) / (nu + delta)
        elif kind == 'pseudo_huber':
            weight = 1 / np.sqrt(1 + delta / x.shape[1])
        else:
            raise ValueError(kind)
        updated = np.average(x, axis=0, weights=weight)
        if np.linalg.norm(updated - estimate) < 1e-7 * max(1., np.linalg.norm(estimate)):
            return updated
        estimate = updated
    return estimate


def crossfit_contributions(rewards, scores):
    """Score-energy baseline fitted on other groups; no extra observations."""
    folds = np.array_split(np.arange(len(rewards)), 2)
    contributions = np.zeros_like(scores)
    baselines = []
    for test, train in (folds, folds[::-1]):
        train_scores = scores[train].reshape(-1, scores.shape[-1])
        # The metric and baseline use training groups only.
        variance = train_scores.var(axis=0)
        variance = np.maximum(variance, max(float(variance.mean()) * .05, 1e-12))
        energy = np.sum(train_scores ** 2 / variance, axis=1)
        baseline = float(energy @ rewards[train].ravel() / max(energy.sum(), 1e-30))
        contributions[test] = (rewards[test] - baseline)[..., None] * scores[test]
        baselines.append(baseline)
    return contributions.mean(axis=1), baselines


def estimates(rewards, scores, normalized=False):
    g = group_gradients(rewards, scores, normalized)
    result = dict(group_mean=g.mean(0), group_gmom=mom(g),
                  group_student=location(g), group_huber=location(g, 'pseudo_huber'))
    probability = float(rewards.mean())
    flat_r, flat_s = rewards.ravel(), scores.reshape(-1, scores.shape[-1])
    if 0 < probability < 1:
        contrast = location(flat_s[flat_r == 1]) - location(flat_s[flat_r == 0])
        coefficient = (binary_factor(rewards.shape[1], probability) if normalized else
                       len(flat_r) / (len(flat_r) - 1) * probability * (1 - probability))
        result['stratified_student'] = coefficient * contrast
    else:
        result['stratified_student'] = np.zeros(scores.shape[-1])
    control, baselines = crossfit_contributions(rewards, scores)
    multiplier = (binary_factor(rewards.shape[1], probability) / (probability * (1 - probability))
                  if normalized and 0 < probability < 1 else 1.)
    result.update(control_mean=multiplier * control.mean(0),
                  control_gmom=multiplier * mom(control),
                  control_student=multiplier * location(control))
    return result, baselines


SCENARIOS = ('gaussian', 'student3', 'rare_success', 'rare_signal', 'infinite_variance')


def draw_policy(rng, groups, k, d, scenario):
    p = .02 if scenario == 'rare_success' else .5
    direction = np.linspace(.5, 1.5, d)
    direction /= np.linalg.norm(direction)
    scale = np.geomspace(.3, 2., d)
    if scenario in ('student3', 'rare_success', 'infinite_variance'):
        df = 1.5 if scenario == 'infinite_variance' else 3.
        # Common random scale creates multivariate dependence and tail events.
        noise = rng.normal(size=(groups, k, d)) / np.sqrt(rng.chisquare(df, (groups, k, 1)) / df)
        if df > 2:
            noise *= np.sqrt((df - 2) / df)
    else:
        noise = rng.normal(size=(groups, k, d))
    features = direction + noise * scale
    if scenario == 'rare_signal':
        features = rng.binomial(1, .02, (groups, k, 1)) / .02 * direction + noise * scale
    rewards = rng.binomial(1, p, size=(groups, k)).astype(float)
    scores = features * (rewards - p)[..., None]
    return rewards, scores, p, direction


def static_experiment(repeats=64, groups=64, k=8, d=8, seed=1701):
    rows, errors = [], {}
    for scenario_index, scenario in enumerate(SCENARIOS):
        for repeat in range(repeats):
            rng = np.random.default_rng(np.random.SeedSequence([seed, scenario_index, repeat]))
            rewards, scores, p, direction = draw_policy(rng, groups, k, d, scenario)
            for normalized in (False, True):
                target = (binary_factor(k, p) if normalized else p * (1 - p)) * direction
                fitted, baselines = estimates(rewards, scores, normalized)
                for method, estimate in fitted.items():
                    difference = (estimate - target) / np.linalg.norm(target)
                    key = (scenario, 'normalized' if normalized else 'expected_reward', method)
                    errors.setdefault(key, []).append(difference)
                    rows.append(dict(scenario=key[0], target=key[1], method=method, repeat=repeat,
                                     normalized_squared_error=float(difference @ difference),
                                     fitted_baseline=float(np.mean(baselines))))
    summary = []
    for (scenario, target, method), differences in errors.items():
        values = np.asarray(differences)
        loss = np.sum(values ** 2, axis=1)
        bias = values.mean(axis=0)
        summary.append(dict(scenario=scenario, target=target, method=method,
                            mean_error=float(loss.mean()), median_error=float(np.median(loss)),
                            p90_error=float(np.quantile(loss, .9)),
                            squared_bias=float(bias @ bias), repeats=len(loss),
                            finite_variance=scenario != 'infinite_variance'))
    return pd.DataFrame(rows), pd.DataFrame(summary)


def log_truncated_gamma_integral(power, rate):
    """Log integral_0^1 lambda^(power-1) exp(-rate*lambda) dlambda."""
    if rate < power / 2:
        return float(np.log(special.hyp1f1(power, power + 1, -rate)) - np.log(power))
    return float(special.gammaln(power) + np.log(special.gammainc(power, rate)) - power * np.log(rate))


def mixture_precision(kind, delta, d, shape):
    if kind == 'gaussian':
        return 1.
    if kind == 'student':
        return (shape + d) / (shape + delta)
    if kind == 'slash':
        power = (shape + d) / 2
        return float(np.exp(log_truncated_gamma_integral(power + 1, delta / 2)
                            - log_truncated_gamma_integral(power, delta / 2)))
    if kind == 'nig':
        order = -(d + 1) / 2
        z = np.sqrt(shape * (shape + delta))
        return float(np.sqrt(shape / (shape + delta)) * special.kve(order - 1, z) / special.kve(order, z))
    raise ValueError(kind)


def log_density(x, mean, scale, kind, shape):
    delta = float(np.sum((x - mean) ** 2 / scale))
    d = len(x)
    logdet = float(np.log(scale).sum())
    if kind == 'gaussian':
        value = -.5 * (d * np.log(2 * np.pi) + logdet + delta)
    elif kind == 'student':
        value = (special.gammaln((shape + d) / 2) - special.gammaln(shape / 2)
                 - .5 * (d * np.log(shape * np.pi) + logdet)
                 - (shape + d) / 2 * np.log1p(delta / shape))
    elif kind == 'nig':
        order = -(d + 1) / 2
        z = np.sqrt(shape * (shape + delta))
        value = (-.5 * (d * np.log(2 * np.pi) + logdet) + .5 * np.log(shape)
                 - .5 * np.log(2 * np.pi) + shape + np.log(2)
                 + order / 2 * np.log((shape + delta) / shape)
                 + np.log(special.kve(order, z)) - z)
    elif kind == 'slash':
        value = (-.5 * (d * np.log(2 * np.pi) + logdet) + np.log(shape / 2)
                 + log_truncated_gamma_integral((shape + d) / 2, delta / 2))
    else:
        raise ValueError(kind)
    return float(value), delta


class Tracker:
    """One generalized-EM step for diagonal scale, followed by exact model covariance conversion."""
    def __init__(self, mean, covariance, kind='student', shape=4., beta=.9):
        self.mean = np.asarray(mean, float).copy()
        self.kind, self.shape, self.beta = kind, shape, beta
        multiplier = shape / (shape - 2) if kind in ('student', 'slash') else 1.
        self.scale = np.asarray(covariance, float).copy() / multiplier

    def covariance(self):
        multiplier = self.shape / (self.shape - 2) if self.kind in ('student', 'slash') else 1.
        return self.scale * multiplier

    def observe(self, x):
        logp, delta = log_density(x, self.mean, self.scale, self.kind, self.shape)
        q = mixture_precision(self.kind, delta, len(x), self.shape)
        rate = q / (self.beta / (1 - self.beta) + q)
        innovation = x - self.mean
        self.mean += rate * innovation
        self.scale = np.maximum(self.beta * self.scale + self.beta * rate * innovation ** 2, 1e-8)
        return logp, q


def online_experiment(repeats=32, seed=1901):
    rows = []
    for repeat in range(repeats):
        rng = np.random.default_rng(np.random.SeedSequence([seed, repeat]))
        d, n = 8, 384
        covariance = np.geomspace(.25, 4., d)
        means = np.tile(np.ones(d) / np.sqrt(d), (n, 1))
        means[192:] *= -1  # real drift, not an outlier
        noise = rng.normal(size=(n, d))
        noise[128:256] /= np.sqrt(rng.chisquare(3, (128, 1)) / 3)
        noise[128:256] /= np.sqrt(3)
        noise[256:] *= np.sqrt(rng.wald(1., .5, (128, 1)))
        observations = means + noise * np.sqrt(covariance)
        observations[80] += 30 * np.sqrt(covariance)  # isolated corruption
        configs = [('gaussian', 0.), ('student', 3.), ('student', 8.), ('student', 64.), ('slash', 4.), ('nig', .5)]
        trackers = [Tracker(means[0], covariance, kind, shape) for kind, shape in configs]
        # Oracle initialization isolates tracking behavior; identical mean/covariance for every expert.
        logweights = np.full(len(configs), -np.log(len(configs)))
        for t, x in enumerate(observations):
            predictive = np.array([log_density(x, tr.mean, tr.scale, tr.kind, tr.shape)[0] for tr in trackers])
            # Score before current observation updates: no lookahead.
            logweights = .97 * logweights + predictive
            logweights -= special.logsumexp(logweights)
            weights = np.exp(logweights)
            for tr in trackers:
                tr.observe(x)
            estimates_ = [(kind + (f'_{shape:g}' if kind != 'gaussian' else ''), tr.mean, tr.covariance())
                          for (kind, shape), tr in zip(configs, trackers)]
            mixture_mean = sum(w * tr.mean for w, tr in zip(weights, trackers))
            mixture_cov = sum(w * (tr.covariance() + (tr.mean - mixture_mean) ** 2)
                              for w, tr in zip(weights, trackers))
            estimates_.append(('predictive_mixture', mixture_mean, mixture_cov))
            for method, mean, cov in estimates_:
                target_step = means[t] / np.sqrt(covariance)
                rows.append(dict(repeat=repeat, step=t + 1, method=method,
                    regime='gaussian' if t < 128 else 'student3' if t < 256 else 'nig',
                    mean_error=float(np.sum((mean - means[t]) ** 2 / covariance)),
                    whitened_error=float(np.sum((mean / np.sqrt(cov) - target_step) ** 2)),
                    student3_weight=float(weights[1]), nig_weight=float(weights[-1])))
    return pd.DataFrame(rows)


def saved_sketch_experiment(snapshot, repeats=12):
    """Read three saved probes only; no refits of the study and no Ceph writes.

    16 initialization, 48 fitting, 64 independent evaluation batches. Four fixed
    16-coordinate block subspaces per location; repeated partitions are dependent.
    """
    from . import properties as gp
    snapshot = Path(snapshot)
    study = snapshot.parent.parent.parent
    manifest = json.loads((study / 'manifests/main.json').read_text())
    inventory = pd.read_csv(snapshot / 'probe_inventory.csv')
    chosen = gp.choose_probes(inventory)
    chosen = chosen.loc[(chosen.step == 0) | ((chosen.step == 2000) & (chosen.seed == 11))]
    rows, digests = [], {}
    for entry in chosen.itertuples(index=False):
        probe = gp.load_probe(entry, manifest)
        digests.update(probe['digests'])
        for block in gp.representative_blocks(probe['schema']):
            x = probe['x'][:, block['start']:min(block['stop'], block['start'] + 16)].astype(float)
            for repeat in range(repeats):
                order = np.random.default_rng(3701 + repeat).permutation(len(x))
                fit, test = x[order[:64]], x[order[64:128]]
                center = fit[:16].mean(0)
                variance = fit[:16].var(0)
                floor = max(float(variance.mean()) * .01, 1e-30)
                sd = np.sqrt(np.maximum(variance, floor))
                fit, test = (fit - center) / sd, (test - center) / sd
                target = test.mean(0)
                estimators = dict(sample_mean=fit.mean(0))
                for kind, shape in [('gaussian', 0.), ('student', 3.), ('student', 8.), ('slash', 4.), ('nig', .5)]:
                    tracker = Tracker(np.zeros(x.shape[1]), np.ones(x.shape[1]), kind, shape)
                    for observation in fit[16:]:
                        tracker.observe(observation)
                    name = kind + (f'_{shape:g}' if kind != 'gaussian' else '')
                    estimators[name] = tracker.mean.copy()
                gaussian_error = float(np.mean((estimators['gaussian'] - target) ** 2))
                for method, mean in estimators.items():
                    error = float(np.mean((mean - target) ** 2))
                    rows.append(dict(checkpoint=entry.checkpoint, optimizer=entry.optimizer,
                                     block=block['name'], repeat=repeat, method=method,
                                     heldout_error=error, delta_vs_gaussian=error - gaussian_error))
    return pd.DataFrame(rows), digests


def plot_results(summary, online, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    methods = ('group_mean', 'group_gmom', 'group_student', 'stratified_student', 'control_mean', 'control_student')
    for axis, scenario in zip(axes[0], ('rare_success', 'rare_signal')):
        part = summary.loc[(summary.scenario == scenario) & (summary.target == 'expected_reward')].set_index('method')
        axis.bar(np.arange(len(methods)), part.loc[list(methods), 'median_error'], color=plt.cm.tab10(np.arange(len(methods))))
        axis.set_xticks(np.arange(len(methods)), [m.replace('_', '\n') for m in methods], fontsize=7)
        axis.set(title=scenario.replace('_', ' '), ylabel='Median relative squared error', yscale='log')
    selected = ('gaussian', 'student_3', 'nig_0.5', 'predictive_mixture')
    for axis, metric in zip(axes[1], ('mean_error', 'whitened_error')):
        for method in selected:
            part = online.loc[online.method == method].groupby('step')[metric].mean()
            axis.plot(part.index, part, label=method, lw=1)
        for step in (80, 128, 192, 256):
            axis.axvline(step, color='.7', lw=.6)
        axis.set(xlabel='Observation', ylabel=metric.replace('_', ' '), yscale='log')
    axes[1, 1].legend(fontsize=7)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def write_latex_tables(summary, sketch, output):
    scenarios = ('gaussian', 'student3', 'rare_success', 'rare_signal', 'infinite_variance')
    methods = ('group_mean', 'group_student', 'stratified_student', 'control_mean', 'control_student')
    labels = ('Group mean', 'Direct Student', 'Conditional Student', 'Cross-fit baseline + mean', 'Cross-fit baseline + Student')
    part = summary.loc[summary.target == 'expected_reward'].set_index(['method', 'scenario'])
    lines = [r'\begin{center}\small', r'\begin{tabular}{lrrrrr}\toprule',
             r'Method & Gaussian & $t_3$ & Rare success & Rare signal & $t_{1.5}$\\\midrule']
    for method, label in zip(methods, labels):
        values = [part.loc[(method, scenario), 'median_error'] for scenario in scenarios]
        lines.append(label + ' & ' + ' & '.join(f'{v:.3g}' for v in values) + r'\\')
    lines.extend([r'\bottomrule\end{tabular}\end{center}', ''])
    (output / 'static_table.tex').write_text('\n'.join(lines))
    if sketch is not None:
        part = sketch.groupby(['optimizer', 'method']).delta_vs_gaussian.mean()
        lines = [r'\begin{center}\small', r'\begin{tabular}{lrrr}\toprule',
                 r'Method & SFT & AdamW & Muon\\\midrule']
        for method, label in [('sample_mean', 'Sample mean'), ('gaussian', 'Gaussian'),
                              ('student_3', 'Student 3'), ('student_8', 'Student 8'),
                              ('slash_4', 'Slash 4'), ('nig_0.5', 'NIG 0.5')]:
            lines.append(label + ' & ' + ' & '.join(f'{part.loc[(optimizer, method)]:+.3g}'
                                                   for optimizer in ('shared', 'adamw', 'muon')) + r'\\')
        lines.extend([r'\bottomrule\end{tabular}\end{center}',
                      r'Entries are mean held-out error differences versus Gaussian filtering; negative favors the candidate.', ''])
        (output / 'sketch_table.tex').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=64)
    parser.add_argument('--snapshot', type=Path)
    args = parser.parse_args()
    if not 2 <= args.repeats <= 128:
        parser.error('Use 2..128 bounded repeats')
    args.output.mkdir(parents=True, exist_ok=True)
    rows, summary = static_experiment(args.repeats)
    online = online_experiment(max(4, args.repeats // 2))
    rows.to_csv(args.output / 'static_replicates.csv', index=False)
    summary.to_csv(args.output / 'static_summary.csv', index=False)
    online.to_csv(args.output / 'online_replicates.csv', index=False)
    online.groupby(['regime', 'method'])[['mean_error', 'whitened_error']].mean().to_csv(args.output / 'online_summary.csv')
    plot_results(summary, online, args.output / 'comparison.png')
    metadata = dict(seed=1701, online_seed=1901, repeats=args.repeats, groups=64, group_size=8, dimensions=8,
                    online_initialization='oracle common mean and covariance; isolates tracking',
                    synthetic_only=True, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    sketch = None
    if args.snapshot:
        sketch, digests = saved_sketch_experiment(args.snapshot)
        sketch.to_csv(args.output / 'saved_sketch_replicates.csv', index=False)
        sketch.groupby(['optimizer', 'method'])[['heldout_error', 'delta_vs_gaussian']].mean().to_csv(
            args.output / 'saved_sketch_summary.csv')
        metadata.update(synthetic_only=False, snapshot=str(args.snapshot), saved_probe_sha256=digests,
                        sketch_repeated_partitions=12, sketch_dimensions_per_block=16)
    write_latex_tables(summary, sketch, args.output)
    (args.output / 'provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(summary.loc[summary.target == 'expected_reward', ['scenario', 'method', 'median_error']].to_string(index=False))


if __name__ == '__main__':
    main()
