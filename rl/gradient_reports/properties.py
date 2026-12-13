"""Frozen GRPO estimator analysis. No optimizer steps or GPU/Slurm operations."""
import hashlib
import io
import inspect
import json
from pathlib import Path
import time
import warnings
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

from gradient_study.analyze import (covariance_summary, distribution_statistics,
                                   gaussian_envelope, summarize_array)
from .style import COLORS, LABELS, empty, pair

FAMILIES = ("Gaussian", "Laplace", "Student-t", "Generalized normal", "Skew normal")
DISTRIBUTIONS = dict(zip(FAMILIES, (stats.norm, stats.laplace, stats.t, stats.gennorm, stats.skewnorm)))
FAMILY_COLORS = (".25", "#EE6677", "#4477AA", "#CC9900", "#AA3377")
SUFFIXES = ("q_proj.weight", "v_proj.weight", "up_proj.weight", "down_proj.weight")


def tex(value):
    return str(value).replace("_", r"\_").replace("%", r"\%")


def weight_checkpoint(path):
    path = Path(path)
    return (path / "config.json").exists() and any((path / name).exists() for name in
        ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json"))


def inventory(root, probe_manifests):
    root = Path(root)
    main = json.loads((root / "manifests/main.json").read_text())
    checkpoints = []
    for trial in main["trials"]:
        for step in range(100, trial["steps"]+1, 100):
            path = Path(trial["output"]) / f"checkpoints/global_step_{step}/actor/huggingface"
            checkpoints.append(dict(optimizer=trial["optimizer"], seed=trial["seed"], step=step,
                                    available=weight_checkpoint(path), model=str(path),
                                    planned_probe=step in (500, 2000)))
    probes = []
    for manifest_path in map(Path, probe_manifests):
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text())
        if manifest["source_sha256"] != main["source_sha256"] or manifest["data_sha256"] != main["data_sha256"]:
            raise ValueError("Probe manifest source/data do not match the main study")
        for trial in manifest["trials"]:
            result_path = Path(trial["output"]) / "result.json"
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            seed = next((r["seed"] for r in main["trials"] if trial["id"].startswith(r["id"]+"_step")), 0)
            attempt = Path(trial["output"]) / "diagnostics" / result.get("attempt", "missing")
            complete = bool(result.get("completed")) and (attempt / "schema.json").is_file()
            probes.append(dict(checkpoint=trial["id"], optimizer="shared" if trial["source_step"] == 0 else trial["optimizer"],
                seed=seed, step=trial["source_step"], batches=trial["steps"], model=str(trial["model"]),
                checkpoint_available=weight_checkpoint(trial["model"]), completed=complete,
                attempt_directory=str(attempt) if complete else None, manifest=str(manifest_path)))
    return main, pd.DataFrame(checkpoints), pd.DataFrame(probes)


def choose_probes(probes):
    """Prefer the largest completed probe; never concatenate different attempts/budgets."""
    if probes.empty:
        return probes.copy()
    return probes.loc[probes.completed].sort_values("batches").drop_duplicates("checkpoint", keep="last")


def representative_blocks(schema):
    return [next(b for b in schema["blocks"] if b["name"].endswith(suffix)) for suffix in SUFFIXES
            if any(b["name"].endswith(suffix) for b in schema["blocks"])] or schema["blocks"][:4]


def load_probe(entry, main):
    """Read exactly the completed attempt, validating schema/model and unique batch IDs."""
    directory = Path(entry.attempt_directory)
    schema = json.loads((directory / "schema.json").read_text())
    provenance = schema.get("provenance", {})
    if schema["mode"] != "probe" or provenance.get("source_sha256") != main["source_sha256"]:
        raise ValueError("Distribution analysis requires frozen probes from the matching training source")
    if provenance.get("trial") != entry.checkpoint or Path(provenance.get("model", "")).resolve() != Path(entry.model).resolve():
        raise ValueError("Probe model/trial provenance mismatch")
    rows, vectors, components, digests = {}, {}, {}, {}
    deadline = time.monotonic()+120
    for path in sorted(directory.glob("samples_*.npz")):
        if time.monotonic() > deadline:
            raise TimeoutError("Probe loading exceeded 120 seconds")
        raw = path.read_bytes()
        digests[str(path)] = hashlib.sha256(raw).hexdigest()
        with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
            coordinates = saved["coordinates"]
            component_arrays = {key: saved[key] for key in ("reward_coordinates", "kl_coordinates") if key in saved}
            for i, encoded in enumerate(saved["records"]):
                row = json.loads(str(encoded)); step = row["step"]
                if step in rows:
                    raise ValueError("Duplicate frozen batch IDs: refusing to merge independent samples")
                rows[step], vectors[step] = row, coordinates[i].copy()
                for key, matrix in component_arrays.items():
                    components.setdefault(key, {})[step] = matrix[i].copy()
    if set(rows) != set(range(1, entry.batches+1)):
        raise ValueError("Frozen probe incomplete or missing batch IDs")
    x = np.stack([vectors[s] for s in sorted(rows)])
    if not np.isfinite(x).all():
        raise ValueError("Non-finite frozen coordinates")
    noise_path = directory / "noise_summary.json"
    noise = json.loads(noise_path.read_text()) if noise_path.exists() else {}
    if noise and noise.get("batches") != len(x):
        raise ValueError("Full-gradient moments do not cover all frozen samples")
    return dict(entry=entry, schema=schema, x=x, records=[rows[s] for s in sorted(rows)],
                components=components, noise=noise, digests=digests)


def series_from_probe(probe):
    """Prespecified coordinates and fixed Rademacher projections of the recorded sketch."""
    series = []
    for i, block in enumerate(representative_blocks(probe["schema"])):
        x = probe["x"][:, block["start"]:block["stop"]].astype(float)
        name = block["name"]
        series.append((name, f"coordinate {block['indices'][0]}", x[:, 0]))
        rng = np.random.default_rng(1701+i)
        direction = rng.choice([-1., 1.], size=x.shape[1])/np.sqrt(x.shape[1])
        series.append((name, "fixed sketch projection", x @ direction))
    return series


def fit_family(family, values):
    """Fit continuous nonzero samples. Numerical shapes are bounded and disclosed."""
    x = np.asarray(values, float)
    if len(x) < 8 or not np.isfinite(x).all() or np.std(x) == 0:
        raise ValueError("Need eight nonconstant finite nonzero observations")
    if family in ("Gaussian", "Laplace"):
        params = DISTRIBUTIONS[family].fit(x)
        return tuple(map(float, params)), True, False
    distribution = DISTRIBUTIONS[family]
    # Location/scale operate on train-standardized data. Bounds prevent degenerate fits.
    bound = max(20., float(np.abs(x).max())+2)
    if family == "Student-t":
        bounds = [(np.log(.5), np.log(200.)), (-bound, bound), (np.log(1e-5), np.log(100.))]
        starts = [np.array([np.log(df), np.median(x), np.log(max(x.std(), .01))]) for df in (3., 30.)]
        transform = lambda p: (np.exp(p[0]), p[1], np.exp(p[2]))
    elif family == "Generalized normal":
        bounds = [(np.log(.3), np.log(10.)), (-bound, bound), (np.log(1e-5), np.log(100.))]
        starts = [np.array([np.log(beta), np.median(x), np.log(max(x.std(), .01))]) for beta in (1., 2.)]
        transform = lambda p: (np.exp(p[0]), p[1], np.exp(p[2]))
    else:
        bounds = [(-20., 20.), (-bound, bound), (np.log(1e-5), np.log(100.))]
        starts = [np.array([shape, np.mean(x), np.log(max(x.std(), .01))]) for shape in (-3., 0., 3.)]
        transform = lambda p: (p[0], p[1], np.exp(p[2]))
    def loss(p):
        with np.errstate(all="ignore"):
            value = -np.sum(distribution.logpdf(x, *transform(p)))
        return float(value) if np.isfinite(value) else 1e100
    results = [optimize.minimize(loss, start, method="L-BFGS-B", bounds=bounds,
                                options=dict(maxiter=250, ftol=1e-9)) for start in starts]
    candidates = [r for r in results if r.success and np.isfinite(r.fun) and r.fun < 1e99]
    best = min(candidates or results, key=lambda r: r.fun)
    boundary = any(abs(v-lo)<1e-3 or abs(v-hi)<1e-3 for v, (lo, hi) in zip(best.x, bounds))
    return tuple(map(float, transform(best.x))), bool(best.success), boundary


def fit_hurdle(family, values):
    x = np.asarray(values, float)
    nonzero = x[x != 0]
    if len(nonzero) < 8 or np.std(nonzero) == 0:
        raise ValueError("Insufficient varying nonzero samples for continuous model")
    center, scale = float(nonzero.mean()), float(nonzero.std(ddof=0))
    params, converged, boundary = fit_family(family, (nonzero-center)/scale)
    return dict(params=params, center=center, scale=scale, p_zero=(np.sum(x == 0)+.5)/(len(x)+1),
                p_zero_mle=float(np.mean(x == 0)), converged=converged, boundary=boundary)


def hurdle_logpdf(family, model, values, *, mle_mass=False):
    x = np.asarray(values, float)
    p = model["p_zero_mle"] if mle_mass else model["p_zero"]
    result = np.empty(len(x))
    zero = x == 0
    result[zero] = np.log(p) if p > 0 else -np.inf
    result[~zero] = np.log1p(-p) + DISTRIBUTIONS[family].logpdf(
        (x[~zero]-model["center"])/model["scale"], *model["params"]) - np.log(model["scale"])
    return result


def compare_families(values, *, folds=3, seed=1701):
    """Every batch held out once. Score differences compare identical held-out observations."""
    x = np.asarray(values, float)
    if len(x) < 32 or not np.isfinite(x).all():
        return pd.DataFrame(), {}
    splits = np.array_split(np.random.default_rng(seed).permutation(len(x)), folds)
    scores, models, rows = {}, {}, []
    for family in FAMILIES:
        score = np.full(len(x), np.nan)
        try:
            success = True
            boundary = False
            for test in splits:
                train = np.setdiff1d(np.arange(len(x)), test)
                model = fit_hurdle(family, x[train])
                success &= model["converged"]
                boundary |= model["boundary"]
                score[test] = hurdle_logpdf(family, model, x[test])
            model = fit_hurdle(family, x)
            success &= model["converged"]
            if not success or not np.isfinite(score).all():
                continue
            k = (2 if family in ("Gaussian", "Laplace") else 3) + int(np.any(x == 0))
            bic = k*np.log(len(x))-2*np.sum(hurdle_logpdf(family, model, x, mle_mass=True))
            scores[family], models[family] = score, model
            rows.append(dict(family=family, cv_log_score=float(score.mean()), bic=float(bic),
                             p_zero=model["p_zero_mle"], shape=model["params"][0] if k-int(np.any(x == 0)) == 3 else np.nan,
                             boundary_fit=boundary or model["boundary"], fitted_parameters=json.dumps(model)))
        except (ValueError, FloatingPointError, RuntimeError):
            continue
    for row in rows:
        if "Gaussian" in scores:
            difference = scores[row["family"]]-scores["Gaussian"]
            row.update(delta_vs_gaussian=float(difference.mean()), paired_score_se=float(difference.std(ddof=1)/np.sqrt(len(x))))
    table = pd.DataFrame(rows)
    if len(table):
        table = table.sort_values("cv_log_score", ascending=False).reset_index(drop=True)
        table["winner"] = table.index == 0
    return table, models


def coordinate_statistics(probe):
    x, schema = probe["x"], probe["schema"]
    properties = distribution_statistics(x)
    table = pd.DataFrame(properties)
    table["zero_fraction"] = (x == 0).mean(axis=0)
    table["mean"] = x.mean(axis=0)
    table["sd"] = x.std(axis=0, ddof=1)
    table["block"], table["parameter_index"] = "", -1
    for block in schema["blocks"]:
        ix = np.arange(block["start"], block["stop"])
        table.loc[ix, "block"] = block["name"]
        table.loc[ix, "parameter_index"] = block["indices"]
    return table


@lru_cache(maxsize=32)
def gaussian_tail_reference(n):
    """Pointwise Monte Carlo reference ranges, not a global tail-classification test."""
    x = np.random.default_rng(1701).normal(size=(n, 2000))
    deviations = np.abs(x-np.median(x, axis=0))
    q50, q95 = np.quantile(deviations, [.5, .95], axis=0)
    measures = dict(excess_kurtosis=stats.kurtosis(x, axis=0, fisher=True, bias=False), q95_q50=q95/q50)
    return {key: tuple(np.quantile(measures[key], [.025, .975])) for key in ("excess_kurtosis", "q95_q50")}


def analyze_probe(probe):
    coordinates = coordinate_statistics(probe)
    covariances = []
    for block in probe["schema"]["blocks"]:
        covariance = covariance_summary(probe["x"][:, block["start"]:block["stop"]])
        covariances.append(dict(block=block["name"], **covariance))
    fits, models, conditional = [], {}, []
    for i, (block, label, values) in enumerate(series_from_probe(probe)):
        nonzero = values[values != 0]
        row = dict(block=block, series=label, samples=len(values), nonzero_samples=len(nonzero),
                   zero_fraction=float(np.mean(values == 0)))
        row.update({key: np.nan for key in ("skewness", "excess_kurtosis", "q95_q50", "q99_q50",
                                             "sd_over_mad", "outlier_rate_3mad")})
        row['tail_indication'] = 'constant or insufficient nonzero variation'
        if len(nonzero) >= 8 and np.std(nonzero) > 0:
            measures = distribution_statistics(nonzero[:, None])
            row.update({key: float(measures[key][0]) for key in
                   ("skewness", "excess_kurtosis", "q95_q50", "q99_q50", "sd_over_mad", "outlier_rate_3mad")})
            reference = gaussian_tail_reference(len(nonzero))
            row["tail_indication"] = "mixed or inconclusive"
            if len(nonzero) < 64:
                row["tail_indication"] = "too few nonzero samples"
            elif all(row[key] > reference[key][1] for key in reference):
                row["tail_indication"] = "heavier than Gaussian over observed range"
            elif all(row[key] < reference[key][0] for key in reference):
                row["tail_indication"] = "lighter than Gaussian over observed range"
        conditional.append(row)
        table, fitted = compare_families(values, seed=1701)
        if len(table):
            table["block"], table["series"] = block, label
            fits.append(table)
            models[i] = fitted
    reconstruction = [r.get("component_reconstruction_relative_error") for r in probe["records"]]
    reconstruction = [v for v in reconstruction if v is not None]
    component_rows = []
    for name, samples in probe["components"].items():
        matrix = np.stack([samples[s] for s in sorted(samples)])
        if len(matrix) >= 8:
            measures = distribution_statistics(matrix)
            centered = matrix.astype(float)-matrix.mean(axis=0, dtype=float)
            trace = float(np.sum(centered**2)/(len(matrix)-1))
            component_rows.append(dict(component=name, batches=len(matrix), zero_fraction=float((matrix == 0).mean()),
                sketch_covariance_trace=trace, sketch_mean_norm=float(np.linalg.norm(matrix.mean(axis=0))),
                **{key+"_median": summarize_array(measures[key])["median"] for key in
                   ("excess_kurtosis", "skewness", "q95_q50", "sd_over_mad")}))
    return dict(coordinates=coordinates, covariance=pd.DataFrame(covariances),
                fits=pd.concat(fits, ignore_index=True) if fits else pd.DataFrame(), models=models,
                conditional=pd.DataFrame(conditional), components=pd.DataFrame(component_rows),
                reconstruction_max=max(reconstruction) if reconstruction else None)


def cached_analysis(probe, directory):
    """Reuse only analyses with identical inputs and reporting source; no pickle loading."""
    scientific_source = ''.join(inspect.getsource(function) for function in (
        representative_blocks, series_from_probe, fit_family, fit_hurdle, hurdle_logpdf,
        compare_families, coordinate_statistics, gaussian_tail_reference.__wrapped__, analyze_probe))
    scientific_source += Path(inspect.getfile(distribution_statistics)).read_text()
    key = hashlib.sha256(json.dumps(dict(source=hashlib.sha256(scientific_source.encode()).hexdigest(),
        families=FAMILIES, blocks=SUFFIXES, schema=probe['schema'], samples=probe['digests'],
        noise=probe['noise']), sort_keys=True).encode()).hexdigest()
    path = Path(directory)/key
    names = ('coordinates', 'covariance', 'fits', 'conditional', 'components')
    if (path/'complete.json').exists():
        metadata = json.loads((path/'complete.json').read_text())
        result = {}
        for name in names:
            try:
                result[name] = pd.read_csv(path/(name+'.csv'))
            except pd.errors.EmptyDataError:
                result[name] = pd.DataFrame()
        if len(result['covariance']):
            result['covariance']['eigenvalues'] = result['covariance'].eigenvalues.map(json.loads)
        result.update(models={int(k): v for k,v in metadata['models'].items()},
                      reconstruction_max=metadata['reconstruction_max'])
        return result
    result = analyze_probe(probe)
    path.mkdir(parents=True, exist_ok=True)
    for name in names:
        result[name].to_csv(path/(name+'.csv'), index=False)
    metadata = dict(models=result['models'], reconstruction_max=result['reconstruction_max'])
    (path/'complete.tmp').write_text(json.dumps(metadata)+'\n')
    (path/'complete.tmp').replace(path/'complete.json')
    return result


def concise_tables(summary, fits, conditional):
    rows = []
    for (method, step), group in summary.groupby(['optimizer', 'step']):
        part = fits.loc[fits.optimizer.eq(method) & fits.step.eq(step)] if len(fits) else fits
        winners = part.loc[part.winner] if len(part) else part
        tails = conditional.loc[conditional.optimizer.eq(method) & conditional.step.eq(step)]
        counts = winners.family.value_counts() if len(winners) else pd.Series(dtype=int)
        label = 'SFT' if method == 'shared' else LABELS[method]
        rows.append(dict(model=label, step=step, checkpoints=len(group),
            noise_signal=group.noise_to_signal.mean() if 'noise_to_signal' in group else np.nan,
            kurtosis=group.excess_kurtosis_median.mean(), q95_q50=group.q95_q50_median.mean(),
            zero_fraction=group.mean_zero_fraction.mean(),
            gaussian_rejection=group.shapiro_bh_q05_fraction.mean(),
            heavier=int(tails.tail_indication.eq('heavier than Gaussian over observed range').sum()),
            lighter=int(tails.tail_indication.eq('lighter than Gaussian over observed range').sum()),
            series=len(tails), best_fit=', '.join(f'{family}: {count}' for family,count in counts.items())))
    table = pd.DataFrame(rows)
    order = {'SFT':0, 'AdamW':1, 'Muon':2}
    if len(table):
        table = table.assign(_order=table.model.map(order)).sort_values(['_order', 'step']).drop(columns='_order')
    return table


def observations(summary, fits, conditional):
    rows = []
    if summary.empty:
        return pd.DataFrame([dict(observation='Frozen probes pending', evidence='No stationary distribution conclusion available.')])
    def group(method, step):
        return summary.loc[summary.optimizer.eq(method) & summary.step.eq(step)]
    early = [group(method,500) for method in ('adamw','muon')]
    late = [group(method,2000) for method in ('adamw','muon')]
    if all(len(g) for g in early):
        near_gaussian = all(abs(g.excess_kurtosis_median.mean()) < .5 and abs(g.q95_q50_median.mean()-2.91) < .3 for g in early)
        rows.append(dict(observation='Update 500: close to Gaussian' if near_gaussian else 'Update 500: coordinate shape',
            evidence=f'Mean coordinate-median excess kurtosis: AdamW {early[0].excess_kurtosis_median.mean():.2f}, '
                     f'Muon {early[1].excess_kurtosis_median.mean():.2f}; Q95/Q50 '
                     f'{early[0].q95_q50_median.mean():.2f} and {early[1].q95_q50_median.mean():.2f} (Gaussian: 2.91).'))
    if all(len(g) for g in late):
        muon_larger = (late[1].excess_kurtosis_median.mean() > late[0].excess_kurtosis_median.mean()
                       and late[1].q95_q50_median.mean() > late[0].q95_q50_median.mean())
        rows.append(dict(observation='Update 2,000: larger tail metrics for Muon' if muon_larger else 'Update 2,000: coordinate shape',
            evidence=f'Mean coordinate-median excess kurtosis: AdamW {late[0].excess_kurtosis_median.mean():.2f}, '
                     f'Muon {late[1].excess_kurtosis_median.mean():.2f}; Q95/Q50 '
                     f'{late[0].q95_q50_median.mean():.2f} and {late[1].q95_q50_median.mean():.2f}.'))
    if len(fits):
        winners = fits.loc[fits.winner]
        clear = winners.delta_vs_gaussian.gt(2*winners.paired_score_se)
        rows.append(dict(observation='No decisive universal best fit',
            evidence=f'Only {int(clear.sum())}/{len(winners)} best fits exceed Gaussian by more than two paired score SEs; '
                     'candidate wins alone are weak evidence (descriptive comparison).'))
    heavy = conditional.tail_indication.eq('heavier than Gaussian over observed range').sum()
    light = conditional.tail_indication.eq('lighter than Gaussian over observed range').sum()
    rows.append(dict(observation='Heavy/light flags are sparse',
        evidence=f'{heavy}/{len(conditional)} series flagged heavier than Gaussian; {light} lighter; '
                 f'{len(conditional)-heavy-light} mixed or insufficient. No asymptotic-tail conclusion.'))
    rows.append(dict(observation='Exact zeros are rare' if summary.mean_zero_fraction.max() < .001 else 'Zero mass varies by checkpoint',
        evidence=f'Checkpoint-average zero fractions: {summary.mean_zero_fraction.min():.4%} '
                 f'to {summary.mean_zero_fraction.max():.4%}; '
                 f'full zero-gradient batch fraction at most {summary.full_zero_gradient_fraction.max():.2%}.'))
    return pd.DataFrame(rows)


def representative_probes(analyses):
    wanted = [('shared', 0), ('adamw', 500), ('adamw', 2000), ('muon', 500), ('muon', 2000)]
    selected = []
    for method, step in wanted:
        match = next(((p,a) for p,a in analyses.values() if p['entry'].optimizer == method and p['entry'].step == step
                      and (method == 'shared' or p['entry'].seed == 11)), None)
        if match:
            selected.append(match)
    return selected


def predictive_score_summary(fits):
    """Describe paired score gaps; dependent series do not supply independent SEs."""
    return fits.groupby(['optimizer', 'step', 'family']).agg(
        mean_delta=('delta_vs_gaussian', 'mean'),
        min_delta=('delta_vs_gaussian', 'min'),
        max_delta=('delta_vs_gaussian', 'max'),
        series_scored=('delta_vs_gaussian', 'count'),
    ).reset_index()


def plot_predictive_scores(fits):
    summary = predictive_score_summary(fits)
    groups = [('shared', 0, 'SFT')] + [
        (method, step, LABELS[method]) for step in (1, 500, 2000)
        for method in ('adamw', 'muon')
        if ((summary.step == step) & (summary.optimizer == method)).any()]
    fig, axis = plt.subplots(figsize=(7.14, 3.4))
    fig.subplots_adjust(left=.12, right=.985, bottom=.24, top=.77)
    for i, (family, color) in enumerate(zip(FAMILIES, FAMILY_COLORS)):
        values = []
        for method, step, _ in groups:
            part = summary.loc[summary.optimizer.eq(method) & summary.step.eq(step)
                               & summary.family.eq(family), 'mean_delta']
            values.append(part.iloc[0] if len(part) else np.nan)
        axis.plot(np.arange(len(groups)) + (i-2)*.12, values, 'o',
                  color=color, label=family, markersize=4)
    axis.axhline(0, color='.4', lw=.7)
    axis.set_xticks(np.arange(len(groups)),
                    [label + f'\nStep {step}' for _, step, label in groups])
    axis.set_ylabel('Mean held-out score gain\nvs. Gaussian (nats/observation)')
    axis.legend(loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=3, fontsize=7)
    return fig


def plot_fit_winners(fits):
    steps = [step for step in (1, 500, 2000) if fits.step.eq(step).any()]
    groups = [(0, ('shared',), ('SFT',))] + [
        (step, ('adamw', 'muon'), ('AdamW', 'Muon')) for step in steps]
    fig, axes = plt.subplots(1, len(groups), figsize=(7.14, 3.3), sharey=True, squeeze=False,
                             gridspec_kw={'width_ratios': [1] + [2]*len(steps)})
    axes = axes[0]
    fig.subplots_adjust(left=.09, right=.985, bottom=.19, top=.78, wspace=.3)
    for axis, (step, methods, labels) in zip(axes, groups):
        positions = np.arange(len(methods))
        bottom = np.zeros(len(methods))
        for family, color in zip(FAMILIES, FAMILY_COLORS):
            values = []
            for method in methods:
                group = fits.loc[fits.step.eq(step) & fits.optimizer.eq(method) & fits.winner]
                values.append(100*group.family.eq(family).mean() if len(group) else 0)
            axis.bar(positions, values, bottom=bottom, color=color, label=family, width=.5)
            bottom += values
        axis.set_xticks(positions, labels)
        axis.set(xlim=(-.6, len(methods)-.4), title=f'Checkpoint {step}', ylim=(0,100))
    axes[0].set_ylabel(r'Series won (\%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, fontsize=7, bbox_to_anchor=(.53,1.09))
    return fig


def plot_representative_qq(analyses, series_index):
    fig, axes = plt.subplots(2,3,figsize=(7.14,4.5))
    fig.subplots_adjust(left=.09,right=.99,bottom=.13,top=.86,wspace=.45,hspace=.6)
    chosen = representative_probes(analyses)
    for axis,(probe,result) in zip(axes.flat,chosen):
        block,label,values = series_from_probe(probe)[series_index]
        theoretical,low,high = gaussian_envelope(len(values))
        sd = values.std(ddof=1)
        if sd > 0:
            axis.fill_between(theoretical,low,high,color='.8',alpha=.6,lw=0)
            axis.plot(theoretical,theoretical,color='.3',lw=.7)
            axis.scatter(theoretical,np.sort((values-values.mean())/sd),s=4,color=COLORS.get(probe['entry'].optimizer,'.3'))
        else:
            empty(axis,'Constant coordinate')
        entry=probe['entry']
        title='Shared SFT' if entry.optimizer=='shared' else LABELS[entry.optimizer]+f', step {entry.step}'
        axis.set(title=title,xlabel='Normal quantile',ylabel='Standardized gradient')
        axis.xaxis.label.set_fontsize(7);axis.yaxis.label.set_fontsize(7);axis.title.set_fontsize(8)
        axis.tick_params(labelsize=6)
    for axis in list(axes.flat)[len(chosen):]:
        axis.set_visible(False)
    if chosen:
        block,label,_=series_from_probe(chosen[0][0])[series_index]
        fig.suptitle(tex(block.split('.')[-2])+' '+label+'; seed 11; fixed selection',fontsize=9)
    return fig


def plot_final_fit_and_tail(analyses,series_index=0):
    fig,axes=plt.subplots(2,2,figsize=(7.14,4.7))
    fig.subplots_adjust(left=.1,right=.99,bottom=.12,top=.8,wspace=.38,hspace=.55)
    for col,method in enumerate(('adamw','muon')):
        match=next(((p,a) for p,a in analyses.values() if p['entry'].optimizer==method and p['entry'].step==2000
                    and p['entry'].seed==11),None)
        if match is None:
            continue
        probe,result=match;block,label,values=series_from_probe(probe)[series_index]
        nz=values[values!=0]
        models=result['models'].get(series_index,{})
        if not models or len(nz)<8 or nz.std()==0:
            for axis in axes[:,col]:empty(axis,'Insufficient variation')
            continue
        z=(nz-nz.mean())/nz.std();grid=np.linspace(min(-4.,z.min()),max(4.,z.max()),300)
        axes[0,col].hist(z,bins=16,density=True,histtype='step',color=COLORS[method],lw=1)
        for family,color in zip(FAMILIES,FAMILY_COLORS):
            if family in models:
                axes[0,col].plot(grid,DISTRIBUTIONS[family].pdf(grid,*models[family]['params']),color=color,lw=.8,label=family)
        axes[0,col].set(title=LABELS[method]+', step 2,000, seed 11',xlabel='Standardized nonzero gradient',ylabel='Density')
        deviation=np.abs(nz-np.median(nz));mad=np.median(deviation)
        if mad>0:
            x=np.sort(deviation/(1.4826022185*mad));survival=(len(x)-np.arange(len(x)))/len(x)
            axes[1,col].step(x,survival,where='post',color=COLORS[method])
            grid=np.linspace(0,max(4.,x.max()),200)
            axes[1,col].plot(grid,2*stats.norm.sf(grid),color='.3',ls='--',lw=.8)
            axes[1,col].set(yscale='log',ylim=(.5/len(x),1))
        axes[1,col].set(xlabel='Absolute robust deviation',ylabel='Tail probability')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,fontsize=7)
    return fig


def plot_covariance_comparison(analyses):
    fig,axes=pair(height=3.4,sharey=True)
    for axis,method in zip(axes,('adamw','muon')):
        for step,style in ((500,'--'),(2000,'-')):
            spectra=[]
            for probe,result in analyses.values():
                if probe['entry'].optimizer!=method or probe['entry'].step!=step:continue
                name=representative_blocks(probe['schema'])[0]['name']
                eigen=np.asarray(result['covariance'].set_index('block').loc[name,'eigenvalues'])
                if eigen.sum()>0:spectra.append(eigen/eigen.sum())
            if len(spectra)==4:
                y=np.stack(spectra);x=np.arange(1,y.shape[1]+1)
                axis.plot(x,y.mean(0),color=COLORS[method],ls=style,label=f'Step {step}')
                axis.fill_between(x,y.min(0),y.max(0),color=COLORS[method],alpha=.10)
        axis.set(title=LABELS[method],xlabel='Eigenvalue rank',ylabel='Fraction of sketch variance',yscale='log')
        axis.legend(fontsize=7)
    return fig


def probe_summary(probe, analysis):
    entry, coordinates = probe["entry"], analysis["coordinates"]
    row = dict(checkpoint=entry.checkpoint, optimizer=entry.optimizer, seed=entry.seed, step=entry.step,
               batches=len(probe["x"]), constant_fraction=float(coordinates.constant.mean()),
               zero_mad_fraction=float(coordinates.zero_mad.mean()), mean_zero_fraction=float(coordinates.zero_fraction.mean()),
               full_zero_gradient_fraction=float(np.mean([r.get("gradient_norm") == 0 for r in probe["records"]])),
               shapiro_bh_q05_fraction=float((coordinates.shapiro_q.dropna() < .05).mean())
                   if coordinates.shapiro_q.notna().any() else np.nan,
               component_reconstruction_max=analysis["reconstruction_max"])
    row.update(probe["noise"])
    for key in ("skewness", "excess_kurtosis", "q95_q50", "q99_q50", "sd_over_mad", "outlier_rate_3mad"):
        row[key+"_median"] = summarize_array(coordinates[key])["median"]
    for key in ("reward_mean", "mixed_group_fraction", "generated_tokens"):
        values = [r.get("metadata", {}).get(key) for r in probe["records"]]
        values = [v for v in values if v is not None]
        row[key+"_mean"] = float(np.mean(values)) if values else np.nan
    return row


def training_coordinates(main, *, deadline_seconds=120):
    rows, digests = [], {}
    deadline = time.monotonic()+deadline_seconds
    for trial in main["trials"]:
        directory = Path(trial["output"]) / "diagnostics"
        latest = {}
        if not directory.exists():
            continue
        for attempt in sorted(directory.iterdir()):
            if attempt.is_symlink() or not attempt.is_dir() or not (attempt / "schema.json").exists():
                continue
            schema = json.loads((attempt / "schema.json").read_text())
            if schema["mode"] != "train" or schema["provenance"]["source_sha256"] != main["source_sha256"]:
                raise ValueError("Unexpected training gradient provenance")
            blocks = representative_blocks(schema)
            for path in sorted(attempt.glob("samples_*.npz")):
                if time.monotonic() > deadline:
                    raise TimeoutError("Training-coordinate loading exceeded 120 seconds")
                raw = path.read_bytes(); digests[str(path)] = hashlib.sha256(raw).hexdigest()
                with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
                    vectors = saved["coordinates"]
                    for i, encoded in enumerate(saved["records"]):
                        record = json.loads(str(encoded))
                        latest[record["step"]] = [dict(optimizer=trial["optimizer"], seed=trial["seed"],
                            step=record["step"], block=block["name"], parameter_index=block["indices"][0],
                            value=float(vectors[i, block["start"]])) for block in blocks]
        rows.extend(row for batch in latest.values() for row in batch)
    return pd.DataFrame(rows), digests


def plot_training_coordinates(frame):
    names = frame.block.unique()[:4]
    fig, axes = plt.subplots(len(names), 2, figsize=(7.14, 1.55*len(names)+.6), sharex=True, sharey='row', squeeze=False)
    fig.subplots_adjust(left=.12, right=.985, bottom=.09, top=.91, wspace=.35, hspace=.50)
    for row, name in enumerate(names):
        for col, method in enumerate(("adamw", "muon")):
            axis = axes[row, col]
            group = frame.loc[frame.block.eq(name) & frame.optimizer.eq(method)]
            for seed, values in group.groupby("seed"):
                values = values.sort_values("step")
                axis.plot(values.step, values.value, color=COLORS[method], alpha=.22, lw=.4)
            axis.axvline(500, color=".4", ls="--", lw=.6)
            axis.set(xlim=(0, 2000), ylabel="Raw gradient coordinate", xlabel="GRPO updates" if row == len(names)-1 else "")
            axis.yaxis.label.set_fontsize(7)
            axis.tick_params(labelsize=6)
            axis.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
            axis.set_title(tex(name.split(".")[-2])+f", index {int(group.parameter_index.iloc[0])}" if len(group) else tex(name), fontsize=7)
    for axis, method in zip(axes[0], ("adamw", "muon")):
        axis.text(.5, 1.5, LABELS[method], transform=axis.transAxes, ha="center", fontsize=9)
    return fig


def plot_across_checkpoints(summary):
    specs = [("noise_to_signal", "Full-gradient noise / signal", True),
             ("covariance_trace", "Full covariance trace", True),
             ("q95_q50_median", "Median coordinate Q95 / Q50", False),
             ("excess_kurtosis_median", "Median coordinate excess kurtosis", False),
             ("mean_zero_fraction", "Mean exact-zero fraction", False),
             ("mixed_group_fraction_mean", "Mixed-reward group fraction", False)]
    fig, axes = plt.subplots(2, 3, figsize=(7.14, 4.5))
    fig.subplots_adjust(left=.09, right=.99, bottom=.13, top=.86, wspace=.55, hspace=.6)
    for axis, (key, label, log) in zip(axes.flat, specs):
        if key not in summary:
            empty(axis, "Missing moments")
            continue
        for method in ("adamw", "muon"):
            group = summary.loc[summary.optimizer.eq(method)].dropna(subset=[key])
            for seed, values in group.groupby("seed"):
                axis.plot(values.step, values[key], color=COLORS[method], alpha=.3, lw=.5, marker=".")
            ready = group.groupby("step")[key].agg(['count', 'mean', 'min', 'max'])
            ready = ready.loc[ready['count'].eq(4)]
            if len(ready):
                axis.plot(ready.index, ready['mean'], color=COLORS[method], label=LABELS[method], marker='o', markerfacecolor='white')
                axis.fill_between(ready.index.to_numpy(), ready['min'].to_numpy(), ready['max'].to_numpy(), color=COLORS[method], alpha=.13)
        shared = summary.loc[summary.optimizer.eq('shared')].dropna(subset=[key])
        if len(shared):
            axis.scatter(shared.step, shared[key], color='.3', marker='s', s=12)
        axis.set(xlabel='Checkpoint update', ylabel=label, xlim=(-50, 2050))
        axis.yaxis.label.set_fontsize(7)
        if log:
            axis.set_yscale('log')
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=COLORS[m], label=LABELS[m]) for m in ('adamw', 'muon')]+
               [Line2D([], [], color='.3', marker='s', ls='', label='Shared SFT')], loc='upper center', ncol=3, fontsize=8)
    return fig


def plot_covariance(probe, analysis):
    fig, axes = pair(height=3.25)
    table = analysis['covariance'].set_index('block')
    for block in representative_blocks(probe['schema']):
        row = table.loc[block['name']]
        eigenvalues = np.asarray(row.eigenvalues)
        if eigenvalues.sum() > 0:
            normalized = eigenvalues/eigenvalues.sum()
            axes[0].plot(np.arange(1, len(normalized)+1), normalized,
                         label=tex(block['name'].split('.')[-2]), lw=1)
    axes[0].set(xlabel='Eigenvalue rank', ylabel='Fraction of sketch variance', yscale='log')
    axes[0].legend(fontsize=6)
    ready = analysis['covariance'].dropna(subset=['effective_rank'])
    axes[1].scatter(ready.dimensions, ready.effective_rank, color=COLORS.get(probe['entry'].optimizer, '.3'), s=9, alpha=.5)
    axes[1].set(xlabel='Recorded subspace dimension', ylabel='Participation rank')
    fig.suptitle(tex(probe['entry'].checkpoint)+'; coordinate-subspace covariance', fontsize=8)
    return fig


def plot_checkpoint_coverage(checkpoints):
    fig, axes = pair(height=3.2, sharey=True)
    for axis, method in zip(axes, ("adamw", "muon")):
        group = checkpoints.loc[checkpoints.optimizer.eq(method)]
        pivot = group.pivot(index="seed", columns="step", values="available")
        axis.imshow(pivot.to_numpy(float), vmin=0, vmax=1, aspect="auto", cmap="Greens", alpha=.65,
                    extent=(50, 2050, len(pivot)-.5, -.5))
        axis.set_yticks(range(len(pivot)), pivot.index.tolist())
        axis.set_xticks([100, 500, 1000, 1500, 2000])
        axis.set(xlabel="Saved training update", ylabel="RL seed", title=LABELS[method])
        axis.axvline(500, color=".3", linestyle="--", lw=.7)
        axis.axvline(2000, color=".3", linestyle="--", lw=.7)
        axis.grid(False)
    return fig


def plot_qq(probe):
    series = series_from_probe(probe)
    fig, axes = plt.subplots(2, 4, figsize=(7.14, 4.8))
    fig.subplots_adjust(left=.09, right=.99, bottom=.13, top=.84, wspace=.5, hspace=.65)
    theoretical, low, high = gaussian_envelope(len(probe["x"]))
    color = COLORS.get(probe["entry"].optimizer, ".3")
    for axis, (block, label, values) in zip(axes.T.flat, series):
        sd = values.std(ddof=1)
        if sd > 0:
            axis.fill_between(theoretical, low, high, color=".8", alpha=.65, linewidth=0)
            axis.plot(theoretical, theoretical, color=".25", lw=.7)
            axis.scatter(theoretical, np.sort((values-values.mean())/sd), s=3, color=color)
        else:
            empty(axis, "Constant gradient")
        name = block.split(".")[-2]
        axis.set(title=tex(name)+(" coordinate" if label.startswith("coordinate") else " projection"),
                 xlabel="Normal quantile", ylabel="Observed quantile")
        axis.title.set_fontsize(7); axis.xaxis.label.set_fontsize(7); axis.yaxis.label.set_fontsize(7)
        axis.tick_params(labelsize=6)
        axis.text(.04, .94, rf"$p_0={np.mean(values == 0):.2f}$", transform=axis.transAxes, va="top", fontsize=6)
    fig.suptitle(tex(probe["entry"].checkpoint)+f"; {len(probe['x'])} frozen batches", fontsize=8)
    return fig


def plot_fits(probe, analysis):
    series = series_from_probe(probe)
    fig, axes = plt.subplots(2, 4, figsize=(7.14, 4.9))
    fig.subplots_adjust(left=.09, right=.99, bottom=.13, top=.73, wspace=.5, hspace=.65)
    for i, (axis, (block, label, values)) in enumerate(zip(axes.T.flat, series)):
        models = analysis["models"].get(i, {})
        if not models:
            empty(axis, "Insufficient nonzero variation")
            continue
        nonzero = values[values != 0]
        center, scale = nonzero.mean(), nonzero.std()
        z = (nonzero-center)/scale
        grid = np.linspace(min(-4., z.min()), max(4., z.max()), 250)
        axis.hist(z, bins=min(24, max(8, len(z)//8)), density=True, histtype="step", color=".4", lw=.7)
        for family, color in zip(FAMILIES, FAMILY_COLORS):
            if family in models:
                model = models[family]
                # All full-data models use this same conditional-nonzero scaling.
                axis.plot(grid, DISTRIBUTIONS[family].pdf(grid, *model["params"]), color=color, lw=.8)
        axis.set(xlabel="Standardized nonzero gradient", ylabel="Conditional density",
                 title=tex(block.split(".")[-2])+(" coordinate" if label.startswith("coordinate") else " projection"))
        axis.xaxis.label.set_fontsize(6);axis.yaxis.label.set_fontsize(7);axis.title.set_fontsize(7)
        axis.tick_params(labelsize=6)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=c, label=m) for m,c in zip(FAMILIES, FAMILY_COLORS)],
               loc="upper center", bbox_to_anchor=(.53, .93), ncol=3, fontsize=7)
    fig.suptitle(tex(probe["entry"].checkpoint)+"; continuous part conditional on nonzero", fontsize=8)
    return fig


def plot_survival(probe):
    fig, axes = plt.subplots(2, 4, figsize=(7.14, 4.7))
    fig.subplots_adjust(left=.09, right=.99, bottom=.13, top=.82, wspace=.5, hspace=.65)
    for axis, (block, label, values) in zip(axes.T.flat, series_from_probe(probe)):
        nonzero = values[values != 0]
        median = np.median(nonzero) if len(nonzero) else 0
        mad = np.median(np.abs(nonzero-median)) if len(nonzero) else 0
        if len(nonzero) < 8 or mad == 0:
            empty(axis, "Insufficient robust scale")
            continue
        z = np.sort(np.abs(nonzero-median)/(1.4826022185*mad))
        survival = (len(z)-np.arange(len(z)))/len(z)
        axis.step(z, survival, where="post", color=COLORS.get(probe["entry"].optimizer, ".3"), lw=1)
        grid = np.linspace(0, max(4, z.max()), 200)
        axis.plot(grid, 2*stats.norm.sf(grid), color=".3", ls="--", lw=.8)
        axis.set(yscale="log", ylim=(.5/len(z), 1), xlabel="Absolute robust deviation", ylabel="Empirical tail probability",
                 title=tex(block.split(".")[-2])+(" coordinate" if label.startswith("coordinate") else " projection"))
        axis.xaxis.label.set_fontsize(6);axis.yaxis.label.set_fontsize(6);axis.title.set_fontsize(7)
        axis.tick_params(labelsize=6)
    fig.suptitle(tex(probe["entry"].checkpoint)+"; nonzero tails vs. Gaussian reference", fontsize=8)
    return fig
