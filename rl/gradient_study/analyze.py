import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from scipy import stats

from .diagnostics import atomic_json


def fdr_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    if len(order):
        q = p[order] * len(order) / np.arange(1, len(order) + 1)
        adjusted[order] = np.minimum(1, np.minimum.accumulate(q[::-1])[::-1])
    return adjusted


def distribution_statistics(samples):
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 8 or not np.isfinite(x).all():
        raise ValueError("Need at least eight finite repeated samples per coordinate")
    std = x.std(axis=0, ddof=1)
    valid = std > 0
    absdev = np.abs(x - np.median(x, axis=0))
    q50, q95, q99 = np.quantile(absdev, [0.5, 0.95, 0.99], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        kurt = stats.kurtosis(x, axis=0, fisher=True, bias=False)
        skew = stats.skew(x, axis=0, bias=False)
        robust_scale = 1.4826022185 * q50
        shapiro_w, p = np.full(x.shape[1], np.nan), np.full(x.shape[1], np.nan)
        gaussian_valid = valid & (x[:5000].std(axis=0) > 0)
        if gaussian_valid.any():
            shapiro_w[gaussian_valid], p[gaussian_valid] = stats.shapiro(x[:5000, gaussian_valid], axis=0)
        return dict(excess_kurtosis=np.where(valid, kurt, np.nan),
                    skewness=np.where(valid, skew, np.nan),
                    q95_q50=np.where(q50 > 0, q95 / q50, np.nan),
                    q99_q50=np.where(q50 > 0, q99 / q50, np.nan),
                    sd_over_mad=np.where(q50 > 0, std / robust_scale, np.nan),
                    outlier_rate_3mad=np.where(q50 > 0, (absdev > 3 * robust_scale).mean(axis=0), np.nan),
                    shapiro_w=np.where(valid, shapiro_w, np.nan), shapiro_p=p,
                    shapiro_q=fdr_adjust(p), zero_mad=(q50 == 0), constant=~valid)


def covariance_summary(samples, sketch_dim=64):
    x = np.asarray(samples, dtype=np.float64)
    indices = np.linspace(0, x.shape[1] - 1, min(sketch_dim, x.shape[1]), dtype=int)
    x = x[:, indices]
    x = x - x.mean(axis=0)
    covariance = x.T @ x / (len(x) - 1)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0)
    trace = eigenvalues.sum()
    return dict(sketch="fixed_coordinate_subspace", dimensions=len(indices),
                top_eigenvalue_share=float(eigenvalues[-1] / trace) if trace > 0 else None,
                effective_rank=float(trace**2 / (eigenvalues @ eigenvalues)) if trace > 0 else None,
                eigenvalues=eigenvalues[::-1].tolist())


def gaussian_envelope(n, seed=1701, simulations=2000):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(simulations, n))
    x = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, ddof=1, keepdims=True)
    x.sort(axis=1)
    center, scale = np.median(x, axis=0), x.std(axis=0, ddof=1)
    maxima = np.max(np.abs(x - center) / scale, axis=1)
    cutoff = np.quantile(maxima, 0.95)
    theoretical = stats.norm.ppf((np.arange(n) + 0.5) / n)
    return theoretical, center - cutoff * scale, center + cutoff * scale


def load_samples(directories):
    schema, rows, coordinates, components = None, {}, {}, {}
    for directory in sorted(map(Path, directories)):
        current = json.loads((directory / "schema.json").read_text())
        if schema is not None and current != schema:
            raise ValueError("Cannot combine different checkpoints, coordinate selections, or provenance")
        schema = current
        for path in sorted(directory.glob("samples_*.npz")):
            with np.load(path, allow_pickle=False) as data:
                for i, encoded in enumerate(data["records"]):
                    record = json.loads(str(encoded))
                    step = record["step"]
                    rows[step], coordinates[step] = record, data["coordinates"][i].copy()
                    for key in ["reward_coordinates", "kl_coordinates"]:
                        if key in data:
                            components.setdefault(key, {})[step] = data[key][i].copy()
    if not rows:
        raise ValueError("No recorded gradients")
    steps = sorted(rows)
    return schema, np.stack([coordinates[s] for s in steps]), [rows[s] for s in steps], components


def summarize_array(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return dict(median=float(np.median(finite)) if finite.size else None,
                p10=float(np.quantile(finite, .1)) if finite.size else None,
                p90=float(np.quantile(finite, .9)) if finite.size else None,
                finite_coordinates=int(finite.size))


def analyze(directories, output, allow_nonstationary=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    schema, x, records, components = load_samples(directories)
    if schema["mode"] != "probe" and not allow_nonstationary:
        raise ValueError("Training traces are nonstationary; use frozen probes or explicitly label a proxy")
    if schema["mode"] == "probe" and len(directories) != 1:
        raise ValueError("Analyze each completed independent probe attempt separately")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = dict(mode=schema["mode"], provenance=schema.get("provenance"), batches=len(x),
                  shapiro_batches=min(len(x), 5000),
                  warnings=["Finite-sample shape diagnostics do not establish asymptotic power-law tails"], blocks={})
    if len(x) < 1000:
        result["warnings"].append("Limited tail resolution; 99th-percentile and kurtosis estimates are noisy")
    block_names = [b["name"] for b in schema["blocks"]]
    all_stats = distribution_statistics(x)
    result["constant_coordinate_fraction"] = float(all_stats["constant"].mean())
    result["zero_mad_coordinate_fraction"] = float(all_stats["zero_mad"].mean())
    np.savez_compressed(output / "coordinate_statistics.npz", **all_stats)
    theoretical, low, high = gaussian_envelope(len(x))
    plot_blocks = []
    for suffix in ["self_attn.q_proj.weight", "self_attn.v_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]:
        match = next((i for i, name in enumerate(block_names) if name.endswith(suffix)), None)
        if match is not None:
            plot_blocks.append(match)
    if not plot_blocks:
        plot_blocks = list(range(min(4, len(block_names))))
    for i, block in enumerate(schema["blocks"]):
        begin, end = block["start"], block["stop"]
        result["blocks"][block["name"]] = {
            key: summarize_array(value[begin:end]) for key, value in all_stats.items()
        }
        result["blocks"][block["name"]]["covariance"] = covariance_summary(x[:, begin:end])
        if i not in plot_blocks:
            continue
        block_x = x[:, begin:end].astype(float)
        rng = np.random.default_rng(1701 + i)
        selected = rng.choice(block_x.shape[1], size=min(2, block_x.shape[1]), replace=False)
        series = [(f"coordinate {block['indices'][j]}", block_x[:, j]) for j in selected]
        for j in range(2):
            direction = rng.choice([-1., 1.], size=block_x.shape[1]) / np.sqrt(block_x.shape[1])
            series.append((f"projection {j} of sampled coordinates", block_x @ direction))
        fig, axes = plt.subplots(1, len(series), figsize=(4 * len(series), 4), squeeze=False)
        for axis, (label, values) in zip(axes[0], series):
            sd = values.std(ddof=1)
            if sd > 0:
                observed = np.sort((values - values.mean()) / sd)
                axis.fill_between(theoretical, low, high, alpha=.2, label="95% simultaneous Gaussian envelope")
                axis.scatter(theoretical, observed, s=9)
                axis.plot(theoretical, theoretical, color="black", linewidth=1)
            else:
                axis.text(.5, .5, "constant gradient", ha="center", transform=axis.transAxes)
            axis.set(title=label, xlabel="Normal quantile", ylabel="Standardized observed quantile")
        fig.suptitle(f"{block['name']} — {len(x)} {schema['mode']} batches; shaded: 95% Gaussian envelope")
        fig.tight_layout()
        for extension in ["png", "svg"]:
            fig.savefig(output / f"qq_block_{i:03d}.{extension}", dpi=180)
        plt.close(fig)
    for name, data in components.items():
        samples = np.stack([data[s] for s in sorted(data)])
        if len(samples) >= 8:
            result[name] = {key: summarize_array(value) for key, value in distribution_statistics(samples).items()}
    if schema["mode"] == "probe":
        noise_path = Path(directories[0]) / "noise_summary.json"
        if noise_path.exists():
            result["full_gradient_noise"] = json.loads(noise_path.read_text())
    atomic_json(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-nonstationary", action="store_true")
    args = parser.parse_args()
    result = analyze(args.input, args.output, args.allow_nonstationary)
    print(json.dumps(dict(batches=result["batches"], output=str(args.output)), indent=2))


if __name__ == "__main__":
    main()
