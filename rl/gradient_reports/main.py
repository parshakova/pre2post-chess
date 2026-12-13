"""Main-study reporting; reads completed/live artifacts without modifying training."""
import hashlib
import io
import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from . import sweep
from .style import COLORS, LABELS, MARKERS, METHODS, empty, pair

PASS1, PASS4 = sweep.PASS1, sweep.PASS4
SEED_STYLES = ("-", "--", "-.", ":")
DIAGNOSTIC_KEYS = ("gradient_norm", "gradient_abs_max", "cosine_previous", "finite", "update_norm",
                   "relative_update_norm", "clipped", "update_skipped")


def load_study(root):
    study = sweep.load_study(root, stage="main", load_gradients=False)
    deadline = time.monotonic() + 120
    records, blocks, digests, sample_schema = [], [], {}, None
    for trial in study["manifest"]["trials"]:
        output = Path(trial["output"])
        directory = output / "diagnostics"
        latest, norms = {}, {}
        if directory.exists():
            for attempt in sorted(directory.iterdir()):
                if attempt.is_symlink() or not attempt.is_dir() or not (attempt / "schema.json").exists():
                    continue
                schema = json.loads((attempt / "schema.json").read_text())
                if schema["mode"] != "train" or schema["provenance"]["source_sha256"] != study["manifest"]["source_sha256"]:
                    raise ValueError(f"Unexpected diagnostic provenance: {attempt}")
                if sample_schema is not None and schema["blocks"] != sample_schema["blocks"]:
                    raise ValueError("Coordinate/block definitions differ across runs")
                sample_schema = schema
                for path in sorted(attempt.glob("samples_*.npz")):
                    if time.monotonic() > deadline:
                        raise TimeoutError("Diagnostic loading exceeded 120 seconds")
                    raw = path.read_bytes()
                    digests[str(path)] = hashlib.sha256(raw).hexdigest()
                    with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
                        for encoded in saved["records"]:
                            row = json.loads(str(encoded))
                            latest[row["step"]] = dict(step=row["step"], **{key: row.get(key) for key in DIAGNOSTIC_KEYS})
                            norms[row["step"]] = dict(step=row["step"], **dict(zip(
                                [b["name"] for b in schema["blocks"]], row["block_norms"], strict=True)))
        for rows, destination in ((latest, records), (norms, blocks)):
            for row in rows.values():
                row.update(trial_id=trial["id"], optimizer=trial["optimizer"], seed=trial["seed"])
                destination.append(row)
        index = study["runs"].index[study["runs"].trial_id.eq(trial["id"])][0]
        result_path = output / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        study["runs"].loc[index, "wall_gpu_hours"] = result.get("wall_seconds", np.nan) / 3600
        study["runs"].loc[index, "gradient_records"] = len(latest)
        study["runs"].loc[index, "nonfinite_gradients"] = sum(row["finite"] is False for row in latest.values())
        study["runs"].loc[index, "skipped_updates"] = sum(bool(row["update_skipped"]) for row in latest.values())
    study["diagnostics"] = pd.DataFrame(records)
    study["block_norms"] = pd.DataFrame(blocks)
    study["diagnostic_sha256"] = digests
    study["diagnostic_schema"] = sample_schema
    if records:
        extra = study["diagnostics"].rename(columns={key: "diagnostics/" + key for key in DIAGNOSTIC_KEYS})
        study["metrics"] = study["metrics"].merge(extra.drop(columns=["optimizer", "seed"]),
            on=["trial_id", "step"], how="left", validate="one_to_one")
    probe_path = Path(root) / "manifests/probes.json"
    coverage = []
    if probe_path.exists():
        for trial in json.loads(probe_path.read_text())["trials"]:
            result_path = Path(trial["output"]) / "result.json"
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            coverage.append(dict(checkpoint=trial["id"], source_step=trial["source_step"],
                                 optimizer=trial["optimizer"], requested_batches=trial["steps"],
                                 completed=bool(result.get("completed")),
                                 attempt_directory=str(Path(trial["output"]) / "diagnostics" / result["attempt"])
                                 if result.get("completed") and result.get("attempt") else None))
    study["probe_coverage"] = pd.DataFrame(coverage)
    return study


def endpoint_table(study):
    rows = []
    for _, run in study["runs"].iterrows():
        group = study["metrics"].loc[lambda x: x.trial_id.eq(run.trial_id)].sort_values("step")
        dev = group.dropna(subset=[PASS1]) if PASS1 in group else pd.DataFrame()
        target = int(run.target_steps)
        final = dev.loc[dev.step.eq(target)] if len(dev) else dev
        row = run.to_dict()
        row.update(final_pass1_pct=float(final[PASS1].iloc[0] * 100) if len(final) else np.nan,
                   final_pass4_pct=float(final[PASS4].iloc[0] * 100) if len(final) and PASS4 in final else np.nan,
                   peak_dev_pass1_pct=float(dev[PASS1].max() * 100) if len(dev) else np.nan,
                   peak_dev_step=int(dev.loc[dev[PASS1].idxmax(), "step"]) if len(dev) else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def summary_table(endpoints):
    rows = []
    for method, group in endpoints.groupby("optimizer", sort=False):
        row = dict(optimizer=LABELS[method], seeds=len(group), completed=int(group.status.eq("completed").sum()),
                   lr=group.lr.iloc[0])
        for key in ("final_pass1_pct", "final_pass4_pct", "wall_gpu_hours", "recorded_training_gpu_hours", "generated_tokens"):
            row[key + "_mean"] = group[key].mean()
            row[key + "_sd"] = group[key].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def curves(study, method, metric, x="step", ema=None):
    frame = study["metrics"]
    if metric not in frame:
        return []
    part = frame.loc[frame.optimizer.eq(method) & frame[metric].notna()].copy()
    if metric not in (PASS1, PASS4):
        part = part.loc[part.step.gt(0)]
    if x == "generated_tokens_cumulative":
        part = part.loc[part.complete_token_trace]
    result = []
    for seed, group in part.groupby("seed"):
        group = group.sort_values("step")
        values = group[metric].astype(float)
        if ema is not None:
            values = values.ewm(alpha=ema, adjust=False).mean()
        result.append((int(seed), group[x].to_numpy(float), values.to_numpy(float)))
    return result


def align(curves, seeds, interpolate=False, support=None):
    """Require every prescribed seed; interpolate only on common observed support."""
    if len(curves) != len(seeds) or {s for s, _, _ in curves} != set(seeds):
        return None
    if interpolate:
        if any(len(x) < 2 for _, x, _ in curves):
            return None
        lo, hi = max(x.min() for _, x, _ in curves), min(x.max() for _, x, _ in curves)
        if support is not None:
            lo, hi = max(lo, support[0]), min(hi, support[1])
        if hi <= lo:
            return None
        grid = np.linspace(lo, hi, 160)
        values = np.stack([np.interp(grid, x, y) for _, x, y in curves])
    else:
        grid = np.array(sorted(set.intersection(*(set(x) for _, x, _ in curves))))
        if not len(grid):
            return None
        values = np.stack([pd.Series(y, index=x).loc[grid].to_numpy() for _, x, y in curves])
    return grid, values


def draw(axis, study, metric, *, x="step", ema=None, percent=False, log=False, ylabel=None, title=None):
    seeds = study["manifest"]["main_seeds"]
    sets = {method: curves(study, method, metric, x, ema) for method in METHODS}
    all_curves = [c for group in sets.values() for c in group]
    support = None
    if x != "step" and all_curves:
        support = (max(v.min() for _, v, _ in all_curves), min(v.max() for _, v, _ in all_curves))
    xscale = 1e9 if x == "generated_tokens_cumulative" else 1
    yscale = 100 if percent else 1
    observed = False
    for method, values in sets.items():
        for _, xs, ys in values:
            axis.plot(xs/xscale, ys*yscale, color=COLORS[method], lw=.4, alpha=.14)
        aligned = align(values, seeds, interpolate=x != "step", support=support)
        if aligned is not None:
            grid, ys = aligned
            axis.plot(grid/xscale, ys.mean(0)*yscale, color=COLORS[method], label=LABELS[method],
                      marker=MARKERS[method] if metric in (PASS1, PASS4) and x == "step" else None,
                      markerfacecolor="white")
            axis.fill_between(grid/xscale, ys.min(0)*yscale, ys.max(0)*yscale,
                              color=COLORS[method], alpha=.13, linewidth=0)
            observed = True
    axis.set(xlabel={"step": "GRPO updates", "generated_tokens_cumulative": "Generated model tokens (billions)",
                     "recorded_training_gpu_hours": "Recorded training GPU-hours"}[x], ylabel=ylabel, title=title)
    if x == "step":
        axis.set_xlim(0, max(t["steps"] for t in study["manifest"]["trials"]))
    if log:
        axis.set_yscale("log")
    if not observed:
        empty(axis, "Awaiting observations from all four seeds")
    return observed


def legend(fig):
    fig.legend(handles=[Line2D([], [], color=COLORS[m], marker=MARKERS[m], markerfacecolor="white",
                              label=LABELS[m]) for m in METHODS], loc="upper center", ncol=2,
               bbox_to_anchor=(.53, 1.01))


def plot_development(study):
    fig, axes = pair(height=3.3)
    for axis, metric, label in zip(axes, (PASS1, PASS4), ("pass@1", "pass@4")):
        draw(axis, study, metric, percent=True, ylabel=rf"Development {label} (\%)")
        axis.set_ylim(bottom=0)
    legend(fig)
    return fig


def plot_seeds(study):
    fig, axes = pair(height=3.25, sharey=True)
    for axis, method in zip(axes, METHODS):
        for (seed, xs, ys), linestyle in zip(curves(study, method, PASS1), SEED_STYLES):
            axis.plot(xs, ys*100, color=COLORS[method], linestyle=linestyle, label=f"Seed {seed}", lw=1.)
        axis.set(xlabel="GRPO updates", ylabel=r"Development pass@1 (\%)", title=LABELS[method],
                 xlim=(0, 2000), ylim=(0, None))
        axis.legend(fontsize=7, ncol=2, loc="upper left")
    return fig


def plot_endpoints(study, endpoints):
    fig, axes = pair(height=3.2)
    for axis, metric, title in zip(axes, ("final_pass1_pct", "final_pass4_pct"), ("Final pass@1", "Final pass@4")):
        for i, method in enumerate(METHODS):
            group = endpoints.loc[endpoints.optimizer.eq(method)].sort_values("seed")
            vals = group[metric].to_numpy()
            offsets = np.linspace(-.14, .14, len(group))
            axis.scatter(i+offsets, vals, color=COLORS[method], s=18, facecolors="none", marker=MARKERS[method])
            for offset, value, seed in zip(offsets, vals, group.seed):
                if np.isfinite(value):
                    axis.annotate(str(seed), (i+offset, value), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6)
            if group[metric].notna().all() and len(group) == len(study["manifest"]["main_seeds"]):
                axis.errorbar(i, vals.mean(), yerr=vals.std(ddof=1), fmt="_", ms=18,
                              color=COLORS[method], capsize=4, lw=1.4)
        axis.set_xticks([0, 1], [LABELS[m] for m in METHODS])
        axis.set(xlim=(-.5, 1.5), ylabel=r"Development success (\%)", title=title + " at update 2,000", ylim=(0, None))
        maximum = endpoints[metric].max()
        if np.isfinite(maximum):
            axis.set_ylim(0, maximum * 1.20 + .05)
    return fig


def plot_efficiency(study):
    fig, axes = pair(height=3.3, sharey=True)
    for axis, x in zip(axes, ("generated_tokens_cumulative", "recorded_training_gpu_hours")):
        draw(axis, study, PASS1, x=x, percent=True, ylabel=r"Development pass@1 (\%)")
        axis.set_ylim(bottom=0)
    legend(fig)
    return fig


def dashboard(study, specifications, ema=.05):
    rows = (len(specifications)+2)//3
    fig, axes = plt.subplots(rows, 3, figsize=(7.14, 2.05*rows+.35), squeeze=False)
    fig.subplots_adjust(left=.09, right=.985, bottom=.12, top=.86, wspace=.53, hspace=.55)
    for axis, (metric, label, percent, logarithmic) in zip(axes.flat, specifications):
        draw(axis, study, metric, ema=ema, percent=percent, log=logarithmic, ylabel=label)
        axis.tick_params(length=2.5)
    for axis in list(axes.flat)[len(specifications):]:
        axis.set_visible(False)
    legend(fig)
    return fig


def plot_timing(study, endpoints):
    fig, axes = pair(height=3.25)
    for i, method in enumerate(METHODS):
        group = endpoints.loc[endpoints.optimizer.eq(method)].sort_values("seed")
        offsets = np.linspace(-.13, .13, len(group))
        axes[0].scatter(i+offsets, group.wall_gpu_hours, color=COLORS[method], s=20, marker=MARKERS[method], facecolors="none")
        axes[0].plot([i-.2, i+.2], [group.wall_gpu_hours.mean()]*2, color=COLORS[method], lw=1.5)
    axes[0].set_xticks([0, 1], [LABELS[m] for m in METHODS])
    axes[0].set(xlim=(-.5, 1.5), ylim=(0, None), ylabel="Run wall time (hours)", title="One GPU per run; points are seeds")
    components = [("timing_s/gen", "Rollout"), ("timing_s/update_actor", "Actor update"),
                  ("timing_s/ref", "Reference")]
    frame = study["metrics"].loc[lambda x: x.step.gt(0)]
    width = .32
    for j, method in enumerate(METHODS):
        means = []
        for key, _ in components:
            per_seed = frame.loc[frame.optimizer.eq(method)].groupby("seed")[key].mean()
            means.append(per_seed.mean())
        axes[1].bar(np.arange(3)+(j-.5)*width, means, width, color=COLORS[method], alpha=.8, label=LABELS[method])
    axes[1].set_xticks(np.arange(3), [name for _, name in components])
    axes[1].set(ylabel="Mean seconds per update", ylim=(0, None), title="Measured phases on H200")
    axes[1].legend(fontsize=7)
    return fig


def plot_blocks(study):
    fig, axes = pair(height=3.6, sharey=True)
    frame = study["block_norms"]
    if frame.empty:
        for axis in axes:
            empty(axis, "No gradient block records")
        return fig
    names = [name for name in frame if ("layers.0." in name or "layers.5." in name)
             and any(name.endswith(suffix) for suffix in ("q_proj.weight", "v_proj.weight", "up_proj.weight", "down_proj.weight"))]
    matrices = []
    for method in METHODS:
        group = frame.loc[frame.optimizer.eq(method)].copy()
        group["window"] = ((group.step-1)//100)*100+50
        per_seed = group.groupby(["seed", "window"])[names].median()
        mean = per_seed.groupby("window").mean()
        matrices.append(np.log10(mean.clip(lower=1e-12).to_numpy().T))
    lo, hi = min(a.min() for a in matrices), max(a.max() for a in matrices)
    for axis, method, matrix in zip(axes, METHODS, matrices):
        image = axis.imshow(matrix, aspect="auto", origin="upper", extent=(0, 2000, len(names)-.5, -.5),
                            vmin=lo, vmax=hi, cmap="viridis")
        labels = [n.replace("model.layers.", "L").replace("self_attn.", "").replace("mlp.", "").replace(".weight", "").replace("_", r"\_") for n in names]
        axis.set_yticks(range(len(names)), labels, fontsize=6.5)
        axis.set(xlabel="GRPO updates", title=LABELS[method])
        axis.grid(False)
        axis.set_box_aspect(.8)
    fig.subplots_adjust(left=.15, right=.87, wspace=.35)
    color_axis = fig.add_axes([.90, .24, .018, .48])
    fig.colorbar(image, cax=color_axis, label=r"$\log_{10}$ gradient block norm")
    return fig


def frozen_report(study, entry):
    """Only analyze one completed, frozen attempt; never pool checkpoints or seeds."""
    from gradient_study.analyze import distribution_statistics, gaussian_envelope, load_samples

    directory = Path(entry.attempt_directory)
    schema, samples, records, _ = load_samples([directory])
    if schema["mode"] != "probe" or schema["provenance"]["source_sha256"] != study["manifest"]["source_sha256"]:
        raise ValueError("Frozen probe mode/source does not match the main study")
    if len(samples) != entry.requested_batches:
        raise ValueError("Completed probe has an unexpected number of gradient batches")
    stats = distribution_statistics(samples)
    row = dict(checkpoint=entry.checkpoint, batches=len(samples),
               constant_coordinate_fraction=float(stats["constant"].mean()),
               zero_mad_fraction=float(stats["zero_mad"].mean()))
    for key in ("excess_kurtosis", "skewness", "q95_q50", "q99_q50", "sd_over_mad", "outlier_rate_3mad"):
        values = stats[key][np.isfinite(stats[key])]
        row[key + "_median"] = float(np.median(values)) if len(values) else np.nan
    noise = directory / "noise_summary.json"
    if noise.exists():
        row.update(json.loads(noise.read_text()))
    selected = []
    for suffix in ("q_proj.weight", "v_proj.weight", "up_proj.weight", "down_proj.weight"):
        block = next((b for b in schema["blocks"] if b["name"].endswith(suffix)), None)
        if block is not None:
            selected.append(block)
    if not selected:
        selected = schema["blocks"][:4]
    fig, axes = plt.subplots(1, len(selected), figsize=(7.14, 2.6), squeeze=False)
    fig.subplots_adjust(left=.08, right=.99, bottom=.24, top=.72, wspace=.45)
    theoretical, low, high = gaussian_envelope(len(samples))
    for axis, block in zip(axes.flat, selected):
        values = samples[:, block["start"]].astype(float)
        sd = values.std(ddof=1)
        if sd > 0:
            observed = np.sort((values-values.mean())/sd)
            axis.fill_between(theoretical, low, high, color=".7", alpha=.4, linewidth=0)
            axis.plot(theoretical, theoretical, color=".25", lw=.7)
            axis.scatter(theoretical, observed, color=COLORS[entry.optimizer], s=4)
        else:
            empty(axis, "Constant coordinate")
        name = block["name"].split(".")[-2].replace("_", r"\_")
        axis.set(xlabel="Normal quantile", ylabel="Standardized gradient", title=f"{name}, coordinate {block['indices'][0]}")
        axis.tick_params(labelsize=6)
        axis.title.set_fontsize(7)
        axis.xaxis.label.set_fontsize(7)
        axis.yaxis.label.set_fontsize(7)
    title = entry.checkpoint.replace("_", r"\_")
    fig.suptitle(title, y=.98, fontsize=8)
    return row, fig


def export_tables(study, endpoints, summary, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in (("runs", endpoints), ("optimizer_summary", summary), ("metrics", study["metrics"]),
                         ("gradient_records", study["diagnostics"]), ("block_norms", study["block_norms"]),
                         ("probe_coverage", study["probe_coverage"])):
        frame.to_csv(directory / f"{name}.csv", index=False)
    provenance = {key: study[key] for key in ("snapshot_utc", "manifest_sha256", "metrics_sha256", "diagnostic_sha256", "warnings")}
    provenance.update(manifest=study["manifest"], bands="four-seed min/max; endpoint bars sample SD",
                      training_ema=.05, frozen_probe_tail_analysis="pending; never inferred from training traces")
    (directory / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
