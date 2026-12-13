import hashlib
import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from .style import COLORS, LABELS, MARKERS, METHODS, RATE_COLORS, empty, pair, rate_axis, scientific

PASS1 = "evaluation/all/pass@1"
PASS4 = "evaluation/all/pass@4"


def read_metrics(path):
    """Read a live JSONL snapshot; merge repeated steps without double counting."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(), None, []
    raw = path.read_bytes()
    lines = raw.splitlines()
    rows, notes = {}, []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
            step = int(value["step"])
            metrics = value["metrics"]
            if not isinstance(metrics, dict):
                raise ValueError("metrics must be a mapping")
        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            if index == len(lines) - 1 and not raw.endswith(b"\n"):
                notes.append("Ignored an unfinished final JSONL line")
                continue
            raise ValueError(f"Malformed metric at {path}:{index + 1}") from exc
        row = rows.setdefault(step, dict(step=step))
        row.update({key: item for key, item in metrics.items() if isinstance(item, (int, float))})
        row["wall_time_unix"] = value.get("wall_time_unix", np.nan)
    frame = pd.DataFrame([rows[step] for step in sorted(rows)])
    if frame.empty:
        return frame, hashlib.sha256(raw).hexdigest(), notes
    generated = frame.get("gradient_study/generated_tokens", pd.Series(np.nan, index=frame.index))
    training = frame.step.gt(0)
    valid_generated = generated.where(training, 0)
    frame["generated_tokens_cumulative"] = valid_generated.fillna(0).cumsum()
    step_seconds = frame.get("timing_s/step", pd.Series(0., index=frame.index)).fillna(0)
    evaluation_seconds = frame.get("timing_s/testing", pd.Series(0., index=frame.index)).fillna(0)
    frame["cycle_seconds_excluding_eval"] = (step_seconds - evaluation_seconds).clip(lower=0)
    frame["recorded_training_gpu_hours"] = frame.cycle_seconds_excluding_eval.cumsum() / 3600
    seen = set(frame.loc[training, "step"])
    complete = seen == set(range(1, int(frame.step.max()) + 1)) and generated[training].notna().all()
    frame["complete_token_trace"] = bool(complete)
    if not complete:
        notes.append("Missing update/token records: cumulative token totals are partial")
    return frame, hashlib.sha256(raw).hexdigest(), notes


def gradient_records(output, source_sha, deadline):
    """Read only NPZ records, not coordinate arrays; bounded to two levels."""
    root = Path(output) / "diagnostics"
    rows = {}
    if not root.exists():
        return rows
    for attempt in sorted(root.iterdir()):
        if attempt.is_symlink() or not attempt.is_dir():
            continue
        schema_path = attempt / "schema.json"
        if not schema_path.exists():
            continue
        schema = json.loads(schema_path.read_text())
        if schema.get("mode") != "train" or schema.get("provenance", {}).get("source_sha256") != source_sha:
            continue
        for path in sorted(attempt.glob("samples_*.npz")):
            if time.monotonic() > deadline:
                raise TimeoutError("Diagnostic loading exceeded 120 seconds; disable LOAD_GRADIENT_RECORDS")
            with np.load(path, allow_pickle=False) as data:
                for encoded in data["records"]:
                    record = json.loads(str(encoded))
                    rows[record["step"]] = {f"diagnostics/{key}": record.get(key) for key in (
                        "gradient_norm", "update_norm", "relative_update_norm", "cosine_previous", "clipped", "finite")}
    return rows


def load_study(root, *, load_gradients=True, stage="sweep"):
    root = Path(root)
    manifest_path = root / "manifests" / f"{stage}.json"
    manifest = json.loads(manifest_path.read_text())
    pool_path = root / "launch/flexible-20261101/pool.json"
    pool = {entry["id"]: entry["state"] for entry in json.loads(pool_path.read_text())["trials"]} if pool_path.exists() else {}
    runs, frames, digests, notes = [], [], {}, []
    deadline = time.monotonic() + 120
    for trial in manifest["trials"]:
        output = Path(trial["output"])
        frame, digest, messages = read_metrics(output / "metrics.jsonl")
        notes.extend(f"{trial['id']}: {message}" for message in messages)
        digests[trial["id"]] = digest
        result_path = output / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        metadata_paths = sorted(output.glob("run_*.json")) if output.exists() else []
        metadata = json.loads(metadata_paths[-1].read_text()) if metadata_paths else {}
        if metadata and metadata.get("source_sha256") != manifest["source_sha256"]:
            raise ValueError(f"Training-source mismatch for {trial['id']}")
        allocation_paths = sorted(output.glob("allocation_*.json")) if output.exists() else []
        allocation = json.loads(allocation_paths[-1].read_text()) if allocation_paths else {}
        partition = allocation.get("partition", "gpuxl" if metadata else "unknown")
        hardware = metadata.get("gpu", "unknown")
        state = "completed" if result.get("completed") else pool.get(trial["id"], "started" if output.exists() else "pending")
        step = int(frame.step.max()) if not frame.empty else 0
        evals = frame.loc[frame[PASS1].notna()].set_index("step")[PASS1] if PASS1 in frame else pd.Series(dtype=float)
        score_values = [float(evals.get(s, np.nan)) for s in manifest["selection_steps"]]
        score = float(np.mean(score_values)) if np.isfinite(score_values).all() else np.nan
        run = dict(trial_id=trial["id"], optimizer=trial["optimizer"], lr=trial["lr"], seed=trial["seed"],
                   status=state, last_step=step, target_steps=trial["steps"], hardware=hardware, partition=partition,
                   pass1_100=float(evals.get(100, np.nan)), pass1_200=float(evals.get(200, np.nan)),
                   selection_score=score, latest_dev_pass1=float(evals.iloc[-1]) if len(evals) else np.nan,
                   latest_eval_step=int(evals.index[-1]) if len(evals) else np.nan,
                   median_cycle_seconds=np.nan, recorded_training_gpu_hours=0., generated_tokens=0.)
        if not frame.empty:
            if load_gradients:
                records = gradient_records(output, manifest["source_sha256"], deadline)
                if records:
                    diagnostic = pd.DataFrame.from_dict(records, orient="index").rename_axis("step").reset_index()
                    frame = frame.merge(diagnostic, on="step", how="left", validate="one_to_one")
            for key in ("trial_id", "optimizer", "lr", "seed", "hardware", "partition"):
                frame[key] = run[key]
            times = frame.loc[frame.step.gt(0), "cycle_seconds_excluding_eval"]
            run["median_cycle_seconds"] = float(times.median()) if len(times) else np.nan
            run["recorded_training_gpu_hours"] = float(frame.recorded_training_gpu_hours.iloc[-1])
            run["generated_tokens"] = float(frame.generated_tokens_cumulative.iloc[-1])
            frames.append(frame)
        runs.append(run)
    observations = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return dict(root=root, manifest=manifest, runs=pd.DataFrame(runs), metrics=observations,
                snapshot_utc=pd.Timestamp.now(tz="UTC").isoformat(), warnings=notes,
                manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(), metrics_sha256=digests)


def rates(study, optimizer):
    return sorted(study["runs"].loc[lambda d: d.optimizer.eq(optimizer), "lr"].unique())


def lr_summary(study):
    rows = []
    seeds = set(study["manifest"]["tuning_seeds"])
    for (optimizer, lr), group in study["runs"].groupby(["optimizer", "lr"], sort=True):
        valid = group.loc[np.isfinite(group.selection_score)]
        ready = set(valid.seed) == seeds and len(valid) == len(seeds)
        values = valid.selection_score.to_numpy()
        row = dict(optimizer=optimizer, lr=lr, seeds_with_score=len(valid), expected_seeds=len(seeds),
                   ready=ready, mean_score=float(values.mean()) if ready else np.nan,
                   sample_sd=float(values.std(ddof=1)) if ready else np.nan,
                   min_score=float(values.min()) if ready else np.nan,
                   max_score=float(values.max()) if ready else np.nan)
        for seed in sorted(seeds):
            row[f"seed_{seed}"] = float(valid.loc[valid.seed.eq(seed), "selection_score"].iloc[0]) if seed in set(valid.seed) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def selected_rates(study, summary):
    selected = {}
    for optimizer, group in summary.groupby("optimizer"):
        if len(group) != len(rates(study, optimizer)) or not group.ready.all():
            continue
        winner = group.sort_values(["mean_score", "lr"], ascending=[False, True]).iloc[0]
        selected[optimizer] = dict(lr=float(winner.lr), mean_score=float(winner.mean_score),
            grid_edge=winner.lr in (group.lr.min(), group.lr.max()))
    return selected


def live_step(study):
    metrics = study["metrics"]
    if PASS1 not in metrics:
        return 100
    for step in sorted(study["manifest"]["selection_steps"], reverse=True):
        part = metrics.loc[metrics.step.eq(step) & metrics[PASS1].notna()]
        if len(part) and part.groupby(["optimizer", "lr"]).seed.nunique().max() == 3:
            return step
    return 100


def plot_progress(study):
    fig, axes = pair(height=3.25)
    runs = study["runs"]
    seeds = sorted(study["manifest"]["tuning_seeds"])
    for axis, optimizer in zip(axes, METHODS):
        grid = rates(study, optimizer)
        values = np.full((len(grid), len(seeds)), np.nan)
        for _, row in runs.loc[runs.optimizer.eq(optimizer)].iterrows():
            i, j = grid.index(row.lr), seeds.index(row.seed)
            if row.status != "pending":
                values[i, j] = row.last_step
            color = "firebrick" if row.status in ("failed", "interrupted") else ".15"
            axis.text(j, i, "--" if np.isnan(values[i, j]) else str(int(row.last_step)),
                      ha="center", va="center", color=color, fontsize=8)
            if row.status == "completed":
                axis.add_patch(Rectangle((j-.49, i-.49), .98, .98, fill=False, edgecolor="green", lw=1.2))
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad(".94")
        axis.imshow(values, vmin=0, vmax=200, cmap=cmap, aspect="auto", alpha=.65, zorder=0)
        axis.set_box_aspect(.82)
        axis.set_xticks(range(len(seeds)), seeds)
        axis.set_yticks(range(len(grid)), [scientific(lr) for lr in grid])
        axis.set(xlabel="RL seed", ylabel=r"Learning rate $\eta$", title=LABELS[optimizer])
        axis.grid(False)
    return fig


def plot_lr_sweep(study, summary, checkpoint=None):
    checkpoint = live_step(study) if checkpoint is None else checkpoint
    fig, axes = pair(height=3.15, sharey=True)
    all_rates = sorted(study["runs"].lr.unique())
    metrics = study["metrics"]
    winners = selected_rates(study, summary)
    for axis, formal in zip(axes, (False, True)):
        plotted = False
        for optimizer in METHODS:
            xs, means, lower, upper = [], [], [], []
            for lr in rates(study, optimizer):
                if formal:
                    group = study["runs"].loc[lambda d: d.optimizer.eq(optimizer) & d.lr.eq(lr)]
                    samples = group.selection_score.dropna().to_numpy()
                elif PASS1 in metrics:
                    group = metrics.loc[metrics.optimizer.eq(optimizer) & metrics.lr.eq(lr) & metrics.step.eq(checkpoint)]
                    samples = group[PASS1].dropna().to_numpy()
                else:
                    samples = np.array([])
                if len(samples):
                    axis.scatter(lr * np.geomspace(.975, 1.025, len(samples)), samples * 100,
                                 s=9, color=COLORS[optimizer], alpha=.45, linewidths=0)
                    plotted = True
                if len(samples) == 3:
                    xs.append(lr); means.append(samples.mean()*100)
                    lower.append(samples.min()*100); upper.append(samples.max()*100)
            if xs:
                axis.plot(xs, means, color=COLORS[optimizer], marker=MARKERS[optimizer],
                          markerfacecolor="white", markeredgewidth=.85, label=LABELS[optimizer])
                axis.fill_between(xs, lower, upper, color=COLORS[optimizer], alpha=.15, linewidth=0)
            if formal and optimizer in winners:
                best = winners[optimizer]
                axis.plot(best["lr"], best["mean_score"]*100, "*", color=COLORS[optimizer], ms=8)
        rate_axis(axis, all_rates)
        axis.set_xlim(min(all_rates)/1.3, max(all_rates)*1.3)
        axis.set_ylabel(r"Development pass@1 (\%)")
        axis.set_title(rf"Live checkpoint: $t={checkpoint}$" if not formal else r"Selection score: mean of $t=100,200$")
        axis.set_ylim(bottom=0)
        if not plotted:
            empty(axis, "Awaiting evaluations" if not formal else "Awaiting steps 100 and 200")
    handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], markerfacecolor="white", label=LABELS[m]) for m in METHODS]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(.53, 1.01))
    return fig


def _curves(study, optimizer, lr, metric, x, ema=None):
    frame = study["metrics"]
    if metric not in frame:
        return []
    part = frame.loc[frame.optimizer.eq(optimizer) & frame.lr.eq(lr) & frame[metric].notna()].copy()
    if metric not in (PASS1, PASS4):
        part = part.loc[part.step.gt(0)]
    if x == "generated_tokens_cumulative":
        part = part.loc[part.complete_token_trace]
    curves = []
    for seed, group in part.groupby("seed"):
        group = group.sort_values("step")
        values = group[metric].astype(float)
        if ema is not None:
            values = values.ewm(alpha=ema, adjust=False).mean()
        curves.append((int(seed), group[x].to_numpy(float), values.to_numpy(float)))
    return curves


def aligned(curves, *, interpolate=False):
    """Averages always use all three seeds on their common support."""
    if len(curves) != 3:
        return None
    if interpolate:
        if any(len(x) < 2 for _, x, _ in curves):
            return None
        lo, hi = max(x.min() for _, x, _ in curves), min(x.max() for _, x, _ in curves)
        if hi <= lo:
            return None
        grid = np.linspace(lo, hi, 150)
        values = np.stack([np.interp(grid, x, y) for _, x, y in curves])
    else:
        grid = np.array(sorted(set.intersection(*(set(x) for _, x, _ in curves))))
        if not len(grid):
            return None
        values = np.stack([pd.Series(y, index=x).loc[grid].to_numpy() for _, x, y in curves])
    return grid, values.mean(0), values.min(0), values.max(0)


def _draw(axis, curves, color, label, *, scale=1, xscale=1, interpolate=False, marker=None):
    result = aligned(curves, interpolate=interpolate)
    for _, x, y in curves:
        axis.plot(x/xscale, y*scale, color=color, lw=.65, alpha=.22, linestyle=":" if result is None else "-",
                  marker=marker, markersize=2)
    if result is not None:
        x, mean, low, high = result
        axis.plot(x/xscale, mean*scale, color=color, label=label, zorder=3,
                  marker=None if interpolate else marker, markerfacecolor="white")
        axis.fill_between(x/xscale, low*scale, high*scale, color=color, alpha=.14, linewidth=0)
    elif curves:
        axis.plot([], [], color=color, linestyle=":", label=label)
    return bool(curves)


def plot_learning(study, *, metric=PASS1, x="step", ema=None):
    fig, axes = pair(height=3.4, sharey=True)
    percent = metric in (PASS1, PASS4, "critic/score/mean")
    ylabel = r"Development pass@1 (\%)" if metric == PASS1 else r"Development pass@4 (\%)" if metric == PASS4 else r"Training solution success (\%)"
    xlabel = {"step": "GRPO updates", "generated_tokens_cumulative": "Generated model tokens (millions)",
              "recorded_training_gpu_hours": "Recorded training GPU-hours"}[x]
    for axis, optimizer in zip(axes, METHODS):
        plotted = False
        for index, lr in enumerate(rates(study, optimizer)):
            curves = _curves(study, optimizer, lr, metric, x, ema)
            plotted |= _draw(axis, curves, RATE_COLORS[index], scientific(lr), scale=100 if percent else 1,
                             xscale=1e6 if x == "generated_tokens_cumulative" else 1, interpolate=x != "step",
                             marker="o" if metric in (PASS1, PASS4) else None)
        axis.set(xlabel=xlabel, ylabel=ylabel, title=LABELS[optimizer])
        axis.set_ylim(bottom=0)
        axis.set_xlim(left=0, right=200 if x == "step" else None)
        if plotted:
            axis.legend(loc="lower center", bbox_to_anchor=(.5, 1.15), ncol=3, fontsize=6.8,
                        columnspacing=.8, handlelength=1.4, handletextpad=.35)
        else:
            empty(axis)
    return fig


def plot_timing(study):
    fig, axes = pair(height=3.1, sharey=True)
    runs = study["runs"]
    hardware = sorted(runs.loc[runs.hardware.ne("unknown"), "hardware"].unique())
    hardware_colors = dict(zip(hardware, RATE_COLORS))
    for axis, optimizer in zip(axes, METHODS):
        plotted = False
        for kind in hardware:
            group = runs.loc[runs.optimizer.eq(optimizer) & runs.hardware.eq(kind)].dropna(subset=["median_cycle_seconds"])
            if len(group):
                axis.scatter(group.lr, group.median_cycle_seconds, s=17, color=hardware_colors[kind],
                             marker=MARKERS[optimizer], facecolors="none", label=kind)
                plotted = True
        rate_axis(axis, rates(study, optimizer))
        axis.set(ylabel="Median seconds per update", title=LABELS[optimizer])
        axis.set_ylim(bottom=0)
        if plotted:
            axis.legend(loc="lower center", bbox_to_anchor=(.5, 1.1), fontsize=7)
        else:
            empty(axis)
    return fig


def plot_diagnostics(study, optimizer, *, ema=.05):
    specifications = [
        ("actor/kl_loss", "Reference KL penalty"),
        ("actor/grad_norm", "Pre-clipping\ngradient norm"),
        ("diagnostics/update_norm", "Parameter update norm"),
        ("gradient_study/mixed_group_fraction", "Mixed-reward\ngroup fraction"),
        ("response_length/mean", "Mean response length"),
        ("rollout_corr/rollout_neg_log_prob_mean", "Sampled-token\nsurprisal"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.14, 4.45))
    fig.subplots_adjust(left=.09, right=.985, bottom=.12, top=.79, wspace=.42, hspace=.56)
    handles = []
    for index, lr in enumerate(rates(study, optimizer)):
        handles.append(Line2D([], [], color=RATE_COLORS[index], label=scientific(lr)))
    for axis, (metric, label) in zip(axes.flat, specifications):
        plotted = False
        for index, lr in enumerate(rates(study, optimizer)):
            curves = _curves(study, optimizer, lr, metric, "step", ema)
            plotted |= _draw(axis, curves, RATE_COLORS[index], scientific(lr))
        axis.set(xlabel="GRPO updates", ylabel=label, xlim=(0, 200))
        axis.tick_params(length=2.5)
        if not plotted:
            empty(axis, "Awaiting diagnostic flush" if metric.startswith("diagnostics/") else "No observations yet")
    fig.suptitle(LABELS[optimizer], y=.99, fontsize=10)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .95), ncol=6, fontsize=7.2)
    return fig


def export_tables(study, summary, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    study["runs"].to_csv(directory / "runs.csv", index=False)
    summary.to_csv(directory / "lr_summary.csv", index=False)
    study["metrics"].to_csv(directory / "metrics.csv", index=False)
    provenance = {key: study[key] for key in ("snapshot_utc", "manifest_sha256", "metrics_sha256", "warnings")}
    provenance.update(source_sha256=study["manifest"]["source_sha256"],
                      selection_steps=study["manifest"]["selection_steps"],
                      selection_metric=study["manifest"]["selection_metric"],
                      selected=selected_rates(study, summary),
                      bands="minimum to maximum across all three seeds; not confidence intervals",
                      timing="Recorded training cycles exclude development evaluation; not Slurm allocation billing")
    (directory / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
