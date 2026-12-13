import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import shlex

from .diagnostics import atomic_json
from .prepare import MODEL_NAME, file_sha


ADAM_RATES = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4]
MUON_RATES = [5 * rate for rate in ADAM_RATES]
TUNING_SEEDS = [101, 202, 303]
MAIN_SEEDS = [11, 22, 33]
DEV_METRIC = "evaluation/all/pass@1"


def source_fingerprint(source):
    source = Path(source)
    paths = list((source / "rl/gradient_study").glob("*.py"))
    paths += list((source / "rl/gradient_study/slurm").glob("*.sh"))
    paths += [source / "rl/gradient_study/requirements.txt", source / "rl/gradient_study/pylock.toml",
              source / "rl/gradient_study/setup_env.sh"]
    paths += [source / "rl" / p for p in [
        "verl/workers/fsdp_workers.py", "verl/workers/actor/dp_actor.py",
        "verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py", "verl/trainer/ppo/ray_trainer.py",
        "verl/trainer/main_ppo.py", "verl/trainer/config/ppo_trainer.yaml", "verl/reward_function_multiturn.py",
    ]]
    digest = hashlib.sha256()
    for command in [["git", "-C", str(source), "rev-parse", "HEAD"],
                    ["git", "-C", str(source), "diff", "HEAD", "--", "rl", "llm_tokens"]]:
        digest.update(subprocess.run(command, check=True, capture_output=True, timeout=120).stdout)
    for path in sorted(paths):
        digest.update(str(path.relative_to(source)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def verify_data(root):
    path = Path(root) / "data/manifest.json"
    data = json.loads(path.read_text())
    expected = {split["path"]: split["sha256"] for split in data["splits"].values()}
    expected.update(data.get("checkpoint_sha256", {}))
    for file, checksum in expected.items():
        if file_sha(file) != checksum:
            raise ValueError(f"Data or starting checkpoint changed: {file}")
    return data


def make_manifest(root, source, stage, rates=None, seeds=None, selection=None, main_manifest=None,
                  probe_batches=128):
    root, source = Path(root).resolve(), Path(source).resolve()
    data_path = root / "data/manifest.json"
    if not data_path.is_file():
        raise ValueError("Prepare model and audited datasets before creating a run manifest")
    data = verify_data(root)
    model = root / "models" / MODEL_NAME
    config = json.loads((model / "config.json").read_text())
    if config.get("max_position_embeddings", 0) < 3072:
        raise ValueError("Checkpoint context must support at least 3072 tokens")
    if (config.get("hidden_size"), config.get("num_hidden_layers")) != (512, 6):
        raise ValueError("Expected the released 20M architecture: width 512, six layers")
    trials = []
    if stage in {"smoke", "sweep", "main"}:
        if stage == "smoke":
            rates = {"adamw": [1e-5], "muon": [5e-5]}
            seeds = [11]
            steps = 20
        elif stage == "sweep":
            rates = rates or {"adamw": ADAM_RATES, "muon": MUON_RATES}
            seeds = seeds or TUNING_SEEDS
            if len(seeds) != 3 or len(set(seeds)) != 3:
                raise ValueError("LR screening requires exactly three distinct tuning seeds")
            if set(seeds) & set(MAIN_SEEDS):
                raise ValueError("Tuning seeds must be disjoint from main seeds")
            if any(not 4 <= len(values) <= 8 or len(set(values)) != len(values) for values in rates.values()):
                raise ValueError("Use 4–8 distinct learning rates for each optimizer")
            steps = 200
        else:
            if selection is None:
                raise ValueError("Main runs require a completed development-set LR selection")
            chosen = json.loads(Path(selection).read_text())
            if chosen["data_sha256"] != file_sha(data_path):
                raise ValueError("LR selection uses different data")
            if chosen["source_sha256"] != source_fingerprint(source):
                raise ValueError("LR selection uses different source code")
            rates = {name: [value["lr"]] for name, value in chosen["selected"].items()}
            seeds, steps = MAIN_SEEDS, 2000
        for optimizer, values in rates.items():
            for lr in values:
                if not math.isfinite(lr) or lr <= 0:
                    raise ValueError("Learning rates must be finite and positive")
                for seed in seeds:
                    name = f"{optimizer}_lr{lr:.8g}_seed{seed}"
                    trials.append(dict(id=name, optimizer=optimizer, lr=lr, aux_lr=1e-5, seed=seed,
                                       mode="train", steps=steps, model=str(model), ref_model=str(model),
                                       train=data["splits"]["train"]["path"],
                                       output=str(root / "runs" / stage / name)))
        if stage == "smoke":
            for original in list(trials):
                trials.append(dict(original, id=original["id"] + "_full_length", kind="memory_smoke", steps=1,
                                   output=original["output"] + "_full_length"))
    elif stage in {"probes", "test"}:
        if probe_batches < 8:
            raise ValueError("Frozen probes require at least eight repeated batches")
        if main_manifest is None:
            raise ValueError("Probe generation requires --main-manifest")
        main = json.loads(Path(main_manifest).read_text())
        if main["data_sha256"] != file_sha(data_path) or main["source_sha256"] != source_fingerprint(source):
            raise ValueError("Training manifest does not match current data/source")
        if stage == "probes":
            trials.append(dict(id="shared_sft_step0", model=str(model), optimizer="adamw", source_step=0))
        for run in main["trials"]:
            for step in ([500, 2000] if stage == "probes" else [2000]):
                checkpoint = Path(run["output"]) / "checkpoints" / f"global_step_{step}" / "actor/huggingface"
                trials.append(dict(id=f"{run['id']}_step{step}", model=str(checkpoint),
                                   optimizer=run["optimizer"], source_step=step))
        for trial in trials:
            trial.update(mode="probe" if stage == "probes" else "evaluation", steps=probe_batches if stage == "probes" else 1,
                         seed=9001, lr=1e-5, aux_lr=1e-5, ref_model=str(model),
                         train=data["splits"]["fixed_prompts" if stage == "probes" else "train"]["path"],
                         output=str(root / stage / trial["id"]))
    else:
        raise ValueError(f"Unknown stage {stage}")
    return dict(version=1, stage=stage, root=str(root), source=str(source),
                source_sha256=source_fingerprint(source), data_sha256=file_sha(data_path),
                development=data["splits"]["development"]["path"], test=data["splits"]["test"]["path"],
                test_prompt_length=data.get("test_prompt_length", 512),
                trials=trials, bundles=math.ceil(len(trials) / 4),
                selection_metric=DEV_METRIC, selection_steps=[100, 200],
                batch=dict(prompts=64, responses=8, trajectories=512, accumulation=1),
                tuning_seeds=seeds if stage == "sweep" else TUNING_SEEDS, main_seeds=MAIN_SEEDS)


def read_metrics(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        values.setdefault(int(record["step"]), {}).update(record["metrics"])
    return values


def select_rates(manifest):
    if manifest["stage"] != "sweep":
        raise ValueError("Selection requires a sweep manifest")
    grouped = {}
    for trial in manifest["trials"]:
        metrics_path = Path(trial["output"]) / "metrics.jsonl"
        if not metrics_path.exists():
            raise ValueError(f"Missing metrics for {trial['id']}")
        metrics = read_metrics(metrics_path)
        scores = [metrics.get(step, {}).get(manifest["selection_metric"]) for step in manifest["selection_steps"]]
        if any(score is None or not math.isfinite(score) for score in scores):
            raise ValueError(f"Incomplete development evaluation for {trial['id']}")
        grouped.setdefault(trial["optimizer"], {}).setdefault(trial["lr"], []).append(sum(scores) / len(scores))
    summary, selected = {}, {}
    for optimizer, choices in grouped.items():
        summary[optimizer] = []
        for lr, scores in sorted(choices.items()):
            if len(scores) != 3:
                raise ValueError("Each LR must have exactly three completed seeds")
            mean = sum(scores) / 3
            std = math.sqrt(sum((x - mean)**2 for x in scores) / 2)
            summary[optimizer].append(dict(lr=lr, seed_scores=scores, mean=mean, std=std))
        winner = max(summary[optimizer], key=lambda row: (row["mean"], -row["lr"]))
        selected[optimizer] = dict(winner, grid_edge=winner["lr"] in [min(choices), max(choices)])
    return dict(selected=selected, summary=summary, metric=manifest["selection_metric"],
                selection_steps=manifest["selection_steps"], data_sha256=manifest["data_sha256"],
                source_sha256=manifest["source_sha256"])


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--root", type=Path, required=True)
    init.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[2])
    init.add_argument("--stage", choices=["smoke", "sweep", "main", "probes", "test"], required=True)
    init.add_argument("--adam-rates", type=float, nargs="+", default=ADAM_RATES)
    init.add_argument("--muon-rates", type=float, nargs="+", default=MUON_RATES)
    init.add_argument("--seeds", type=int, nargs=3, default=TUNING_SEEDS)
    init.add_argument("--selection", type=Path)
    init.add_argument("--main-manifest", type=Path)
    init.add_argument("--probe-batches", type=int, default=128)
    select = sub.add_parser("select")
    select.add_argument("--manifest", type=Path, required=True)
    select.add_argument("--output", type=Path, required=True)
    command = sub.add_parser("slurm-command")
    command.add_argument("--manifest", type=Path, required=True)
    command.add_argument("--python", type=Path, required=True)
    command.add_argument("--time", default="12:00:00")
    command.add_argument("--constraint", choices=["h100", "h200"], default="h100")
    args = parser.parse_args()
    if args.command == "slurm-command":
        manifest = json.loads(args.manifest.read_text())
        root = Path(manifest["root"])
        (root / "slurm").mkdir(exist_ok=True)
        print(shlex.join(["sbatch", f"--array=0-{manifest['bundles']-1}%1", f"--time={args.time}",
                          f"--constraint={args.constraint}",
                          f"--output={root}/slurm/%A_%a.out", f"--error={root}/slurm/%A_%a.err",
                          str(Path(manifest["source"]) / "rl/gradient_study/slurm/run_gpuxl.sh"),
                          str(args.manifest.resolve()), str(args.python.absolute())]))
    elif args.command == "select":
        result = select_rates(json.loads(args.manifest.read_text()))
        atomic_json(args.output, result)
        print(json.dumps(result, indent=2))
    else:
        manifest = make_manifest(args.root, args.source, args.stage,
                                 {"adamw": args.adam_rates, "muon": args.muon_rates}, args.seeds,
                                 args.selection, args.main_manifest, args.probe_batches)
        path = args.root / "manifests" / f"{args.stage}.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Manifest already exists with different settings; choose a new study root")
        atomic_json(path, manifest)
        (args.root / "slurm").mkdir(exist_ok=True)
        print(json.dumps(dict(manifest=str(path), trials=len(manifest["trials"]),
                              array=f"0-{manifest['bundles'] - 1}%1"), indent=2))


if __name__ == "__main__":
    main()
