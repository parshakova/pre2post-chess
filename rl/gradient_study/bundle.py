import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def gpu_tokens(value):
    tokens = [token.strip() for token in value.split(",") if token.strip()]
    if len(tokens) != 4 or len(set(tokens)) != 4:
        raise ValueError("Expected exactly four distinct Slurm CUDA_VISIBLE_DEVICES tokens")
    return tokens


def bundle_commands(manifest_path, index, tokens, python=sys.executable):
    manifest = json.loads(Path(manifest_path).read_text())
    if not 0 <= index < manifest["bundles"]:
        raise ValueError("Bundle index outside manifest")
    commands = []
    for slot, trial in enumerate(manifest["trials"][index * 4:(index + 1) * 4]):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=tokens[slot],
                   PYTHONPATH=str(Path(manifest["source"]) / "rl"),
                   GRADIENT_STUDY_STOP_FILE=f"/tmp/gs-stop-{os.getpid()}-{slot}",
                   HF_HOME=str(Path(manifest["root"]) / "cache/huggingface"),
                   XDG_CACHE_HOME=f"/tmp/gs-cache-{os.getpid()}-{slot}",
                   VLLM_CACHE_ROOT=f"/tmp/gs-vllm-{os.getpid()}-{slot}",
                   TRITON_CACHE_DIR=f"/tmp/gs-triton-{os.getpid()}-{slot}",
                   TORCHINDUCTOR_CACHE_DIR=f"/tmp/gs-inductor-{os.getpid()}-{slot}",
                   OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1",
                   TOKENIZERS_PARALLELISM="false")
        for key in ["RAY_ADDRESS", "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"]:
            env.pop(key, None)
        command = [python, "-m", "gradient_study.run", "--manifest", str(Path(manifest_path).resolve()),
                   "--trial-id", trial["id"]]
        commands.append((trial, command, env))
    return commands


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.dry_run and not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Execute GPU bundles inside an approved Slurm allocation")
    tokens = gpu_tokens(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    commands = bundle_commands(args.manifest, args.index, tokens)
    if args.dry_run:
        for trial, command, env in commands:
            print(json.dumps(dict(trial=trial["id"], gpu=env["CUDA_VISIBLE_DEVICES"], command=command)))
        return
    processes, handles = [], []

    def stop(*_):
        for _, _, env in commands:
            Path(env["GRADIENT_STUDY_STOP_FILE"]).touch()

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        for trial, command, env in commands:
            output = Path(trial["output"])
            output.mkdir(parents=True, exist_ok=True)
            result = output / "result.json"
            if result.exists() and json.loads(result.read_text()).get("completed"):
                continue
            log = (output / f"worker-{os.environ['SLURM_JOB_ID']}-{time.time_ns()}.log").open("w")
            handles.append(log)
            processes.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
        codes = [p.wait() for p in processes]
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            if process.poll() is None:
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for handle in handles:
            handle.close()
    if any(code not in (0, 75) for code in codes):
        sys.exit(1)
    if 75 in codes:
        sys.exit(75)


if __name__ == "__main__":
    main()
