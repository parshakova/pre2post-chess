import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .pool import claim, finish, write_json


def visible_gpus(value, expected):
    tokens = [x.strip() for x in value.split(",") if x.strip()]
    if len(tokens) != expected or len(set(tokens)) != expected:
        raise ValueError(f"Expected {expected} distinct allocated CUDA devices, got {value!r}")
    return tokens


def trial_command(manifest_path, index, token, python):
    from gradient_study.bundle import bundle_commands

    # Reuse the exact study environment; only this selected trial is launched.
    commands = bundle_commands(manifest_path, index // 4, [token] * 4, python=python)
    return commands[index % 4]


def slot(pool_path, token):
    pool = json.loads(pool_path.read_text())
    owner = f"{os.environ['SLURM_JOB_ID']}:{os.environ.get('SLURM_ARRAY_TASK_ID', '0')}:{os.getpid()}"
    stopping, stop_file, child = False, None, None

    def stop(*_):
        nonlocal stopping
        stopping = True
        if stop_file is not None:
            stop_file.touch()

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    failure = 0
    while not stopping:
        entry = claim(pool_path, owner)
        if entry is None:
            break
        code = 1
        try:
            trial, command, env = trial_command(pool["manifest"], entry["index"], token, sys.executable)
            stop_file = Path(env["GRADIENT_STUDY_STOP_FILE"])
            stop_file.unlink(missing_ok=True)
            if stopping:
                code = 75
            else:
                output = Path(trial["output"])
                output.mkdir(parents=True, exist_ok=True)
                attempt = f"{time.time_ns()}_{os.getpid()}"
                write_json(output / f"allocation_{attempt}.json", dict(owner=owner, gpu_token=token,
                    partition=os.environ.get("SLURM_JOB_PARTITION"), node=os.environ.get("SLURMD_NODENAME"),
                    pool=str(pool_path), source_sha256=pool["source_sha256"]))
                with (output / f"worker-{os.environ['SLURM_JOB_ID']}-{attempt}.log").open("w") as log:
                    child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                    code = child.wait()
                result = output / "result.json"
                if code == 0 and (not result.exists() or not json.loads(result.read_text()).get("completed")):
                    code = 1
        finally:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            finish(pool_path, entry["index"], owner, code)
            stop_file, child = None, None
        if code:
            failure = code
    return failure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--gpus", type=int, choices=[1, 4])
    parser.add_argument("--slot-token")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Workers require an approved Slurm allocation")
    if args.slot_token is not None:
        sys.exit(slot(args.pool, args.slot_token))
    if args.gpus is None:
        parser.error("Specify --gpus")
    tokens = visible_gpus(os.environ.get("CUDA_VISIBLE_DEVICES", ""), args.gpus)
    processes = []

    def stop(*_):
        for child in processes:
            if child.poll() is None:
                child.send_signal(signal.SIGUSR1)

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        for token in tokens:
            processes.append(subprocess.Popen([sys.executable, "-m", "gradient_launch.worker",
                "--pool", str(args.pool), "--slot-token", token]))
        codes = [child.wait() for child in processes]
    finally:
        stop()
        for child in processes:
            if child.poll() is None:
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    sys.exit(1 if any(code not in (0, 75) for code in codes) else 75 if 75 in codes else 0)


if __name__ == "__main__":
    main()
