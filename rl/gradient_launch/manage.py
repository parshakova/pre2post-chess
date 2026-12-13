"""Prepare or explicitly execute migration to a shared two-partition work pool."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .pool import initialize, locked, write_json

LAST_SLURM_CALL = 0.0
ALLOCATED_STATES = {"RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "RESIZING"}


def wait_for_slurm_slot():
    delay = 30 - (time.time() - LAST_SLURM_CALL)
    if delay > 0:
        time.sleep(delay)


def slurm(arguments):
    global LAST_SLURM_CALL
    wait_for_slurm_slot()
    LAST_SLURM_CALL = time.time()
    result = subprocess.run(arguments, text=True, capture_output=True, timeout=30)
    if result.returncode:
        raise RuntimeError(f"{arguments[0]} failed: {result.stderr.strip()}")
    return result.stdout


def launcher_fingerprint():
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ("__init__.py", "pool.py", "worker.py", "manage.py", "slurm/run_gpuxl.sh", "slurm/run_gpu.sh"):
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def jobs():
    output = slurm(["squeue", "--array", "-u", os.environ["USER"], "-h", "-o", "%i|%T|%P|%b|%D"])
    rows = []
    for line in output.splitlines():
        job, state, partition, resources, nodes = [value.strip() for value in line.split("|")]
        matches = re.findall(r"(?:^|,)gres/gpu(?::[^,:]+)?:([0-9]+)(?=,|$)", resources)
        if state in ALLOCATED_STATES and partition in {"gpu", "gpuxl"} and not matches:
            raise ValueError(f"Cannot determine GPU allocation for job {job}: {resources}")
        rows.append(dict(job=job, state=state, partition=partition,
                         gpus=sum(map(int, matches)) * int(nodes)))
    return rows


def legacy_index(job, array):
    match = re.fullmatch(re.escape(str(array)) + r"_([0-9]+)", job)
    return int(match[1]) if match else None


def resources(rows, remaining, gpuxl_limit=32, gpu_limit=16):
    allocated = {partition: sum(row["gpus"] for row in rows
                               if row["partition"] == partition and row["state"] in ALLOCATED_STATES)
                 for partition in ("gpuxl", "gpu")}
    return dict(gpuxl_jobs=math.ceil(remaining / 4),
                gpuxl_concurrency=min(math.ceil(remaining / 4), max(0, gpuxl_limit - allocated["gpuxl"]) // 4),
                gpu_jobs=min(remaining, max(0, gpu_limit - allocated["gpu"])),
                existing_gpu_allocation=allocated)


def prepare(manifest_path, directory, legacy_array):
    from gradient_study.study import source_fingerprint

    manifest_path, directory = Path(manifest_path).resolve(), Path(directory).resolve()
    manifest = json.loads(manifest_path.read_text())
    if source_fingerprint(manifest["source"]) != manifest["source_sha256"]:
        raise ValueError("Training source no longer matches the running sweep")
    plan = dict(version=1, manifest=str(manifest_path), directory=str(directory),
                source=manifest["source"], source_sha256=manifest["source_sha256"],
                launcher_sha256=launcher_fingerprint(), legacy_array=str(legacy_array),
                python=str(Path(sys.executable).absolute()), gpuxl_gpu_limit=32, gpu_gpu_limit=16,
                wall_time="12:00:00", constraint="h100")
    path = directory / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("A different plan already exists; choose a new launch directory")
    write_json(path, plan)
    return path, plan


def submission_command(plan, pool_path, partition, count, concurrency):
    directory = Path(plan["directory"])
    return ["sbatch", "--parsable", f"--array=0-{count-1}%{concurrency}",
            f"--time={plan['wall_time']}", f"--constraint={plan['constraint']}",
            f"--output={directory}/slurm/{partition}-%A_%a.out",
            f"--error={directory}/slurm/{partition}-%A_%a.err",
            str(Path(plan["source"]) / f"rl/gradient_launch/slurm/run_{partition}.sh"),
            str(pool_path), plan["python"]]


def execute(plan_path, background_watch=True):
    from gradient_study.study import source_fingerprint

    plan = json.loads(Path(plan_path).read_text())
    if launcher_fingerprint() != plan["launcher_sha256"]:
        raise ValueError("Launcher changed after plan preparation")
    if source_fingerprint(plan["source"]) != plan["source_sha256"]:
        raise ValueError("Training source changed after plan preparation")
    directory = Path(plan["directory"])
    receipt_path = directory / "submission.json"
    receipt = dict(plan=str(Path(plan_path).resolve()), status="migrating", arrays=[])
    # An exclusive receipt prevents accidental repeat submissions of this plan.
    with receipt_path.open("x") as handle:
        json.dump(receipt, handle)
    try:
        before = jobs()
        pending = [row["job"] for row in before
                   if legacy_index(row["job"], plan["legacy_array"]) is not None and row["state"] == "PENDING"]
        if pending:
            # A task that starts during this race is protected by --state=PENDING.
            slurm(["scancel", "--state=PENDING", *pending])
        after = jobs()
        survivors = [row for row in after if legacy_index(row["job"], plan["legacy_array"]) is not None]
        if any(row["state"] == "PENDING" for row in survivors):
            raise ValueError("Legacy pending tasks remain; refusing overlapping launchers")
        excluded = set()
        for row in before + after:
            index = legacy_index(row["job"], plan["legacy_array"])
            if index is not None and row["state"] != "PENDING":
                excluded.update(range(index * 4, index * 4 + 4))
        pool_path = directory / "pool.json"
        pool = initialize(pool_path, plan["manifest"], excluded)
        budget = resources(after, len(pool["trials"]), plan["gpuxl_gpu_limit"], plan["gpu_gpu_limit"])
        receipt.update(pool=str(pool_path), resources=budget, cancelled_pending=pending)
        (directory / "slurm").mkdir(exist_ok=True)
        if not budget["gpuxl_concurrency"] and not budget["gpu_jobs"]:
            raise ValueError("Your current allocations already occupy both approved GPU limits")
        for partition, count, concurrency in (
            ("gpuxl", budget["gpuxl_jobs"], budget["gpuxl_concurrency"]),
            ("gpu", budget["gpu_jobs"], budget["gpu_jobs"]),
        ):
            if not concurrency:
                continue
            if partition == "gpu":
                # The first array may already have claimed most/all work during
                # the required submission interval. Request only unclaimed slots.
                wait_for_slurm_slot()
                current_pool = json.loads(pool_path.read_text())
                count = concurrency = min(count, sum(entry["state"] == "pending"
                                                    for entry in current_pool["trials"]))
                if not count:
                    continue
            command = submission_command(plan, pool_path, partition, count, concurrency)
            output = slurm(command).strip()
            job = output.split(";")[0]
            if not job.isdigit():
                raise ValueError(f"Unexpected sbatch receipt: {output!r}")
            receipt["arrays"].append(dict(job=job, partition=partition, command=command))
            receipt.update(last_slurm_call=LAST_SLURM_CALL, status="submitted")
            write_json(receipt_path, receipt)
        if background_watch:
            env = dict(os.environ, PYTHONPATH=str(Path(plan["source"]) / "rl"))
            with (directory / "watch.log").open("a") as log:
                process = subprocess.Popen([plan["python"], "-m", "gradient_launch.manage", "watch",
                    "--receipt", str(receipt_path)], env=env, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
            with locked(receipt_path) as current:
                current["watch_pid"] = process.pid
            receipt = json.loads(receipt_path.read_text())
        else:
            write_json(receipt_path, receipt)
    except BaseException as error:
        receipt.update(status="error", error=str(error), last_slurm_call=LAST_SLURM_CALL)
        write_json(receipt_path, receipt)
        raise
    return receipt


def watch(receipt_path):
    global LAST_SLURM_CALL
    receipt_path = Path(receipt_path)
    receipt = json.loads(receipt_path.read_text())
    LAST_SLURM_CALL = receipt.get("last_slurm_call", time.time())
    last_check = time.time()
    array_ids = [array["job"] for array in receipt["arrays"]]
    while True:
        pool = json.loads(Path(receipt["pool"]).read_text())
        if not any(entry["state"] == "pending" for entry in pool["trials"]):
            # Cancel only this launcher's unused pending allocations, never its
            # running workers. Failed/interrupted trials require explicit review.
            unused = [row["job"] for row in jobs() if row["state"] == "PENDING"
                      and any(legacy_index(row["job"], array) is not None for array in array_ids)]
            if unused:
                slurm(["scancel", "--state=PENDING", *unused])
            with locked(receipt_path) as current:
                current.update(status="all_trials_claimed", cancelled_unused_pending=unused)
            return
        if time.time() - last_check >= 300:
            rows = jobs()
            last_check = time.time()
            if not any(legacy_index(row["job"], array) is not None for row in rows for array in array_ids):
                with locked(receipt_path) as current:
                    current.update(status="allocations_finished_with_unclaimed_trials")
                return
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--manifest", type=Path, required=True)
    prep.add_argument("--directory", type=Path, required=True)
    prep.add_argument("--legacy-array", required=True)
    run = sub.add_parser("execute", help="Only run after approving the two-partition allocation")
    run.add_argument("--plan", type=Path, required=True)
    monitor = sub.add_parser("watch")
    monitor.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        path, plan = prepare(args.manifest, args.directory, args.legacy_array)
        print(json.dumps(dict(plan=str(path), resources=dict(gpuxl="4 GPUs, 32 CPUs, 256 GiB per job; total cap 32 GPUs",
            gpu="1 H100, 8 CPUs, 64 GiB per job; total cap 16 GPUs"),
            action="Preserve running jobs; cancel only legacy pending tasks; submit two shared-pool arrays"), indent=2))
    elif args.command == "execute":
        print(json.dumps(execute(args.plan), indent=2))
    else:
        watch(args.receipt)


if __name__ == "__main__":
    main()
