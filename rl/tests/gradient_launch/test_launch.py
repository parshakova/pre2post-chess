from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess

import pytest

from gradient_launch import manage
from gradient_launch.pool import claim, finish, initialize, write_json
from gradient_launch.worker import trial_command, visible_gpus


@pytest.fixture
def manifest(tmp_path):
    source = Path(__file__).resolve().parents[3]
    value = dict(source=str(source), source_sha256="fixture", root=str(tmp_path), bundles=9,
                 trials=[dict(id=f"trial_{i}", output=str(tmp_path / "runs" / str(i))) for i in range(36)])
    path = tmp_path / "manifest.json"
    write_json(path, value)
    return path


def consume(path, owner):
    taken = []
    while True:
        entry = claim(path, owner)
        if entry is None:
            return taken
        finish(path, entry["index"], owner, 0)
        taken.append(entry["index"])


def test_workers_on_both_partitions_claim_each_trial_once(manifest, tmp_path):
    pool_path = tmp_path / "pool.json"
    initialize(pool_path, manifest)
    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(consume, pool_path, f"partition_worker_{i}") for i in range(8)]
        indices = [index for future in futures for index in future.result()]
    assert sorted(indices) == list(range(36))
    assert all(x["state"] == "completed" for x in json.loads(pool_path.read_text())["trials"])


def test_existing_outputs_and_external_jobs_are_not_duplicated(manifest, tmp_path):
    (tmp_path / "runs/8").mkdir(parents=True)
    pool_path = tmp_path / "pool.json"
    pool = initialize(pool_path, manifest, excluded=range(8))
    assert {x["index"] for x in pool["trials"]} == set(range(9, 36))
    # A legacy job starts after pool preparation: its output still protects it.
    (tmp_path / "runs/9").mkdir()
    entry = claim(pool_path, "gpu_owner")
    assert entry["index"] == 10
    with pytest.raises(ValueError, match="claiming worker"):
        finish(pool_path, 10, "other_owner", 0)
    finish(pool_path, 10, "gpu_owner", 1)
    assert json.loads(pool_path.read_text())["trials"][0]["state"] == "external"
    assert 10 not in consume(pool_path, "next_owner")


def test_single_gpu_selects_correct_original_trial_and_device(manifest):
    trial, command, environment = trial_command(manifest, 23, "GPU-allocated", "/venv/bin/python")
    assert trial["id"] == "trial_23"
    assert command[-1] == "trial_23"
    assert command[0] == "/venv/bin/python"
    assert environment["CUDA_VISIBLE_DEVICES"] == "GPU-allocated"
    assert environment["VLLM_CACHE_ROOT"].startswith("/tmp/")
    assert visible_gpus("GPU-allocated", 1) == ["GPU-allocated"]
    with pytest.raises(ValueError):
        visible_gpus("0,1", 1)


def test_partition_limits_include_existing_allocations():
    rows = [dict(job="old_0", state="RUNNING", partition="gpuxl", gpus=8),
            dict(job="other", state="RUNNING", partition="gpu", gpus=3)]
    budget = manage.resources(rows, remaining=28)
    assert budget["gpuxl_jobs"] == 7
    assert budget["gpuxl_concurrency"] == 6
    assert budget["gpu_jobs"] == 13
    assert 8 + budget["gpuxl_concurrency"] * 4 <= 32
    assert 3 + budget["gpu_jobs"] <= 16


def test_slurm_gpu_accounting_reads_typed_and_untyped_resources(monkeypatch):
    monkeypatch.setattr(manage, "slurm", lambda _: (
        "100_0| RUNNING |gpuxl|gres/gpu:4|1\n"
        "101_0|RUNNING|gpu|gres/gpu:h100_pcie:1|1\n"
        "102_0|PENDING|gpu|gres/gpu:1|1\n"))
    rows = manage.jobs()
    assert [row["gpus"] for row in rows] == [4, 1, 1]
    assert manage.resources(rows, 28)["gpu_jobs"] == 15


def test_worker_reuses_same_gpu_for_multiple_trials(manifest, tmp_path, monkeypatch):
    import sys
    from gradient_launch import worker

    pool_path = tmp_path / "pool.json"
    initialize(pool_path, manifest, excluded=range(3, 36))
    monkeypatch.setenv("SLURM_JOB_ID", "100")
    monkeypatch.setattr(worker.signal, "signal", lambda *_: None)
    trials = json.loads(manifest.read_text())["trials"]

    def command(path, index, token, python):
        trial = trials[index]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=token,
                   GRADIENT_STUDY_STOP_FILE=str(tmp_path / f"stop_{index}"))
        code = ("import os,json,sys,pathlib; assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-one'; "
                "pathlib.Path(sys.argv[1]).write_text(json.dumps({'completed':True}))")
        return trial, [sys.executable, "-c", code, str(Path(trial["output"]) / "result.json")], env

    monkeypatch.setattr(worker, "trial_command", command)
    assert worker.slot(pool_path, "GPU-one") == 0
    entries = json.loads(pool_path.read_text())["trials"]
    assert len(entries) == 3 and all(entry["state"] == "completed" for entry in entries)


def test_migration_preserves_job_that_started_during_cancellation(manifest, tmp_path, monkeypatch):
    from gradient_study import study

    monkeypatch.setattr(study, "source_fingerprint", lambda _: "fixture")
    directory = tmp_path / "launch"
    directory.mkdir()
    plan = dict(source=json.loads(manifest.read_text())["source"], source_sha256="fixture",
                launcher_sha256=manage.launcher_fingerprint(), manifest=str(manifest),
                directory=str(directory), legacy_array="100", gpuxl_gpu_limit=32, gpu_gpu_limit=16,
                python="/venv/bin/python", wall_time="12:00:00", constraint="h100")
    plan_path = directory / "plan.json"
    write_json(plan_path, plan)
    before = [dict(job=f"100_{i}", state="RUNNING" if i < 2 else "PENDING", partition="gpuxl", gpus=4)
              for i in range(9)]
    after = [dict(job=f"100_{i}", state="RUNNING", partition="gpuxl", gpus=4) for i in range(3)]
    snapshots = iter((before, after))
    monkeypatch.setattr(manage, "jobs", lambda: next(snapshots))
    calls = []

    def fake_slurm(command):
        calls.append(command)
        return str(200 + len(calls)) if command[0] == "sbatch" else ""

    monkeypatch.setattr(manage, "slurm", fake_slurm)
    monkeypatch.setattr(manage, "wait_for_slurm_slot", lambda: None)
    receipt = manage.execute(plan_path, background_watch=False)
    assert calls[0][:2] == ["scancel", "--state=PENDING"]
    assert "100_0" not in calls[0] and "100_1" not in calls[0]
    pool = json.loads(Path(receipt["pool"]).read_text())
    assert {x["index"] for x in pool["trials"]} == set(range(12, 36))
    assert len(receipt["arrays"]) == 2
    assert "--array=0-5%5" in calls[1]
    assert "--array=0-15%16" in calls[2]
    assert all(command[-1] == "/venv/bin/python" for command in calls[1:])
    with pytest.raises(FileExistsError):
        manage.execute(plan_path, background_watch=False)


def test_second_partition_does_not_request_already_claimed_slots(manifest, tmp_path, monkeypatch):
    from gradient_study import study

    monkeypatch.setattr(study, "source_fingerprint", lambda _: "fixture")
    monkeypatch.setattr(manage, "wait_for_slurm_slot", lambda: None)
    monkeypatch.setattr(manage, "jobs", lambda: [])
    directory = tmp_path / "adaptive"
    directory.mkdir()
    path = directory / "plan.json"
    write_json(path, dict(source=json.loads(manifest.read_text())["source"], source_sha256="fixture",
        launcher_sha256=manage.launcher_fingerprint(), manifest=str(manifest), directory=str(directory),
        legacy_array="100", gpuxl_gpu_limit=32, gpu_gpu_limit=16, python="/venv/bin/python",
        wall_time="12:00:00", constraint="h100"))
    calls = []

    def submit(command):
        calls.append(command)
        if len(calls) == 1:
            for i in range(32):
                assert claim(directory / "pool.json", f"gpuxl_{i}") is not None
        return str(200 + len(calls))

    monkeypatch.setattr(manage, "slurm", submit)
    manage.execute(path, background_watch=False)
    assert "--array=0-3%4" in calls[1]


def test_watcher_cancels_only_its_pending_workers(tmp_path, monkeypatch):
    pool_path, receipt_path = tmp_path / "pool.json", tmp_path / "submission.json"
    write_json(pool_path, dict(trials=[dict(state="running")]))
    write_json(receipt_path, dict(pool=str(pool_path), arrays=[dict(job="200")], watch_pid=123))
    monkeypatch.setattr(manage, "jobs", lambda: [
        dict(job="200_0", state="RUNNING"), dict(job="200_1", state="PENDING"),
        dict(job="other_0", state="PENDING")])
    calls = []
    monkeypatch.setattr(manage, "slurm", lambda command: calls.append(command))
    manage.watch(receipt_path)
    assert calls == [["scancel", "--state=PENDING", "200_1"]]
    assert json.loads(receipt_path.read_text())["watch_pid"] == 123


@pytest.mark.parametrize("partition,gpus,cpus,memory", [("gpu", 1, 8, 64), ("gpuxl", 4, 32, 256)])
def test_slurm_script_resources_and_syntax(partition, gpus, cpus, memory):
    root = Path(__file__).resolve().parents[3]
    path = root / f"rl/gradient_launch/slurm/run_{partition}.sh"
    subprocess.run(["bash", "-n", str(path)], check=True)
    script = path.read_text()
    for value in (f"--partition={partition}", f"--gpus-per-node={gpus}",
                  f"--cpus-per-task={cpus}", f"--mem={memory}G", "--constraint=h100"):
        assert value in script
    assert subprocess.run(["bash", str(path)], capture_output=True).returncode == 2
