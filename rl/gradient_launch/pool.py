import contextlib
import fcntl
import json
import os
from pathlib import Path
import time


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def initialize(path, manifest_path, excluded=()):
    path, manifest_path = Path(path), Path(manifest_path).resolve()
    if path.exists():
        raise FileExistsError(f"Pool already exists: {path}")
    manifest = json.loads(manifest_path.read_text())
    excluded = set(excluded)
    trials = []
    for index, trial in enumerate(manifest["trials"]):
        # Existing trials belong to the previous launcher. Never duplicate them.
        if index in excluded or Path(trial["output"]).exists():
            continue
        trials.append(dict(index=index, id=trial["id"], state="pending"))
    if not trials:
        raise ValueError("No unstarted trials remain")
    value = dict(version=1, manifest=str(manifest_path), source=manifest["source"],
                 source_sha256=manifest["source_sha256"], trials=trials)
    write_json(path, value)
    return value


@contextlib.contextmanager
def locked(path):
    path = Path(path)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        value = json.loads(path.read_text())
        try:
            yield value
        finally:
            write_json(path, value)
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def claim(path, owner):
    with locked(path) as pool:
        manifest = json.loads(Path(pool["manifest"]).read_text())
        for entry in pool["trials"]:
            if entry["state"] != "pending":
                continue
            output = Path(manifest["trials"][entry["index"]]["output"])
            if output.exists():
                entry.update(state="external", note="Output appeared outside this pool")
                continue
            entry.update(state="running", owner=owner, started_unix=time.time())
            return dict(entry)
    return None


def finish(path, index, owner, code):
    with locked(path) as pool:
        entry = next(x for x in pool["trials"] if x["index"] == index)
        if entry.get("owner") != owner or entry["state"] != "running":
            raise ValueError("Only the claiming worker can finish a trial")
        entry.update(state="completed" if code == 0 else "interrupted" if code == 75 else "failed",
                     exit_code=code, finished_unix=time.time())
