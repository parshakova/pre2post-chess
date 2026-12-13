"""Sequential, rate-limited downloads for the shared cluster internet link."""

import hashlib
from pathlib import Path
import subprocess


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url, target, expected_sha256=None, expected_size=None):
    target = Path(target)
    if target.is_file() and (expected_size is None or target.stat().st_size == expected_size):
        if expected_sha256 is not None and sha256(target) == expected_sha256:
            return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".download")
    # curl's 100M means 100 MiB/s, below 1 Gbit/s. Only one transfer at a time.
    subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                    "--connect-timeout", "30", "--limit-rate", "100M", "--output", str(temporary), url],
                   check=True)
    if expected_size is not None and temporary.stat().st_size != expected_size:
        raise ValueError(f"Downloaded size mismatch: {target.name}")
    if expected_sha256 is not None and sha256(temporary) != expected_sha256:
        raise ValueError(f"Downloaded checksum mismatch: {target.name}")
    temporary.replace(target)
    return target
