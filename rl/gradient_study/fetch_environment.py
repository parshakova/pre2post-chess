"""Fetch compatible artifacts from a uv pylock, capped below 1 Gbit/s."""

import argparse
from pathlib import Path
import tomllib
from urllib.parse import unquote, urlparse

from packaging.markers import Marker
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

from .downloads import download_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    supported = {tag: index for index, tag in enumerate(sys_tags())}
    requirements = []
    for package in tomllib.loads(args.lock.read_text())["packages"]:
        if package.get("marker") and not Marker(package["marker"]).evaluate():
            continue
        wheels = []
        for artifact in package.get("wheels", []):
            filename = unquote(Path(urlparse(artifact["url"]).path).name)
            tags = parse_wheel_filename(filename)[3]
            priority = min((supported[tag] for tag in tags if tag in supported), default=None)
            if priority is not None:
                wheels.append((priority, artifact))
        artifact = min(wheels, key=lambda item: item[0])[1] if wheels else package.get("sdist")
        if artifact is None:
            raise ValueError(f"No compatible artifact for {package['name']}")
        filename = unquote(Path(urlparse(artifact["url"]).path).name)
        print(f"Fetching {package['name']}=={package['version']}", flush=True)
        download_file(artifact["url"], args.directory / filename,
                      artifact["hashes"]["sha256"], artifact.get("size"))
        requirements.append(f"{package['name']}=={package['version']}")
    (args.directory / "requirements.lock.txt").write_text("\n".join(requirements) + "\n")


if __name__ == "__main__":
    main()
