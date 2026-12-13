#!/usr/bin/env bash
set -euo pipefail
study_python="${1:-python3.11}"
flash_wheel="${FLASH_ATTN_WHEEL:-https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl}"
package_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
study_env="${2:-$package_root/.venv}"
"$study_python" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Use Python 3.11"'
if [[ ! -x "$study_env/bin/python" ]]; then
  "$study_python" -m venv "$study_env"
fi
"$study_env/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Existing environment must use Python 3.11"'
export UV_CONCURRENT_DOWNLOADS=1
export UV_CACHE_DIR="${TMPDIR:-/tmp}/chess-gradient-uv"
export PYTHONPATH="$package_root${PYTHONPATH:+:$PYTHONPATH}"
wheelhouse="${GRADIENT_STUDY_WHEELHOUSE:-${TMPDIR:-/tmp}/chess-gradient-wheels}"
# Small bootstrap packages only; all bulk artifacts use rate-limited curl.
uv pip install --python "$study_env/bin/python" packaging==24.2
"$study_env/bin/python" -m gradient_study.fetch_environment --lock "$package_root/gradient_study/pylock.toml" --directory "$wheelhouse"
uv pip install --python "$study_env/bin/python" --no-index --find-links "$wheelhouse" setuptools==75.8.2 wheel==0.45.1
uv pip install --python "$study_env/bin/python" --no-index --find-links "$wheelhouse" --no-build-isolation -r "$wheelhouse/requirements.lock.txt"
uv pip install --python "$study_env/bin/python" --no-deps --no-build-isolation -e "$package_root"
flash_path="$wheelhouse/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
if [[ ! -f "$flash_path" ]]; then
  "$study_env/bin/python" -c 'from gradient_study.downloads import download_file; import sys; download_file(sys.argv[1], sys.argv[2])' "$flash_wheel" "$flash_path"
fi
uv pip install --python "$study_env/bin/python" --no-deps "$flash_path"
uv pip check --python "$study_env/bin/python"
"$study_env/bin/python" -c 'import torch, transformers, vllm, flash_attn; print(torch.__version__, transformers.__version__, vllm.__version__, flash_attn.__version__)'
