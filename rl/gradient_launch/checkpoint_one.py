"""Prepare (never submit) one-update replays and their frozen probes."""
import argparse
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys

from gradient_study.study import source_fingerprint
from gradient_reports.properties import weight_checkpoint


def completed(trial):
    path = Path(trial['output']) / 'result.json'
    return path.exists() and json.loads(path.read_text()).get('completed', False)


def prepare(root):
    root = Path(root).resolve()
    main = json.loads((root / 'manifests/main.json').read_text())
    pilot = json.loads((root / 'manifests/probes.json').read_text())
    if source_fingerprint(main['source']) != main['source_sha256']:
        raise ValueError('Training source differs from the completed main study')
    runs, probes = [], []
    template = pilot['trials'][0]
    for original in main['trials']:
        trial = dict(original, steps=1,
                     output=str(root / 'runs/checkpoint1' / original['id']))
        runs.append(trial)
        model = Path(trial['output']) / 'checkpoints/global_step_1/actor/huggingface'
        probes.append(dict(template, id=original['id'] + '_step1', source_step=1,
                           model=str(model), optimizer=original['optimizer'],
                           output=str(root / 'probes' / (original['id'] + '_step1'))))
    for name, baseline, trials in [('checkpoint1_train', main, runs), ('probes_step1', pilot, probes)]:
        manifest = dict(baseline, trials=trials, bundles=2,
                        purpose='One-update replay of original main seeds, followed by 128 frozen batches')
        target = root / 'manifests' / (name + '.json')
        content = json.dumps(manifest, indent=2) + '\n'
        if target.exists() and target.read_text() != content:
            raise ValueError(f'Refusing to replace a different prepared manifest: {target}')
        target.write_text(content)
    source = Path(main['source'])
    python = source / 'rl/.venv/bin/python'
    q = shlex.quote
    worker = root / 'launch/checkpoint1/run_gpuxl.sh'
    worker.parent.mkdir(parents=True, exist_ok=True)
    worker.write_text(f'''#!/usr/bin/env bash
#SBATCH --account=ccm
#SBATCH --partition=gpuxl
#SBATCH --qos=gen
#SBATCH --constraint=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=03:00:00
#SBATCH --signal=B:USR1@600
set -euo pipefail
: "${{SLURM_JOB_ID:?Approved Slurm allocation required}}"
cd {q(str(source))}
export PYTHONPATH={q(str(source / 'rl'))} PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT RAY_ADDRESS
{q(str(python))} -m gradient_study.bundle --manifest {q(str(root / 'manifests/checkpoint1_train.json'))}
{q(str(python))} -m gradient_study.bundle --manifest {q(str(root / 'manifests/probes_step1.json'))}
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/chess-properties-mpl
{q(str(python))} -m gradient_launch.checkpoint_one finalize {q(str(root))}
''')
    launch = root / 'launch_checkpoint1.sh'
    launch.write_text(f'''#!/usr/bin/env bash
set -euo pipefail
cd {q(str(source))}
export PYTHONPATH={q(str(source / 'rl'))} PYTHONDONTWRITEBYTECODE=1
{q(str(python))} -m gradient_launch.checkpoint_one validate {q(str(root))}
exec 9>{q(str(root / 'checkpoint1-submit.lock'))}
flock -n 9 || {{ echo 'Launch already in progress' >&2; exit 1; }}
[[ ! -e {q(str(root / 'submitted-checkpoint1.txt'))} ]] || {{ echo 'Already submitted; inspect receipt before resubmitting' >&2; exit 1; }}
# Two allocations, each with 4 H200 GPUs, 32 CPUs and 256 GiB RAM; 3-hour wall limit.
job=$(sbatch --parsable --array=0-1%2 --job-name=chess-checkpoint1 --output={q(str(root / 'slurm/checkpoint1-%A_%a.out'))} --error={q(str(root / 'slurm/checkpoint1-%A_%a.err'))} {q(str(worker))})
printf '%s\\n' "$job" > {q(str(root / 'submitted-checkpoint1.txt'))}
printf 'Submitted checkpoint-1 array: %s\\n' "$job"
''')
    print('Prepared 8 one-update runs + 8 frozen probes; no jobs submitted.')
    print(launch)


def validate(root):
    root = Path(root)
    for name in ('checkpoint1_train', 'probes_step1'):
        m = json.loads((root / 'manifests' / (name + '.json')).read_text())
        if source_fingerprint(m['source']) != m['source_sha256']:
            raise ValueError('Training source mismatch')
        for trial in m['trials']:
            if name == 'checkpoint1_train' and not weight_checkpoint(trial['model']):
                raise ValueError('Missing SFT checkpoint')
    print('Validated training source and starting checkpoint.')


def finalize(root):
    root = Path(root)
    m = json.loads((root / 'manifests/probes_step1.json').read_text())
    if not all(completed(t) for t in m['trials']):
        print('Other bundle is still probing; its completion will trigger notebook refresh.')
        return
    with (root / 'checkpoint1-report.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = root / 'checkpoint1-report-complete.json'
        if receipt.exists():
            return
        notebook = Path(m['source']) / 'notebooks/grpo_gradient_properties.ipynb'
        for command in ('build', 'execute'):
            subprocess.run([sys.executable, '-m', 'gradient_reports.properties_notebook',
                            command, str(notebook)], check=True)
        receipt.write_text(json.dumps({'completed': True, 'notebook': str(notebook)}) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'validate', 'finalize'])
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    globals()[args.command](args.root)


if __name__ == '__main__':
    main()
