"""CPU pilot for robust gradient-mean estimation; never trains or submits jobs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd


METHODS = ('gaussian', 'robust', 'sample_mean', 'matched_rate', 'shuffled_weight')
LABELS = dict(gaussian='Gaussian momentum', robust='Robust momentum', sample_mean='Sample mean',
              matched_rate='Matched averaging', shuffled_weight='Shuffled weights')
BETAS = (.5, .9, .95, .98)
GRID = [(b, nu) for nu in (np.inf, 4., 16.) for b in BETAS]
PREFIXES = (16, 24, 32, 48, 64)
SCENARIOS = ('gaussian', 'symmetric_outliers', 'rare_signal', 'mean_shift')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analysis_hash():
    root = Path(__file__).parent
    return hashlib.sha256(b''.join((root / name).read_bytes() for name in
        ('robust_estimation.py', 'robust_notebook.py'))).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def block_geometry(schema):
    blocks = schema['blocks']
    starts = np.array([b['start'] for b in blocks])
    sizes = np.array([b['stop'] - b['start'] for b in blocks])
    if not len(blocks) or starts[0] != 0 or not np.array_equal(starts[1:], np.cumsum(sizes)[:-1]):
        raise ValueError('Expected contiguous recorded-coordinate blocks')
    return starts, sizes


def stabilize(variance, starts, sizes):
    """Common diagonal covariance, with block shrinkage and a relative floor."""
    block_mean = np.add.reduceat(variance, starts) / sizes
    floor = max(float(variance.mean()) * 1e-6, np.finfo(float).tiny)
    return np.maximum(.9 * variance + .1 * np.repeat(block_mean, sizes), floor)


def fit_grid(x, starts, sizes, *, grid=GRID, prefixes=PREFIXES):
    """Same first-16 initialization and common covariance path for every candidate.

    Only mean filtering changes. Finite-nu scales are variance matched to the
    common covariance: S_nu=(nu-2)/nu * Sigma. No test or validation values enter.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 16 or not np.isfinite(x).all():
        raise ValueError('Need at least 16 finite fitting observations')
    mean0, variance = x[:16].mean(0), x[:16].var(0, ddof=1)
    initial_covariance = stabilize(variance, starts, sizes)
    means = np.repeat(mean0[None], len(grid), axis=0)
    beta = np.array([g[0] for g in grid])[:, None]
    nu = np.array([g[1] for g in grid])[:, None]
    finite = np.isfinite(nu[:, 0])
    anchor = mean0.copy()
    snapshots = {16: means.copy()}
    weights, rates = [], []
    for count, observation in enumerate(x[16:], 17):
        covariance = stabilize(variance, starts, sizes)
        residual = observation - means
        delta = np.add.reduceat(residual**2 / covariance, starts, axis=1)
        q = np.ones_like(delta)
        nuf = nu[finite]
        q[finite] = (nuf + sizes) / (nuf + delta[finite] * nuf / (nuf-2))
        a = (1-beta) * q / (beta + (1-beta) * q)
        means += np.repeat(a, sizes, axis=1) * residual
        weights.append(q)
        rates.append(a)
        # Shared Gaussian joint-mode covariance recursion; not robust scale fitting.
        innovation = observation - anchor
        variance = .95 * variance + .95 * .05 * innovation**2
        anchor += .05 * innovation
        if count in prefixes:
            snapshots[count] = means.copy()
    return dict(means=means, snapshots=snapshots, weights=np.asarray(weights), rates=np.asarray(rates),
                initial_covariance=initial_covariance, initial_mean=mean0)


def replay(x, initial_mean, rates, sizes, prefixes=PREFIXES):
    mean = initial_mean.copy()
    snapshots = {16: mean.copy()}
    for count, (observation, a) in enumerate(zip(x[16:], rates), 17):
        mean += np.repeat(a, sizes) * (observation-mean)
        if count in prefixes:
            snapshots[count] = mean.copy()
    return snapshots


def cosine(x, y):
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / denominator) if denominator else np.nan


def split_indices(n, seed):
    if n < 128:
        raise ValueError('Pilot needs at least 128 complete frozen batches')
    indices = np.random.default_rng(seed).permutation(n)
    return indices[:64], indices[64:96], indices[96:128]


def experiment(x, schema, records, *, splits=20, seed=7101):
    starts, sizes = block_geometry(schema)
    losses, curves, blocks, diagnostics, partitions, candidates = [], [], [], [], [], []
    metadata = [r.get('metadata', {}) for r in records]
    for repetition in range(splits):
        fit, validation, test = split_indices(len(x), seed+repetition)
        partitions.append(np.concatenate([fit, validation, test]))
        training = x[fit].astype(float)
        validation_mean, test_mean = x[validation].mean(0, dtype=float), x[test].mean(0, dtype=float)
        fitted = fit_grid(training, starts, sizes)
        validation_error = np.sum((fitted['means']-validation_mean)**2, axis=1)
        ordinary = np.arange(len(BETAS))
        robust = np.arange(len(BETAS), len(GRID))
        selected = dict(gaussian=int(ordinary[np.argmin(validation_error[ordinary])]),
                        robust=int(robust[np.argmin(validation_error[robust])]))
        total_variance = float(fitted['initial_covariance'].sum())
        for index,(b,nu) in enumerate(GRID):
            family='gaussian' if np.isinf(nu) else 'robust'
            candidates.append(dict(split=repetition,method=family,beta=b,nu=nu,
                normalized_validation_error=float(validation_error[index]/total_variance),
                selected=index==selected[family]))
        rid = selected['robust']
        a = fitted['rates'][:, rid]
        rng = np.random.default_rng(seed+100000+repetition)
        histories = {method: {n: values[index] for n, values in fitted['snapshots'].items()}
                     for method, index in selected.items()}
        histories['sample_mean'] = {n: training[:n].mean(0) for n in PREFIXES}
        histories['matched_rate'] = replay(training, fitted['initial_mean'],
            np.repeat(a.mean(0)[None], len(a), axis=0), sizes)
        histories['shuffled_weight'] = replay(training, fitted['initial_mean'],
            a[rng.permutation(len(a))], sizes)
        errors = {method: float(np.sum((history[64]-test_mean)**2)) for method, history in histories.items()}
        gaussian_error = errors['gaussian']
        for method, history in histories.items():
            index = selected.get(method, rid if method != 'sample_mean' else None)
            b, nu = GRID[index] if index is not None else (np.nan, np.nan)
            losses.append(dict(split=repetition, method=method, beta=b, nu=nu,
                heldout_error=errors[method], normalized_error=errors[method]/total_variance,
                normalized_delta=(errors[method]-gaussian_error)/total_variance,
                test_cosine=cosine(history[64], test_mean)))
            for n, estimate in history.items():
                curves.append(dict(split=repetition, method=method, fitting_samples=n,
                    normalized_error=float(np.sum((estimate-test_mean)**2)/total_variance)))
        baseline_sq = (histories['gaussian'][64]-test_mean)**2
        robust_sq = (histories['robust'][64]-test_mean)**2
        for i, block in enumerate(schema['blocks']):
            section = slice(block['start'], block['stop'])
            scale = fitted['initial_covariance'][section].sum()
            blocks.append(dict(split=repetition, block=block['name'], dimensions=int(sizes[i]),
                normalized_delta=float((robust_sq[section]-baseline_sq[section]).sum()/scale)))
        mean = fitted['initial_mean'].copy()
        beta_robust = GRID[rid][0]
        for j, observation in enumerate(training[16:]):
            before = np.sum((mean-test_mean)**2)
            plain = mean+(1-beta_robust)*(observation-mean)
            mean += np.repeat(a[j], sizes)*(observation-mean)
            md = metadata[int(fit[j+16])]
            histogram = md.get('success_histogram', [])
            q = fitted['weights'][j, rid]
            diagnostics.append(dict(split=repetition, batch=int(fit[j+16])+1,
                mean_weight=float(q.mean()), min_weight=float(q.min()),
                fraction_weight_below_half=float((q<.5).mean()),
                mixed_group_fraction=md.get('mixed_group_fraction', np.nan),
                reward_mean=md.get('reward_mean', np.nan),
                all_fail_groups=histogram[0] if len(histogram)==9 else np.nan,
                all_success_groups=histogram[8] if len(histogram)==9 else np.nan,
                generated_tokens=md.get('generated_tokens', np.nan),
                ordinary_gain=(before-float(np.sum((plain-test_mean)**2)))/total_variance,
                robust_gain=(before-float(np.sum((mean-test_mean)**2)))/total_variance))
    return dict(losses=pd.DataFrame(losses), curves=pd.DataFrame(curves), blocks=pd.DataFrame(blocks),
                diagnostics=pd.DataFrame(diagnostics),candidates=pd.DataFrame(candidates),
                partitions=np.array(partitions))


def synthetic_data(scenario, seed, *, length=192, dimensions=16):
    rng = np.random.default_rng(seed)
    truth = np.zeros((length, dimensions))
    observations = rng.normal(size=truth.shape)
    if scenario == 'symmetric_outliers':
        event = rng.random(length) < .05
        observations[event] *= 15
    elif scenario == 'rare_signal':
        # Rare events ARE the mean signal; suppressing them biases the estimate.
        observations[:, 0] += 15 * (rng.random(length)<.02)
        truth[:, 0] = .3
    elif scenario == 'mean_shift':
        truth[length//2-1:, 0] = 2.
        observations += truth
    elif scenario != 'gaussian':
        raise ValueError(scenario)
    return observations, truth


def synthetic_path(observations):
    prefixes = tuple(range(16, len(observations)+1))
    return fit_grid(observations, np.array([0]), np.array([observations.shape[1]]), prefixes=prefixes)


def run_synthetic(config, directory):
    summaries, curves, choices = [], [], []
    for number, scenario in enumerate(SCENARIOS):
        tuning_scores = []
        for repetition in range(config['synthetic_tuning']):
            observations, truth = synthetic_data(scenario, 1000000+number*10000+repetition)
            paths = synthetic_path(observations)['snapshots']
            tuning_scores.append(np.mean([np.sum((v-truth[n-1])**2, axis=1) for n,v in paths.items()], axis=0))
        scores = np.mean(tuning_scores, axis=0)
        candidates = {'gaussian':range(4), 'robust':range(4,12)}
        selected = {method:min(indices, key=lambda i:scores[i]) for method,indices in candidates.items()}
        for method,index in selected.items():
            beta, nu = GRID[index]
            choices.append(dict(scenario=scenario,method=method,beta=beta,nu=nu))
        for repetition in range(config['synthetic_repeats']):
            observations, truth = synthetic_data(scenario, 2000000+number*10000+repetition)
            paths = synthetic_path(observations)['snapshots']
            for method in ('gaussian','robust','sample_mean'):
                errors, post_change = [], []
                for n, values in paths.items():
                    estimate = observations[:n].mean(0) if method=='sample_mean' else values[selected[method]]
                    error=float(np.sum((estimate-truth[n-1])**2))
                    errors.append(error)
                    if 96 <= n < 128:
                        post_change.append(error)
                    curves.append(dict(scenario=scenario,repeat=repetition,method=method,step=n,error=error))
                summaries.append(dict(scenario=scenario,repeat=repetition,method=method,
                    error=float(np.mean(errors)),final_error=errors[-1],
                    final_bias_coordinate1=float(estimate[0]-truth[-1,0]),
                    post_change_error=float(np.mean(post_change)) if scenario=='mean_shift' else np.nan))
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in [('synthetic_summary',summaries),('synthetic_curves',curves),('synthetic_choices',choices)]:
        pd.DataFrame(rows).to_csv(directory/(name+'.csv'),index=False)


def run_one(task):
    config, entry = task
    from . import properties as gp
    root = Path(config['output'])
    output = root/'checkpoints'/entry['checkpoint']
    receipt = output/'result.json'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['analysis_sha256']==config['analysis_sha256'] and saved['inputs']==entry['inputs']:
            if all((output/name).is_file() and sha(output/name)==digest for name,digest in saved['outputs'].items()):
                return entry['checkpoint']
        raise ValueError(f'Existing output has incompatible provenance: {output}')
    for path,digest in entry['inputs'].items():
        if sha(path)!=digest:
            raise ValueError(f'Input changed after preparation: {path}')
    main=json.loads(Path(config['main_manifest']).read_text())
    probe=gp.load_probe(SimpleNamespace(**{k:v for k,v in entry.items() if k!='inputs'}),main)
    result=experiment(probe['x'],probe['schema'],probe['records'],splits=config['splits'])
    output.mkdir(parents=True,exist_ok=True)
    for name in ('losses','curves','blocks','diagnostics','candidates'):
        result[name].to_csv(output/(name+'.csv'),index=False)
    np.savez_compressed(output/'partitions.npz',indices=result['partitions'])
    files=[name+'.csv' for name in ('losses','curves','blocks','diagnostics','candidates')]+['partitions.npz']
    atomic_json(receipt,dict(completed=True,analysis_sha256=config['analysis_sha256'],
        inputs=entry['inputs'],outputs={name:sha(output/name) for name in files},entry=entry))
    return entry['checkpoint']


def run(config, *, workers=1):
    if config['analysis_sha256']!=analysis_hash():
        raise ValueError('Analysis code changed; prepare a fresh revision')
    start=time.monotonic()
    if workers==1:
        for entry in config['probes']:
            print('Completed',run_one((config,entry)),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for name in pool.map(run_one,[(config,e) for e in config['probes']]):
                print('Completed',name,flush=True)
    run_synthetic(config,Path(config['output']))
    atomic_json(Path(config['output'])/'result.json',dict(completed=True,checkpoints=len(config['probes']),
        wall_seconds=time.monotonic()-start,analysis_sha256=config['analysis_sha256'],mode=config['mode'],
        synthetic_outputs={name+'.csv':sha(Path(config['output'])/(name+'.csv')) for name in
            ('synthetic_summary','synthetic_curves','synthetic_choices')}))


def prepare(study, output):
    from . import properties as gp
    study,output=Path(study).resolve(),Path(output).resolve()
    main_path=study/'manifests/main.json'
    manifests=[study/'manifests'/name for name in ('probes.json','probes_step1.json','probes_1024.json')]
    main,_,inventory=gp.inventory(study,manifests)
    selected=gp.choose_probes(inventory)
    entries=json.loads(selected.to_json(orient='records'))
    for entry in entries:
        probe=gp.load_probe(SimpleNamespace(**entry),main)
        schema=Path(entry['attempt_directory'])/'schema.json'
        entry['inputs']=dict(probe['digests'],**{str(schema):sha(schema)})
    config=dict(version=1,mode='production',output=str(output),study=str(study),
        main_manifest=str(main_path),training_sha256=main['source_sha256'],
        analysis_sha256=analysis_hash(),splits=20,synthetic_tuning=16,synthetic_repeats=64,
        python_version=sys.version,numpy_version=np.__version__,pandas_version=pd.__version__,
        fitting=64,initialization=16,validation=32,test=32,split_seed=7101,
        beta_grid=list(BETAS),nu_grid=[4,16,'infinity'],
        covariance='shared diagonal sketch covariance, beta=.95, block shrinkage=.1, relative floor=1e-6',
        probes=entries)
    output.mkdir(parents=True,exist_ok=True)
    manifest=output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=config:
        if any((output/name).exists() for name in ('submitted.txt','result.json','checkpoints')) or list(output.glob('slurm-*.out')):
            raise ValueError('An already-used revision differs; use a fresh output directory')
        print('Refreshing an unsubmitted preparation; no experiment outputs exist.')
    atomic_json(manifest,config)
    source=Path(main['source']);python=source/'rl/.venv/bin/python';q=shlex.quote
    worker=output/'run.slurm'
    worker.write_text(f'''#!/usr/bin/env bash
#SBATCH --job-name=chess-robust-estimation
#SBATCH --account=ccm
#SBATCH --partition=genx
#SBATCH --qos=gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
set -euo pipefail
: "${{SLURM_JOB_ID:?Submit through the prepared launcher}}"
cd {q(str(source))}
export PYTHONPATH={q(str(source/'rl'))} PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${{SLURM_TMPDIR:-/tmp}}/chess-robust-mpl-${{SLURM_JOB_ID}}"
{q(str(python))} -m gradient_reports.robust_estimation run --manifest {q(str(manifest))} --workers 8
export CHESS_ESTIMATOR_PILOT_ROOT={q(str(output))}
{q(str(python))} -m gradient_reports.robust_notebook build {q(str(source/'notebooks/grpo_robust_estimation.ipynb'))}
{q(str(python))} -m gradient_reports.robust_notebook execute {q(str(source/'notebooks/grpo_robust_estimation.ipynb'))}
''')
    (output/'launch.sh').write_text(f'''#!/usr/bin/env bash
set -euo pipefail
cd {q(str(source))}
export PYTHONPATH={q(str(source/'rl'))} PYTHONDONTWRITEBYTECODE=1
{q(str(python))} -m gradient_reports.robust_estimation validate --manifest {q(str(manifest))}
exec 9>{q(str(output/'submission.lock'))}
flock -n 9 || {{ echo 'Launch in progress' >&2; exit 1; }}
[[ ! -e {q(str(output/'submitted.txt'))} ]] || {{ echo 'Already submitted; inspect receipt before resubmitting' >&2; exit 1; }}
# One CPU job: genx, 8 CPUs, 32 GiB RAM, 30 minutes, no GPUs.
job=$(sbatch --parsable --output={q(str(output/'slurm-%j.out'))} --error={q(str(output/'slurm-%j.err'))} {q(str(worker))})
printf '%s\\n' "$job" > {q(str(output/'submitted.txt'))}
printf 'Submitted CPU estimator pilot: %s\\n' "$job"
''')
    print(f'Prepared {len(entries)} checkpoints; no jobs submitted. Launcher: {output / "launch.sh"}')
    return config


def validate(config):
    if config['analysis_sha256']!=analysis_hash():
        raise ValueError('Analysis source differs from prepared revision')
    for entry in config['probes']:
        for path,digest in entry['inputs'].items():
            if sha(path)!=digest:
                raise ValueError('Prepared probe input changed: '+path)


def load_results(root):
    root=Path(root)
    if not (root/'manifest.json').exists():
        return {},{},pd.DataFrame()
    config=json.loads((root/'manifest.json').read_text())
    collected={name:[] for name in ('losses','curves','blocks','diagnostics','candidates')}
    coverage=[]
    for entry in config['probes']:
        output=root/'checkpoints'/entry['checkpoint'];receipt=output/'result.json'
        complete=False
        if receipt.exists():
            saved=json.loads(receipt.read_text())
            if saved['analysis_sha256']!=config['analysis_sha256'] or saved['inputs']!=entry['inputs']:
                raise ValueError('Result provenance mismatch: '+str(receipt))
            complete=bool(saved.get('completed'))
            if complete:
                for filename,digest in saved['outputs'].items():
                    if sha(output/filename)!=digest:
                        raise ValueError('Result checksum mismatch: '+str(output/filename))
                for name in collected:
                    table=pd.read_csv(output/(name+'.csv'))
                    collected[name].append(table.assign(checkpoint=entry['checkpoint'],optimizer=entry['optimizer'],
                        seed=entry['seed'],step=entry['step']))
        coverage.append(dict(checkpoint=entry['checkpoint'],optimizer=entry['optimizer'],
                             seed=entry['seed'],step=entry['step'],completed=complete))
    tables={name:pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()
            for name,rows in collected.items()}
    run_receipt=root/'result.json'
    run_result=json.loads(run_receipt.read_text()) if run_receipt.exists() else {}
    if run_result and run_result['analysis_sha256']!=config['analysis_sha256']:
        raise ValueError('Synthetic result analysis provenance mismatch')
    for name in ('synthetic_summary','synthetic_curves','synthetic_choices'):
        path=root/(name+'.csv')
        if run_result.get('completed'):
            if sha(path)!=run_result['synthetic_outputs'][name+'.csv']:
                raise ValueError('Synthetic result checksum mismatch')
            tables[name]=pd.read_csv(path)
        else:
            tables[name]=pd.DataFrame()
    return config,tables,pd.DataFrame(coverage)


ESTIMATOR_COLORS=dict(gaussian='.2',robust='#AA3377',sample_mean='#228833',
                      matched_rate='#CC9900',shuffled_weight='#4477AA')


def checkpoint_summary(losses):
    return losses.groupby(['checkpoint','optimizer','seed','step','method'],as_index=False).agg(
        mean_delta=('normalized_delta','mean'),split_min=('normalized_delta','min'),
        split_max=('normalized_delta','max'),mean_error=('normalized_error','mean'),
        split_win_fraction=('normalized_delta',lambda x:float((x<0).mean())))


def plot_deltas(summary):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(7.14,3.3),sharey=True)
    fig.subplots_adjust(left=.12,right=.99,bottom=.19,top=.86,wspace=.18)
    for axis,optimizer in zip(axes,('adamw','muon')):
        for method,offset in (('robust',-.15),('matched_rate',0),('shuffled_weight',.15)):
            for pos,step in enumerate((0,1,500,2000)):
                group=summary.loc[summary.method.eq(method)&summary.step.eq(step)&
                    (summary.optimizer.eq('shared') if step==0 else summary.optimizer.eq(optimizer))]
                if len(group):
                    values=group.mean_delta.to_numpy()
                    axis.scatter(np.full(len(values),pos+offset),values,s=10,alpha=.45,color=ESTIMATOR_COLORS[method])
                    axis.plot(pos+offset,values.mean(),marker='s',ms=4,mfc='white',color=ESTIMATOR_COLORS[method],
                              label=LABELS[method] if step==0 else None)
        axis.axhline(0,color='.4',lw=.7)
        axis.set_xticks(range(4),['SFT','1','500','2,000'])
        axis.set(title='AdamW checkpoints' if optimizer=='adamw' else 'Muon checkpoints',
                 xlabel='Frozen checkpoint',xlim=(-.4,3.4))
        axis.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    axes[0].set_ylabel('Error difference / calibration trace')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,fontsize=7)
    return fig


def plot_learning(curves):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(7.14,4.8),sharex=True)
    fig.subplots_adjust(left=.09,right=.99,bottom=.12,top=.83,wspace=.5,hspace=.55)
    averaged=curves.groupby(['checkpoint','optimizer','step','method','fitting_samples'],as_index=False).normalized_error.mean()
    for row,optimizer in enumerate(('adamw','muon')):
        for col,step in enumerate((0,1,500,2000)):
            axis=axes[row,col]
            if row==1 and step==0:
                axis.axis('off');continue
            for method in METHODS:
                group=averaged.loc[averaged.step.eq(step)&averaged.method.eq(method)&
                    (averaged.optimizer.eq('shared') if step==0 else averaged.optimizer.eq(optimizer))]
                if len(group):
                    y=group.groupby('fitting_samples').normalized_error.agg(['mean','min','max'])
                    axis.plot(y.index,y['mean'],color=ESTIMATOR_COLORS[method],lw=.9,
                              label=LABELS[method] if row==0 and col==0 else None)
                    axis.fill_between(y.index.to_numpy(),y['min'].to_numpy(),y['max'].to_numpy(),
                                      color=ESTIMATOR_COLORS[method],alpha=.07)
            axis.set(title='Shared SFT' if step==0 else f'{"AdamW" if row==0 else "Muon"}, {step}',yscale='log')
            axis.set_xticks([16,32,64]);axis.tick_params(labelsize=6)
            if row==1 or col==0:axis.set_xlabel('Fitting gradients',fontsize=7)
            if col==0:axis.set_ylabel('Normalized held-out error',fontsize=7)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,fontsize=7)
    return fig


def plot_blocks(blocks):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(7.14,3.3),sharey=True)
    fig.subplots_adjust(left=.12,right=.99,bottom=.24,top=.86,wspace=.22)
    # No cherry-picking by error: fixed layer-0 matrix suffixes, including W_K and W_O.
    names=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
    for axis,optimizer in zip(axes,('adamw','muon')):
        for i,name in enumerate(names):
            group=blocks.loc[blocks.optimizer.eq(optimizer)&blocks.block.str.contains('.layers.0.',regex=False)&
                             blocks.block.str.endswith(name+'.weight')]
            if len(group):
                per=group.groupby('checkpoint').normalized_delta.mean()
                axis.scatter(np.full(len(per),i),per,s=9,alpha=.5,color=ESTIMATOR_COLORS['robust'])
                axis.plot(i,per.mean(),marker='s',ms=4,mfc='white',color=ESTIMATOR_COLORS['robust'])
        axis.axhline(0,color='.4',lw=.7)
        axis.set_xticks(range(len(names)),['Q','K','V','O','Gate','Up','Down'])
        axis.set(title='AdamW checkpoints' if optimizer=='adamw' else 'Muon checkpoints',xlabel='Layer-0 matrix sketch')
        axis.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    axes[0].set_ylabel('Error difference / block trace')
    return fig


def plot_weights(diagnostics):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(7.14,3.3))
    fig.subplots_adjust(left=.1,right=.99,bottom=.2,top=.88,wspace=.4)
    batch=diagnostics.groupby(['checkpoint','batch','optimizer'],as_index=False).agg(
        mean_weight=('mean_weight','mean'),mixed=('mixed_group_fraction','mean'),
        ordinary_gain=('ordinary_gain','mean'),robust_gain=('robust_gain','mean'))
    for optimizer,color in (('shared','.5'),('adamw','green'),('muon','blue')):
        group=batch.loc[batch.optimizer.eq(optimizer)]
        label=dict(shared='SFT',adamw='AdamW',muon='Muon')[optimizer]
        axes[0].scatter(group.mixed*64,group.mean_weight,s=4,alpha=.25,color=color,label=label)
    axes[0].set(xlabel='Mixed-reward groups out of 64',ylabel='Mean block weight')
    axes[0].legend(fontsize=7)
    batch['weight_bin']=pd.cut(batch.mean_weight,[0,.25,.5,.75,1,1.5,np.inf],right=False)
    group=batch.groupby('weight_bin',observed=True).agg(weight=('mean_weight','mean'),
        ordinary=('ordinary_gain','mean'),robust=('robust_gain','mean'))
    axes[1].plot(group.weight,group.ordinary,'o-',ms=3,color=ESTIMATOR_COLORS['gaussian'],label='Ordinary step')
    axes[1].plot(group.weight,group.robust,'s-',ms=3,color=ESTIMATOR_COLORS['robust'],label='Robust step')
    axes[1].axhline(0,color='.4',lw=.7)
    axes[1].set(xlabel='Mean block weight (binned)',ylabel='Held-out error reduction / trace')
    axes[1].ticklabel_format(axis='y',style='sci',scilimits=(0,0));axes[1].legend(fontsize=7)
    return fig


def plot_synthetic(curves):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(7.14,4.6))
    fig.subplots_adjust(left=.1,right=.99,bottom=.12,top=.86,wspace=.3,hspace=.45)
    titles=dict(gaussian='Gaussian noise',symmetric_outliers='Symmetric extreme noise',
                rare_signal='Rare events carry the mean',mean_shift='True mean changes at step 96')
    for axis,scenario in zip(axes.flat,SCENARIOS):
        for method in ('gaussian','robust','sample_mean'):
            group=curves.loc[curves.scenario.eq(scenario)&curves.method.eq(method)]
            stats=group.groupby('step').error.agg(['mean',lambda x:x.quantile(.1),lambda x:x.quantile(.9)])
            axis.plot(stats.index,stats['mean'],color=ESTIMATOR_COLORS[method],lw=1,
                      label=LABELS[method] if scenario=='gaussian' else None)
            axis.fill_between(stats.index.to_numpy(),stats.iloc[:,1].to_numpy(),stats.iloc[:,2].to_numpy(),
                              color=ESTIMATOR_COLORS[method],alpha=.08)
        if scenario=='mean_shift':axis.axvline(96,color='.5',ls='--',lw=.7)
        axis.set(title=titles[scenario],xlabel='Observation',ylabel='Squared error to true mean',yscale='log')
        axis.xaxis.label.set_fontsize(8);axis.yaxis.label.set_fontsize(8)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,fontsize=7)
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','validate','run','preview'])
    parser.add_argument('--study',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    if args.command=='prepare':
        prepare(args.study,args.output);return
    config=json.loads(args.manifest.read_text())
    validate(config)
    if args.command=='validate':
        print('Validated analysis source and every saved input checksum.');return
    if args.command=='preview':
        if not args.output or not args.output.resolve().is_relative_to(Path('/tmp')):
            raise ValueError('Local validation outputs must be under /tmp')
        config=dict(config,mode='local-validation',output=str(args.output.resolve()),
                    probes=config['probes'][:2],splits=2,synthetic_tuning=2,synthetic_repeats=4)
        atomic_json(args.output/'manifest.json',config)
        run(config,workers=1);return
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Run the full pilot in an explicitly approved Slurm allocation; use preview for bounded local validation')
    run(config,workers=args.workers)


if __name__=='__main__':
    main()
