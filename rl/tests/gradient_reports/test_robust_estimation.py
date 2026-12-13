import json

import numpy as np
import pytest

from gradient_reports import robust_estimation as report
from gradient_reports.robust_notebook import build


def small_data():
    x=np.random.default_rng(11).normal(size=(128,24))
    schema={'blocks':[dict(name=f'block{i}',start=8*i,stop=8*(i+1)) for i in range(3)]}
    records=[dict(metadata=dict(mixed_group_fraction=.1,reward_mean=.02,generated_tokens=100)) for _ in x]
    return x,schema,records


def test_splits_disjoint_and_reproducible():
    a=report.split_indices(128,7);b=report.split_indices(128,7)
    assert [len(v) for v in a]==[64,32,32]
    assert len(np.unique(np.concatenate(a)))==128
    assert all(np.array_equal(x,y) for x,y in zip(a,b))


def test_gaussian_limit_and_past_only_filtering():
    x,schema,_=small_data();starts,sizes=report.block_geometry(schema)
    grid=[(.95,np.inf),(.95,1e12)]
    full=report.fit_grid(x[:64],starts,sizes,grid=grid)
    partial=report.fit_grid(x[:32],starts,sizes,grid=grid)
    np.testing.assert_allclose(full['means'][0],full['means'][1],rtol=1e-8,atol=1e-9)
    np.testing.assert_allclose(full['weights'][:,0],1)
    np.testing.assert_array_equal(full['snapshots'][32],partial['means'])


def test_extreme_observation_has_decreasing_location_effect():
    rng=np.random.default_rng(11);initial=rng.normal(size=(16,8))
    start=initial.mean(0);robust_effect=[];ordinary_effect=[]
    for amplitude in (1e2,1e4,1e6):
        x=np.vstack([initial,start+amplitude*np.ones(8)])
        fit=report.fit_grid(x,np.array([0]),np.array([8]),grid=[(.95,np.inf),(.95,4.)])
        ordinary_effect.append(np.linalg.norm(fit['means'][0]-start))
        robust_effect.append(np.linalg.norm(fit['means'][1]-start))
    assert ordinary_effect[2]>ordinary_effect[1]>ordinary_effect[0]
    assert robust_effect[2]<robust_effect[1]<robust_effect[0]


def test_test_outcomes_never_select_parameters():
    x,schema,records=small_data()
    baseline=report.experiment(x,schema,records,splits=1)
    _,_,test=report.split_indices(len(x),7101)
    changed=x.copy();changed[test]+=1000
    altered=report.experiment(changed,schema,records,splits=1)
    columns=['method','beta','nu']
    assert baseline['losses'][columns].equals(altered['losses'][columns])
    assert not baseline['losses'].heldout_error.equals(altered['losses'].heldout_error)
    assert len(baseline['blocks'])==3
    assert len(baseline['diagnostics'])==48


def test_shared_noisy_reference_cancels_in_expectation():
    rng=np.random.default_rng(7101);n=100000
    reference=rng.normal(size=(n,3))
    a=np.array([.1,.2,.3]);b=np.array([.5,.6,.7])
    observed=np.mean(np.sum((a-reference)**2,axis=1)-np.sum((b-reference)**2,axis=1))
    assert observed==pytest.approx(a@a-b@b,abs=.015)


def test_synthetic_targets_and_independent_tuning_output(tmp_path):
    _,truth=report.synthetic_data('rare_signal',11)
    np.testing.assert_allclose(truth[:,0],.3)
    _,truth=report.synthetic_data('mean_shift',11)
    assert truth[94,0]==0 and truth[95,0]==2
    report.run_synthetic(dict(synthetic_tuning=1,synthetic_repeats=2),tmp_path)
    import pandas as pd
    summary=pd.read_csv(tmp_path/'synthetic_summary.csv')
    assert len(summary)==4*2*3
    assert np.isfinite(summary.error).all()
    assert set(summary.method)=={'gaussian','robust','sample_mean'}


def test_checksum_validation_rejects_changed_inputs(tmp_path,monkeypatch):
    path=tmp_path/'input.npz';path.write_bytes(b'original')
    config=dict(analysis_sha256='analysis',probes=[dict(inputs={str(path):report.sha(path)})])
    monkeypatch.setattr(report,'analysis_hash',lambda:'analysis')
    report.validate(config)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='input changed'):
        report.validate(config)


def test_notebook_reads_results_without_launching_or_fitting(tmp_path):
    notebook=build(tmp_path/'pilot.ipynb')
    source='\n'.join(c['source'] for c in notebook['cells'] if c['cell_type']=='code')
    assert 'report.load_results' in source
    assert all(word not in source for word in ('sbatch','report.experiment(','report.run('))
    assert len(json.loads((tmp_path/'pilot.ipynb').read_text())['cells'])==len(notebook['cells'])


def test_reporting_ignores_unfinished_synthetic_tables(tmp_path):
    (tmp_path/'manifest.json').write_text(json.dumps(dict(probes=[],analysis_sha256='a')))
    (tmp_path/'synthetic_summary.csv').write_text('incomplete output')
    _,tables,_=report.load_results(tmp_path)
    assert tables['synthetic_summary'].empty
