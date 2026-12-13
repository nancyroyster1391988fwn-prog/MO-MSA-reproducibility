import importlib.util
import json
from pathlib import Path
import shutil
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('comprehensive_runner',Path(__file__).resolve().parents[1]/'run_comprehensive.py')
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.mark.parametrize('name',['Degree-Sweep','MOEA/D','CEA-FIM-MO-TIC','SetMOGWO-MO-TIC'])
def test_worker_checkpoint_and_budget(tmp_path,name):
    root=Path(__file__).resolve().parents[1]
    shutil.copytree(root/'imexp',tmp_path/'frozen/imexp',ignore=shutil.ignore_patterns('__pycache__'))
    (tmp_path/'inputs').mkdir()
    n=12
    np.savez(tmp_path/'inputs/toy.npz',node_ids=np.array([str(i) for i in range(n)]),source=np.arange(n),target=np.roll(np.arange(n),-1),time=np.arange(n,dtype=float),probability=np.full(n,.1),rating=np.zeros(n),groups=np.arange(n)%3)
    p=dict(datasets=[dict(name='toy',kind='sbm',prepared='inputs/toy.npz')],population=6,budget=4,unique_limit=12,search_cascades=2,final_cascades=4,archive_size=20,validation_front_size=6,seed_start=900,torch_threads=1)
    runner.atomic_json(tmp_path/'protocol.json',p)
    job=(0,0,name)
    assert not runner.valid_result(tmp_path,job,p)
    runner.work(str(tmp_path),job)
    assert runner.valid_result(tmp_path,job,p)
    r=json.loads(runner.result_path(tmp_path,job,p).read_text())
    assert r['unique_evaluations']==(4 if name=='Degree-Sweep' else 12)
    assert all(len(s['seed_nodes'])==s['seed_size'] for s in r['solutions'])
    if name=='Degree-Sweep':
        assert {s['seed_size'] for s in r['solutions']}=={1,2,3,4}
    p['seed_start']+=1
    runner.atomic_json(tmp_path/'protocol.json',p)
    with pytest.raises(RuntimeError):
        runner.valid_result(tmp_path,job,p)
