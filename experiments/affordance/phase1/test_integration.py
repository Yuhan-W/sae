"""Integration fixture for fitting, held-scale diagnostics, bootstraps and exports."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import json
import phase1_fit as f
import phase1_diagnostics as a
import phase1_dual
import phase1_planning
from test_phase1_fit import toy
from phase1_inputs import VIEWS,LEVELS
def fixture():
    data=toy()
    rng=np.random.default_rng(20261211)
    # Distinct array conventions for the single visual state, reach and diagnostic position sites.
    def x(site,layer):
        v=data.values
        if site.endswith("position"):
            return v[:,:,:,:2]
        if site in f.TEXT:
            return v
        return v.mean((3,4),keepdims=True)
    data.features=x
    data.ids=[f"train_c{i//4:02}_r{i%4}" for i in range(60)]+[f"dev_c{i//2:02}_r{i%2}" for i in range(30)]
    data.vary=False
    data.run_id="fixture"
    data.summary=dict(run_id="fixture",seconds_this_job=90)
    data.question_counts={}
    data.fingerprint="fixture"
    data.mass=rng.uniform(0,1,size=data.behavior.shape)
    return data
def test_full_grid_and_dual(monkeypatch):
    with TemporaryDirectory() as tmp:
        path=Path(tmp)
        d=fixture()
        f.analyze(d,path,3)
        a.analyze(d,path,3)
        phase1_dual.audit(d,path)
        monkeypatch.setattr(phase1_planning, "B", 32)
        phase1_planning.run(path)
        assert f.read_json(path/"planning.json")["assumption_grid"]["60"]["all_H"]["joint"]==0
        result=f.read_json(path/"results.json")
        diagnostics=f.read_json(path/"diagnostics.json")
        assert len(result["candidates"])==len(diagnostics["sites"])==33
        assert result["selected"]==diagnostics["selected"]
        for name in f.DIRECTIONS:
            assert abs(diagnostics["curve"][name]["full"]["change_r2"]-
                       result["candidates"][result["selected"]][name]["dev"]["change"])<1.e-9
