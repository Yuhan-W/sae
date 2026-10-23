"""Independent numerical checks on trained models and reported edit metrics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from experiment import SAE,encode_np
root=Path(__file__).resolve().parent.parent
d=np.load(root/'data/dataset.npz');P=d['P'];Q=d['Q'];mu=d['mu'];a=d['test'][:1024]
h=(a-mu)@Q
checks={}
oracle_max=0
for i in range(6):
    target=a.copy();target[:,i]=.75
    hp=h+(.75-a[:,i])[:,None]*Q[i]
    oracle_max=max(oracle_max,float(abs((hp@Q.T+mu)@P.T-target@P.T).max()))
checks['oracle_pixel_edit_max_abs_error']=oracle_max
assert oracle_max<1e-5
num_max=0;metric_max=0;tested=0
for folder,expected in [(root,100),(root/'extended',30)]:
    runs=pd.read_csv(folder/'data/runs.csv');assert len(runs)==expected
    assert np.isfinite(runs.select_dtypes('number').values).all()
    checks[f'{folder.name}_n_runs']=len(runs)
    audit=pd.read_csv(folder/'data/audit_factors.csv')
    # One independently evaluated model at each width-budget setting.
    for _,r in runs.query('seed==0').iterrows():
        s=dict(np.load(folder/'checkpoints'/f'{r.label}.npz'))
        model=SAE(int(s['n']),int(s['k']),[0])
        model.load_state_dict({key:torch.from_numpy(s[key][None]) for key in ['D','E','be','bd']})
        with torch.no_grad():out,z=model(torch.from_numpy(h[None]))
        zn=encode_np(h,s)
        num_max=max(num_max,float(abs(z[0].numpy()-zn).max()))
        # Direct pixel rendering checks the optimized audit metric rather than
        # reusing its source-space squared-error expression.
        af=audit.query('label==@r.label and factor==0').iloc[0]
        fulla=d['test'];fullh=(fulla-mu)@Q;fullz=encode_np(fullh,s)
        jj=int(af.optimal_latent);change=(af.target_coefficient-fullz[:,jj])[:,None]*s['D'][:,jj]
        edited=(fullh+change)@Q.T+mu
        target=fulla.copy();target[:,0]=.75
        total=0.;denom=0.
        for start in range(0,len(fulla),1024):
            err=(edited[start:start+1024]-target[start:start+1024])@P.T
            noedit=(fulla[start:start+1024]-target[start:start+1024])@P.T
            total+=float((err*err).sum());denom+=float((noedit*noedit).sum())
        metric_max=max(metric_max,abs(total/denom-af.optimal_edit_nmse));tested+=1
checks['torch_numpy_encoder_max_abs_difference']=num_max
checks['pixel_vs_reported_edit_nmse_max_difference']=metric_max
checks['independently_checked_models']=tested
assert num_max<1e-4 and metric_max<1e-5
(root/'data/verification.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks,indent=2))
