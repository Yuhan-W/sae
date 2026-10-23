"""Post-sweep robustness audit; no model training or target-encoding access.

Adds the calibration-optimal constant single-coefficient overwrite, avoiding
the linear conditional-mean assumption of the predeclared editor.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from experiment import encode_np

def audit(root):
    d=np.load(root/'data/dataset.npz');a=d['test'];ac=d['cal'];Q=d['Q'];mu=d['mu'];P=d['P']
    records=[]; factors=[];checks={};sensitivity=[]
    for path in sorted((root/'checkpoints').glob('N*_s*.npz')):
        if '_analysis' in path.stem:continue
        s=dict(np.load(path));s['k']=int(s['k']);label=path.stem
        C=Q@s['D'];z=encode_np((a-mu)@Q,s);zc=encode_np((ac-mu)@Q,s)
        norms=(C*C).sum(0);alive=(zc>1e-7).mean(0)>=1e-4
        alive_test=(z>1e-7).mean(0)>=1e-4
        summary=[]
        for i in range(6):
            delta=.75-a[:,i];dc=.75-ac[:,i]
            t=np.maximum(zc.mean(0)+C[i]/norms*dc.mean(),0)
            dzc=t-zc
            score=(dzc*dzc).mean(0)*norms-2*(dzc*dc[:,None]).mean(0)*C[i]+(dc*dc).mean()
            score[~alive]=np.inf;j=int(score.argmin())
            change=(t[j]-z[:,j])[:,None]*C[:,j]
            error=change.copy();error[:,i]-=delta
            norm=(delta*delta).mean()
            bestj=int(np.where(alive_test,abs(C[i])/np.sqrt(norms),-1).argmax())
            present=a[:,i]>0
            missed=float(((z[:,bestj]<=1e-7)&present).sum()/present.sum())
            f=dict(label=label,factor=i,optimal_latent=j,target_coefficient=float(t[j]),
                optimal_edit_nmse=float((error*error).sum(1).mean()/norm),
                optimal_target_nmse=float((error[:,i]**2).mean()/norm),
                optimal_collateral_nmse=float((np.delete(error,i,1)**2).sum(1).mean()/norm),
                best_aligned_latent=bestj,best_aligned_miss_rate=missed,
                best_aligned_sign=float(np.sign(C[i,bestj])))
            factors.append(f);summary.append(f)
            if i==0:
                ap=root/'checkpoints'/f'{label}_analysis.npz';arrays=dict(np.load(ap))
                arrays.update(optimal_edited_a=(a+change)[:128],optimal_latent=j)
                np.savez_compressed(ap,**arrays)
                # Verify the retained-residual implementation, independent of
                # the coefficient-space shortcut used for evaluation.
                h=(a[:32]-mu)@Q;zz=z[:32].copy();zhat=zz@s['D'].T+s['bd']
                resid=h-zhat;zz[:,j]=t[j]
                hp=zz@s['D'].T+s['bd']+resid
                px=(hp@Q.T+mu)@P.T;expected=(a[:32]+change[:32])@P.T
                checks[label]=float(abs(px-expected).max())
        r=dict(label=label)
        for k in ['optimal_edit_nmse','optimal_target_nmse','optimal_collateral_nmse','best_aligned_miss_rate']:
            r[k]=float(np.mean([v[k] for v in summary]))
        records.append(r)
        for target in [0.,.55,.95]:
            scores_test=[]
            for i in range(6):
                delta=target-a[:,i];dc=target-ac[:,i]
                t=np.maximum(zc.mean(0)+C[i]/norms*dc.mean(),0)
                change=t-zc
                score=(change*change).mean(0)*norms-2*(change*dc[:,None]).mean(0)*C[i]+(dc*dc).mean()
                score[~alive]=np.inf;j=int(score.argmin())
                error=(t[j]-z[:,j])[:,None]*C[:,j];error[:,i]-=delta
                scores_test.append(float((error*error).sum(1).mean()/(delta*delta).mean()))
            sensitivity.append(dict(label=label,target=target,optimal_edit_nmse=np.mean(scores_test)))
    pd.DataFrame(records).to_csv(root/'data/audit.csv',index=False)
    pd.DataFrame(factors).to_csv(root/'data/audit_factors.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(root/'data/target_sensitivity.csv',index=False)
    # Source-aligned TopK is feasible, not a globally optimal sparse baseline.
    denom=((a-mu)**2).sum(1).mean();baselines=[]
    for k in [1,2,3,4,6]:
        ix=np.argpartition(a,-k,axis=1)[:,-k:];aa=np.zeros_like(a)
        np.put_along_axis(aa,ix,np.take_along_axis(a,ix,1),axis=1)
        baselines.append(dict(k=k,nmse=float(((aa-a)**2).sum(1).mean()/denom),
            l0=float((aa>0).sum(1).mean())))
    pd.DataFrame(baselines).to_csv(root/'data/source_aligned_baseline.csv',index=False)
    checks['max_pixel_intervention_discrepancy']=max(checks.values())
    assert checks['max_pixel_intervention_discrepancy']<1e-5
    (root/'data/audit_checks.json').write_text(json.dumps(checks,indent=2))
    print(root, 'audited', len(records),'runs; max intervention discrepancy',checks['max_pixel_intervention_discrepancy'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roots',type=Path,nargs='+');args=p.parse_args()
    for root in args.roots:audit(root)
