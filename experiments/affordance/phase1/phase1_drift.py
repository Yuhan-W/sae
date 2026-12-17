"""Follow-up to failed dev tolerances. All products are diagnostic, separate from Phase 1."""
from __future__ import annotations
import os,sys,time,zipfile
os.environ["CUDA_VISIBLE_DEVICES"]=""
for n in ("MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[n]="1"
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from phase1_data import Archive,BASE,require,read_json,file_hash,atomic_json,numeric,DIRECTIONS,FAMILIES
from experiments.visual_binding.common import atomic_npz,complete_shard

MAIN="image_mean_6"
KINDS=("arc","rotation","mirror")
VARIANTS=("baseline",*KINDS,"joint")
FINGERPRINT="96f44b2d85d48ff4459955dd58693166d068191cc09b2cb3c71b3c9381b0978a"
def train(x,y,ids,source,lam,variant):
    """An augmented dual ridge. Only original source levels contribute to centering."""
    require(variant in VARIANTS and len(set(ids))==len(ids) and max(ids)<60 and min(ids)>=0,"Bad train request")
    group=x[0,ids]
    original=group[:,source]
    targets=y[ids][:,source].reshape(-1)
    n,h=targets.size,original.shape[-1]
    X=original.reshape(n,h)
    active=np.ptp(X,axis=0)>0
    mu=X[:,active].mean(0)
    sd=X[:,active].std(0)
    require(active.any() and (sd>0).all() and targets.mean()==0,"Nondegenerate training design")
    z=(X[:,active]-mu)/sd
    rows=[z]
    for mode in KINDS:
        if variant not in (mode,"joint"):
            continue
        if mode=="mirror":
            D=(x[1,ids][:,source]-original).reshape(n,h)
        else:
            D=group[:,5 if mode=="arc" else 6]-group[:,0]
        rows.append((D[:,active]/sd)*np.sqrt(n/len(D)))
    a=np.vstack(rows)
    b=np.pad(targets-targets.mean(),(0,len(a)-n))
    k=a@a.T
    k.flat[::len(k)+1]+=n*lam
    w=a.T@np.linalg.solve(k,b)
    rel=np.linalg.norm(a.T@(a@w-b)+n*lam*w)/max(np.linalg.norm(a.T@b),1.)
    require(rel<1.e-7,"Normal equations")
    weight=np.zeros(h)
    weight[active]=w/sd
    return targets.mean()-mu@weight[active],weight,rel
def active_and_drift(v,cols):
    # Views, groups, levels. The primary fit uses a single exactly shared visual prefix.
    a,b=v[:2]
    response={name:np.median(np.abs(a[:,j[1:]]-a[:,:1])) for name,j in FAMILIES.items()}
    delta=dict(arc=a[:,5:6]-a[:,:1],rotation=a[:,6:7]-a[:,:1],mirror=b[:,cols[1:]]-a[:,cols[1:]])
    return response,delta
def evaluate(pred,true,cols):
    z=pred.clip(-64.,64.)
    actual=true[:,cols]
    target=z[0][:,cols]
    same=(actual[:,1:]>=0)==(actual[:,:1]>=0)
    require(same.any(1).all() and np.all(actual[:,1:]-actual[:,:1]==[-16,16]),"Group slots")
    delta=target[:,1:]-target[:,:1]
    a=target[:,1:]-actual[:,1:]
    e=delta-[-16,16]
    act,drift=active_and_drift(z,cols)
    ref=min(act.values())
    require(ref>0,"No active response")
    report=dict(endpoint=1-(a*a).mean()/512,change=1-(e*e).mean()/256,
            order=(((.5+.5*np.sign(delta*[-16,16]))*same).sum(1)/same.sum(1)).mean(),
            gain=(delta/[-16,16]).mean(),rmse=np.sqrt((a*a).mean()),change_rmse=np.sqrt((e*e).mean()),
            blank_endpoint=1-((z[2][:,cols[1:]]-actual[:,1:])**2).mean()/512,
            clips=(abs(pred)>64).sum((1,2)),active=act,anchor=ref)
    for name,v in drift.items():
        u=np.abs(v)
        q=np.quantile(u,.95)
        report[name]=dict(q95=q,ratio=q/ref,median=np.median(u),maximum=u.max(),signed=v.mean(),
                         mae=u.mean(),groups_at_or_above_anchor=int((u>=ref).any(1).sum()))
    return report
def deletion(pred,cols,design):
    p=pred.clip(-64,64)
    active,drift=active_and_drift(p,cols)
    threshold=min(active.values())
    out={}
    for name,v in drift.items():
        hit=(abs(v)>=threshold).any(1)
        out[name]=dict(ratios=[],affected_cells=np.unique(design[hit,0]),groups=np.flatnonzero(hit))
    for i in range(len(p[0])):
        a,m=active_and_drift(np.delete(p,i,axis=1),cols)
        for k,dev in m.items():
            out[k]["ratios"].append(np.quantile(abs(dev),.95)/min(a.values()))
    for name,t in out.items():
        r=t["ratios"]
        t.update(min_ratio=min(r),max_ratio=max(r),below=int((np.array(r)<1).sum()))
    return out
def between(frozen):
    drift={}
    for k,p in frozen.items():
        v=p.clip(-64,64)
        drift[k]=np.column_stack([v[0,:,5]-v[0,:,0],v[0,:,6]-v[0,:,0],v[1,:,0]-v[0,:,0]])
    x,y=[drift[k] for k in DIRECTIONS]
    return {name:np.corrcoef(a,b)[0,1] if min(np.std(a),np.std(b))>0 else None
            for name,a,b in zip(("arc","rotation","mirror_reference"),x.T,y.T)}
def compare_halves(half,full):
    fields=("endpoint","change","order","gain","anchor",*(k+"/"+j for k in KINDS for j in ("q95","ratio")))
    def value(r,tag):
        v=r
        for name in tag.split("/"):
            v=v[name]
        return v
    summary={}
    for field in fields:
        a=np.array([value(z,field) for z in half])
        b=value(full,field)
        summary[field]=dict(minimum=a.min(),median=np.median(a),maximum=a.max(),full=b,
                            full_lower=int((a>b).sum()),full_higher=int((a<b).sum()),ties=int((a==b).sum()))
    return summary

def run(root,tag,workers):
    start=time.monotonic()
    fit=read_json(root/"results.json")
    require(fit["id"]==FINGERPRINT and fit["selected"]==MAIN and complete_shard(root/MAIN,FINGERPRINT),"Frozen primary")
    require(file_hash(root/"selected_dev.npz")==fit["diagnostic_hash"],"Selected predictions")
    diagnostics=read_json(root/"diagnostics.json")
    require(diagnostics["fit"]==FINGERPRINT and diagnostics["split_hash"]==file_hash(root/"contrasts.npz"),"Half splits")
    require(read_json(root/"dual_check.json")["status"]=="pass","Original verification")
    spec=read_json(root/"analysis_spec.json")
    require(all(file_hash(BASE/k)==h for k,h in spec["code"].items()),"Source changed")
    data=Archive(workers)
    require(data.fingerprint==read_json(root/"fit_run.json")["config"]["archive"],"Archive origin")
    x=data.features("image_mean",6)
    require(x.shape==(3,90,7,1,1,3584) and not data.vary,"Shared image site")
    x=x[:,:,:,0,0].astype(float)
    y=data.Y[0,:,:,0]
    base={};details={}
    with np.load(root/"contrasts.npz",allow_pickle=False) as split:
        halves=split["half_training_ids"]
    require(halves.shape==(64,30) and np.array_equal(np.sort(np.concatenate([halves[::2],halves[1::2]],axis=1)),
                                                   np.broadcast_to(np.arange(60),(32,60))),"Complementary splits")
    arrays=dict(indices=halves,design=data.design,labels=y)
    baseline=fit["candidates"][MAIN]
    with np.load(root/MAIN/"fit.npz",allow_pickle=False) as coeffs,np.load(root/"selected_dev.npz",allow_pickle=False) as held:
        for d,(source,test) in DIRECTIONS.items():
            cols=FAMILIES[test]
            tr=FAMILIES[source]
            lam=coeffs[d+"_lambda_level"][0,0]
            print("START",d,"lambda",lam,flush=True)
            def work(task):
                mode,ids=task
                b,w,err=train(x,y,ids,tr,lam,mode)
                pred=x[:,60:]@w+b
                require(np.isfinite(pred).all(),"Finite outputs")
                return pred,evaluate(pred,y[60:],cols),err,b,w
            full={}
            errors=[]
            for mode in VARIANTS:
                p,summary,res,b,w=work((mode,np.arange(60)))
                errors.append(res)
                if mode=="baseline":
                    np.testing.assert_allclose(p,held[d+"_raw_levels"][0,:,:,:,0],rtol=2.e-8,atol=2.e-7)
                    np.testing.assert_allclose(w,coeffs[d+"_w"][0,:,0],rtol=1.e-6,atol=1.e-7)
                    base[d]=p
                    for k in KINDS:
                        np.testing.assert_allclose(summary[k]["q95"],baseline[d]["controls"]["drift"][k]["q95"],atol=1.e-7)
                prefix=d+"_"+mode
                arrays[prefix+"_raw"]=p
                arrays[prefix+"_weight"]=w
                arrays[prefix+"_intercept"]=b
                full[mode]=summary
            half_results={}
            for mode in ("baseline","joint"):
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    fits=list(pool.map(work,[(mode,ids) for ids in halves]))
                errors.extend(row[2] for row in fits)
                arrays[d+"_"+mode+"_half_raw"]=np.stack([row[0] for row in fits])
                scores=[r[1] for r in fits]
                if mode=="baseline":
                    for k,orig in (("rmse","level_rmse"),("change_rmse","change_rmse"),("order","order")):
                        np.testing.assert_allclose([z[k] for z in scores],
                                 [z[orig] for z in diagnostics["curve"][d]["half_draws"]],atol=1.e-7,rtol=1.e-8)
                half_results[mode]=compare_halves(scores,full[mode])
            details[d]=dict(full=full,half=half_results,lambda_level=lam,max_normal_relative=max(errors),
                            deletes=deletion(base[d],cols,data.design[60:]))
    archive=BASE/("drift_"+tag)
    archive.mkdir(exist_ok=False)
    atomic_npz(archive/"predictions.npz",**arrays)
    results=dict(status="post-hoc dev diagnostic",capture=data.run_id,fit=fit["id"],selected=MAIN,
        job=os.environ.get("SLURM_JOB_ID"),directions=details,group_ids=data.ids[60:],drift_correlations=between(base),
        code=file_hash(__file__),plan=file_hash(BASE/"drift-scope.md"),design=file_hash(root/"analysis_spec.json"),
        inputs=dict(predictions=fit["diagnostic_hash"],splits=file_hash(root/"contrasts.npz")),
        fits_per_direction=len(VARIANTS)+2*len(halves),seconds=time.monotonic()-start,
        predictions=file_hash(archive/"predictions.npz"))
    atomic_json(archive/"drift.json",numeric(results))
    path=BASE/("q4_p1_drift_20261217_"+tag+".zip")
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for key in ("predictions.npz","drift.json"):
            z.write(archive/key,key)
    print("COMPLETE",path.name,path.stat().st_size,file_hash(path),flush=True)
if __name__=="__main__":
    require(len(sys.argv)==2 and sys.argv[1].isalnum(),"Fresh output tag")
    require((BASE/"fit_v1.code").read_text().strip()=="0","Need completed primary fit")
    run(BASE/"fit_v1",sys.argv[1],min(5,len(os.sched_getaffinity(0))))
