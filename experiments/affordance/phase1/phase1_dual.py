"""Independent dual refit of all selected true targets and all selected null draws."""
from pathlib import Path
import numpy as np
import phase1_inputs as q
from phase1_data import numeric,require,read_json,atomic_json,digest,file_hash,DIRECTIONS,FAMILIES,NTR,NDEV
from experiments.visual_binding.common import complete_shard

def make_bank():
    r=np.random.default_rng(20261211)
    b=[]
    for _ in range(200):
        order=r.permutation(60)
        coins=r.integers(0,2,60)
        b.append([slot for group,coin in zip(order,coins) for slot in
                  (3*group,3*group+1+coin,3*group+2-coin)])
    return np.array(b)
def quality(v,t,center):
    # [draw,template,group,triplet,coordinate]
    m=np.clip(v[...,0],-64,64)
    x=np.clip(v[...,1],-224,224)
    d=m[...,1:]-m[...,:1]
    gt=t[:,1:,0]
    yx=t[:,1:,1]
    dtrue=np.array([-16.,16.])
    m_r2=1-((m[...,1:]-gt)**2).mean((1,2,3))/np.mean((gt-center[0])**2)
    ch_r2=1-((d-dtrue)**2).mean((1,2,3))/256
    x_r2=1-((x[...,1:]-yx)**2).mean((1,2,3))/np.mean((yx-center[1])**2)
    stable=(gt>=0)==(t[:,0,0,None]>=0)
    orient=np.where(d==0,.5,(d*dtrue)>0)
    order=((orient*stable).sum(-1)/stable.sum(-1)).mean((1,2))
    def balanced(yhat,y,mask):
        # On dev every eligible group has exactly two eligible endpoints.
        require(np.all(mask[:,0]==mask[:,1]),"Only full endpoint pairs on dev")
        pieces=[]
        for positive in (True,False):
            use=mask & ((y>0)==positive)
            signed=yhat[:,:,use]*y[use]
            pieces.append(np.where(signed==0,.5,signed>0).mean((1,2)))
        return .5*(pieces[0]+pieces[1])
    half=balanced(x[...,1:],yx,abs(yx)>=12)
    rel=balanced(v[...,1:,2],t[:,1:,2],yx*t[:,1:,2]<0)
    return np.column_stack([m_r2,ch_r2,order,x_r2,half,rel])

def audit(data,root):
    d=read_json(root/"results.json")
    s=read_json(root/"fit_run.json")
    require(s["id"]==digest(s["config"])==d["id"],"Fit ID")
    require(file_hash(root/"selected_dev.npz")==d["diagnostic_hash"],"Selected dev")
    table=d["candidates"]
    require(len(table)==33,"Missing sites")
    candidates=[f"{k}_{i}" for k in ("image_mean","final_reach") for i in (6,14,24)]
    def criterion(key):
        a=table[key]
        return (max(x["change_rmse"] for x in a.values()),max(x["rmse"] for x in a.values()),
                int(key.split("_")[-1]),key.startswith("final"))
    selected=sorted(candidates,key=criterion)[0]
    require(d["selected"]==selected,"Selection")
    all_markers={}
    for k,value in table.items():
        sub=root/k
        require(complete_shard(sub,d["id"]) and value==read_json(sub/"metrics.json"),"Fit hash")
        all_markers[k]=file_hash(sub/"complete.json")
        for name,r in value.items():
            require(abs(r["change_rmse"]**2-256*(1-r["dev"]["change"]))<1.e-8 and
                    abs(r["rmse"]**2-512*(1-r["dev"]["endpoint"]))<1.e-8,"MSE units")
    colnames=["endpoint","change","order","x","half","relative"]
    ix=make_bank()
    require(digest(ix.tolist())==s["config"]["permutation"],"Shuffle map")
    site,layer=selected.rsplit("_",1)
    raw=data.features(site,int(layer))
    outcome={}
    with np.load(root/selected/"fit.npz",allow_pickle=False) as wp,np.load(root/"selected_dev.npz",allow_pickle=False) as dv:
        np.testing.assert_array_equal(dv["permutation"],ix)
        for direction in DIRECTIONS:
            first,second=direction.split("_to_")
            ids0=FAMILIES[first]
            ids1=FAMILIES[second]
            targets=data.Y[0,:NTR][:,ids0].reshape(180,3)
            goal=data.Y[0,NTR:][:,ids1]
            y=np.concatenate([targets[None],targets[ix]],axis=0).transpose(1,0,2)
            fitted=[]
            max_raw_diff=0.
            for t in range(raw.shape[3]):
                T=raw[0,:NTR][:,ids0,t].mean(2,dtype=float).reshape(180,-1)
                V=raw[0,NTR:][:,ids1,t].mean(2,dtype=float).reshape(90,-1)
                mask=T.max(0)!=T.min(0)
                mu=T[:,mask].mean(0)
                scale=T[:,mask].std(0)
                train=(T[:,mask]-mu)/scale
                ev=(V[:,mask]-mu)/scale
                K=train@train.T
                M=ev@train.T
                pred=[]
                for j,lam in enumerate(wp[direction+"_lambda_level"][t]):
                    rhs=y[:,:,j]
                    beta=np.linalg.solve(K+180*lam*np.eye(180),rhs-rhs.mean(0))
                    pred.append((M@beta+rhs.mean(0)).T.reshape(201,30,3))
                block=np.stack(pred,axis=-1)
                fitted.append(block)
                original=raw[:,NTR:,: ,t].astype(float)@wp[direction+"_w"][t]+wp[direction+"_b"][t]
                delta=np.max(abs(original-dv[direction+"_raw_orders"][t]))
                max_raw_diff=max(delta,max_raw_diff)
                require(delta<1.e-7,"Coefficient reconstruction")
                np.testing.assert_allclose(block[0],dv[direction+"_raw_levels"][t,0][:,ids1],atol=2.e-6,rtol=1.e-7)
            score=quality(np.stack(fitted,axis=1),goal,targets.mean(0))
            held=dv[direction+"_null_draws"]
            truth=table[selected][direction]
            expected=np.array([truth["dev"][k] for k in colnames])
            gap=float(abs(score[1:]-held).max())
            discrepancy=float(abs(score[0]-expected).max())
            require(gap<1.e-6 and discrepancy<1.e-6,"Dual metric disagreement")
            quantiles=.95*np.sort(score[1:],axis=0)[189]+.05*np.sort(score[1:],axis=0)[190]
            np.testing.assert_allclose([truth["null_q95"][k] for k in colnames],quantiles,atol=1.e-6)
            outcome[direction]=dict(observed=score[0],null_q95=quantiles,n_draws=200,
                                max_null_error=gap,max_true_error=discrepancy,max_weight_error=max_raw_diff)
    result=dict(fit_id=s["id"],selected=selected,columns=colnames,source=file_hash(__file__),fit_markers=all_markers,
                dual_check=outcome,all_fit_hash=digest(all_markers),status="pass")
    atomic_json(root/"dual_check.json",numeric(result))
    print("independent check",selected,outcome,flush=True)
