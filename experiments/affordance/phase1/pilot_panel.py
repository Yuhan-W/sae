"""Score only the independent diagnostic panels with the locked paired training sizes."""
from __future__ import annotations
import os,sys,time,zipfile
os.environ["CUDA_VISIBLE_DEVICES"]=""
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import pilot_data as data
import pilot_fit as fit
from pilot_data import PILOT,FAMILY,DIRECTIONS,PRIORS,require,file_hash,digest,read_json
from phase1_data import numeric,atomic_json
from experiments.visual_binding.common import atomic_npz,complete_shard

def bounded(p):
    return np.clip(p,[-64,-224,-np.inf],[64,224,np.inf])
def corr(x,y):
    return np.corrcoef(x.ravel(),y.ravel())[0,1] if x.std()>0 and y.std()>0 else None
def mean_eligible(score,eligible):
    count=eligible.sum(1)
    use=count>0
    require(use.any(),"No eligible groups")
    return ((score*eligible).sum(1)[use]/count[use]).mean()
def signs(score,truth,eligible):
    require(np.all(eligible[:,0]==eligible[:,1]),"Both endpoints required per eligible group")
    credit=.5+.5*np.sign(score*truth)
    byclass=[credit[eligible&(truth>0)].mean(),credit[eligible&(truth<0)].mean()]
    require(np.isfinite(byclass).all(),"Eligible signs")
    return sum(byclass)/2
def subscores(mse,loss,ordering,truth,design):
    out={}
    for name,col in (("length",2),("reference_margin",3),("disagreement",4)):
        vals=design[:,col]
        group={}
        for k in np.unique(vals):
            w=vals==k
            group[str(k)]=dict(n=w.sum(),global_endpoint=1-mse[w].mean()/512,
              subset_endpoint=1-mse[w].mean()/np.square(truth[w]).mean(),change=1-loss[w].mean()/256,
              order=ordering[w].mean(),rmse=np.sqrt(mse[w].mean()),change_rmse=np.sqrt(loss[w].mean()))
        out[name]=group
    return out
def margin_metrics(z,y):
    m=z[:,:,0]
    target=y[:,1:,0]
    diff=m[:,1:]-m[:,:1]
    truth=target-y[:,:1,0]
    require(np.all(truth==[-16,16]),"Signed pair")
    same=(target>=0)==(y[:,:1,0]>=0)
    require(np.all(same.any(1)) and int(same.sum())*5==len(m)*7,"Ordering count")
    endpoint=np.square(m[:,1:]-target).mean(1)
    change=np.square(diff-truth)
    group=change.mean(1)
    score=.5+.5*np.sign(truth*diff)
    order=(same*score).sum(1)/same.sum(1)
    amp=(m[:,2]-m[:,1])*.5
    amplitude=np.square(amp-16)
    center=np.square(m[:,1:].mean(1)-m[:,0])
    np.testing.assert_allclose(group,amplitude+center,atol=1.e-8)
    summary=dict(n_groups=len(z),n_endpoints=len(z)*2,rmse=np.sqrt(endpoint.mean()),change_rmse=np.sqrt(group.mean()),
          endpoint=1-endpoint.mean()/512,change=1-group.mean()/256,order=order.mean(),gain=(diff/truth).mean(),
          endpoint_mae=abs(m[:,1:]-target).mean(),change_mae=abs(diff-truth).mean(),
          endpoint_nrmse=np.sqrt(endpoint.mean()/512),change_nrmse=np.sqrt(group.mean()/256),
          signed_pair=diff.mean(0),amplitude_mse=amplitude.mean(),center_mse=center.mean())
    for key,mask in (("same",same),("crossing",~same)):
        summary[key]=dict(n_groups=mask.any(1).sum(),n_edits=mask.sum(),rmse=np.sqrt(mean_eligible(change,mask)),
             order=mean_eligible(score,mask),gain=mean_eligible(diff/truth,mask))
    return summary,endpoint,group,order
def score(p,Y,design,behavior,cols,source,setting,cue_raw):
    target=Y[:,cols]
    given=target[:,1:,1]
    relative=target[:,1:,2]
    half=abs(given)>=12
    conflict=given*relative<0
    require(np.all(conflict==design[:,4:5].astype(bool)) and conflict.sum()==len(Y),"Relative subset")
    true=target[:,1:,0]
    require(np.square(true).mean()==512,"Margin baseline")
    original,mirror,blank=[bounded(z[:,cols]) for z in p]
    main,end,change,order=margin_metrics(original,target)
    raw=margin_metrics(p[0][:,cols],target)[0]
    within=margin_metrics(bounded(p[0][:,source]),Y[:,source])[0]
    benchmark=np.square(given-setting["train_center"][1]).mean()
    require(benchmark>0,"Coordinate center")
    def scores(z):
        b=z[:,1:]
        rx=np.square(b[:,:,1]-given)
        return dict(endpoint=1-np.square(b[:,:,0]-true).mean()/512,x_rmse=np.sqrt(rx.mean()),x=1-rx.mean()/benchmark,
             half=signs(b[:,:,1],given,half),relative=signs(b[:,:,2],relative,conflict))
    real,empty=map(scores,(original,blank))
    np.testing.assert_allclose(real["endpoint"],main["endpoint"],atol=1.e-12)
    mirror_control={}
    for k,j,truth,mask in (("half",1,given,half),("relative",2,relative,conflict)):
        pair=(original[:,1:,j]*truth>0)&(mirror[:,1:,j]*truth<0)
        mirror_control[k]=dict(n=mask.sum(),groups=mask.any(1).sum(),both=mean_eligible(pair,mask),
                      sum=mean_eligible(original[:,1:,j]+mirror[:,1:,j],mask),
                      counts=[(mask&(truth>0)).sum(),(mask&(truth<0)).sum()])
    levels,delta=fit.drifting(p,cols)
    active={k:np.median(v) for k,v in levels.items()}
    anchor=min(active.values())
    require(anchor>0,"Positive active response")
    drift={}
    for k,a in delta.items():
        q95=np.quantile(abs(a),.95)
        drift[k]=dict(q95=q95,signed=a.mean(),mae=abs(a).mean(),fresh_ratio=q95/anchor,
                      old_dev_q95=setting["q95"][k],old_dev_calibrated=setting["calibrated"][k],
                      n_groups=len(a),at_or_above=(abs(a)>=anchor).any(1).sum())
    cue={}
    for name,array in cue_raw.items():
        u=array[:,cols]
        clipped=u.clip(-64,64)
        loss=np.square(clipped[:,1:]-clipped[:,:1]-[-16,16]).mean(1)
        cue[name]=dict(clips=(abs(u)>64).sum(),endpoint=1-np.square(clipped[:,1:]-true).mean()/512,
               raw_change=1-np.square(u[:,1:]-u[:,:1]-[-16,16]).mean()/256,change=1-loss.mean()/256,
               mse_contrast=(loss-change).mean())
    z=behavior[0][:,cols[1:],:4].mean((2,3))
    return dict(margin=main,raw=raw,within=within,subgroups=subscores(end,change,order,true,design),control=real,
          raw_control=scores(p[0][:,cols]),blank=empty,blank_gain={k:real[k]-empty[k] for k in ("endpoint","x","half","relative")},
          reversal=mirror_control,x_denominator=benchmark,x_as_relative=signs(original[:,1:,1],relative,conflict),
          clips=(abs(p)>np.array([64,224,np.inf])).sum((1,2)),n_per_view=len(Y)*7,
          active=active,drift=drift,cues=cue,behavior_corr=corr(p[0][:,cols[1:],0],z)),np.stack([end,change,order],1)
def paired(small,large):
    # Paired deltas computed from the same groups. Advantage for large is positive.
    gain=(large-small)*[-1/512,-1/256,1]
    return dict(average=dict(zip(("endpoint","change","order"),gain.mean(0))),
                improved=(gain>0).sum(0),same=(gain==0).sum(0),declined=(gain<0).sum(0),n=len(gain))

def run(tag,token,output):
    begin=time.monotonic()
    folder=PILOT/("freeze_"+tag)
    require(token==file_hash(folder/"complete.json") and (PILOT/("freeze_"+tag+".code")).read_text().strip()=="0",
            "Confirm the training-only parameter seal before scoring new data")
    frozen=read_json(folder/"parameters.json")
    require(complete_shard(folder,digest(frozen)) and frozen["weights"]==file_hash(folder/"weights.npz"),"Weights")
    require(frozen["panels_scored"]==0 and frozen["methods"]==data.scripts() and frozen["tag"]==tag,"Analysis lock")
    archive=data.inputs()
    require(archive.run==frozen["capture"],"Capture identity")
    dst=PILOT/("panel_"+output)
    dst.mkdir(exist_ok=False)
    parts=[data.subset(archive,k) for k in ("panela","panelb")]
    both=data.combine(*parts)
    behavior=np.concatenate([a.behavior for a in parts],axis=1)
    mass=np.concatenate([a.mass for a in parts],axis=1)
    trained=set(frozen["add_training"]+frozen["original_training"]+frozen["old_dev"])
    require(len(trained)==150 and len(set(both.ids))==len(both.ids)==120 and not set(both.ids)&trained,"Source overlap")
    require(archive.meta["rows"]==sum(a.rows for a in parts)+frozen["add_rows"],"Row count")
    arrays=dict(behavior=behavior,mass=mass,design=both.design,labels=both.y,cues=both.cues,areas=both.area)
    slices=dict(combined=slice(0,120),panela=slice(0,60),panelb=slice(60,120))
    results={}
    with np.load(folder/"weights.npz",allow_pickle=False) as wp:
        for d,(src,test) in DIRECTIONS.items():
            other=FAMILY[test]
            scores={}; errors={}
            for size in fit.CHOICES:
                prefix=size+"_"+d
                w,b=wp[prefix+"_weight"],wp[prefix+"_offset"]
                setting=frozen["settings"][size][d]
                np.testing.assert_array_equal(setting["penalties"],PRIORS[d])
                a=both.x@w+b
                require(a.shape==(3,120,7,3) and np.isfinite(a).all(),"Predictions")
                arrays[prefix+"_raw"]=a
                scale=fit.scale_errors(setting["scale_coefficients"],both.cues,both.design,other,a[0])
                arrays[prefix+"_scale_mse"]=scale
                cues=fit.predict_cues(setting["cues"],both)
                for cue,v in cues.items():
                    arrays[prefix+"_cue_"+cue]=v
                for name,s in slices.items():
                    out,e=score(a[:,s],both.y[s],both.design[s],behavior[:,s],other,FAMILY[src],
                                  setting,{k:v[s] for k,v in cues.items()})
                    out["probe_scale"]=fit.scale_summary(scale[s],both.design[s])
                    scores.setdefault(name,{})[size]=out
                    errors.setdefault(name,{})[size]=e
                arrays[prefix+"_errors"]=errors["combined"][size]
            for name,sets in errors.items():
                scores[name]["paired"]=paired(sets["n60"],sets["n120"])
                for key,value in scores[name]["paired"]["average"].items():
                    expected=scores[name]["n120"]["margin"][key]-scores[name]["n60"]["margin"][key]
                    np.testing.assert_allclose(value,expected,atol=1.e-12,rtol=0)
            results[d]=scores
    atomic_npz(dst/"panel.npz",**arrays)
    summary=dict(scope="Independent diagnostic groups. No official tests.",ids=both.ids,block_order=["panela","panelb"],
           roster=archive.pre["config"]["roster"],rows=[s.rows for s in parts],job=os.environ.get("SLURM_JOB_ID"),
           freeze=token,original=frozen["original"],capture=frozen["capture"],results=results,
           predictions=file_hash(dst/"panel.npz"),software=frozen["methods"],seconds=time.monotonic()-begin)
    atomic_json(dst/"panel.json",numeric(summary))
    files={name:dst/name for name in ("panel.npz","panel.json")}
    files.update({name:folder/name for name in ("weights.npz","parameters.json","complete.json")})
    files.update({name:data.CAPTURE/name for name in ("run.json","smoke.json","summary.json","index.json")})
    files["preflight.json"]=PILOT/"preflight.json"
    path=PILOT/("q4_p1_extension_20261217_"+output+".zip")
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for name,file in files.items():
            z.write(file,name)
        import json
        z.writestr("hashes.json",json.dumps({name:file_hash(file) for name,file in files.items()},sort_keys=True))
    with zipfile.ZipFile(path) as z:
        require(all(data.q.sha(z.read(name))==file_hash(file) for name,file in files.items()),"Archive integrity")
    print("COMPLETE",path.name,path.stat().st_size,file_hash(path),flush=True)
if __name__=="__main__":
    require(len(sys.argv)==4 and sys.argv[1].isalnum() and len(sys.argv[2])==64 and sys.argv[3].isalnum(),
            "Parameter ID, parameter SHA and new panel ID")
    run(*sys.argv[1:])
