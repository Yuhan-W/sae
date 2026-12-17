"""Conditional sizing for the selected margin probes. No test data, no method selection."""
from __future__ import annotations
import json, math, csv
from pathlib import Path
import numpy as np
from scipy.special import stdtrit
from phase1_data import numeric,require,atomic_json,file_hash,read_json,DIRECTIONS,NTR
KEYS=("endpoint","change","order")
GRID=(60,120,180,240,300,360,420,480,540,600,720,900,1200,1800,2400,3600,4800,6000,7800,9000,12000)
SEED=(20261213,421)
B=20000
NAMES=("point","student_unscreened","proxy_screen","all_H","product_1","product_09")
MAXIMA=np.tile([8000/512,16640/256,1.],2)
LABELS=[f"{d}/{k}" for d in DIRECTIONS for k in KEYS]
def pack(results,arr):
    scores=results["candidates"][results["selected"]]
    design=arr["design"][NTR:]
    require(np.array_equal(design[:,0],np.repeat(np.arange(15),2)),"Dev cell order")
    require(np.array_equal(design[:,4],np.tile([0,1],15)),"Nuisance slots")
    m0=design[:,3]
    widths=((64+abs(m0[:,None]+[-16,16]))**2).mean(1)/512
    w=np.tile(np.stack([widths,np.full(30,65.),np.ones(30)],1),(1,2))
    W=np.sqrt(np.mean(w*w,axis=0))
    values=np.column_stack([arr[d+"_group_"+key] for d in DIRECTIONS for key in KEYS])
    floors=np.array([scores[d]["floors"][k] for d in DIRECTIONS for k in KEYS])
    point=np.array([scores[d]["dev"][k] for d in DIRECTIONS for k in KEYS])
    np.testing.assert_allclose(point,values.mean(0),atol=1e-12)
    require((floors<=1).all() and np.all(floors>=0),"Floor outside the attainable range")
    require(np.all(values<=1) and np.all(values>=1-MAXIMA),"Score range")
    return values.reshape(15,2,6),floors,W
def limit(group_values,weights,n,width):
    # Two possible whole-group score vectors in each of 15 cells.
    # V_c = n0*n1*(group0-group1)^2/((r-1)*N^2), r = N/15.
    r=n//15
    y0=group_values[:,0,:]
    y1=group_values[:,1,:]
    delta=y0-y1
    point=y1.mean(0)+weights@delta/n
    mult=weights*(r-weights)/(r-1)/n**2
    v=mult@np.square(delta)
    denom=(mult**2)@(delta**4)/(r-1)
    h=width*np.sqrt(np.log(40)/(2*n))
    nz=v>0
    half=np.broadcast_to(h,v.shape).copy()
    half[nz]=np.sqrt(v[nz])*stdtrit(v[nz]**2/denom[nz],.975)
    require(np.isfinite(half).all(),"Undefined dev-proxy Student interval")
    mixed=point-h
    mixed[:,5]=point[:,5]-half[:,5]
    return dict(point=point,student_unscreened=point-half,proxy_screen=mixed,all_H=point-h)
def product_bound(group_values,weights,n,lam):
    # The vector is on the quality scale, so lower endpoints equal 1 minus scaled upper loss bounds.
    l=np.tile([lam,lam,.5],2)
    loss=(1-group_values)/MAXIMA
    factors=1-l*loss
    zeros=factors<=0
    logterms=np.log(np.where(zeros,1.,factors))
    def totals(v):
        return weights@(v[:,0]-v[:,1])+n/15*v[:,1].sum(0)
    total=totals(logterms)
    total[totals(zeros.astype(float))>0]=-np.inf
    upper=np.minimum(1.,-np.expm1((np.log(.025)+total)/n)/l)
    return 1-upper*MAXIMA
def summary_for_n(values,floors,W,n,draws=B):
    require(n%60==0,"Balanced blocks")
    r=n//15
    rng=np.random.default_rng([*SEED,n])
    # First row for exactly fixed dev proportions. Never count it as a pseudo-test.
    counts=np.vstack([np.full((1,15),r//2),rng.binomial(r,.5,size=(draws,15))]).astype(float)
    endpoints=limit(values,counts,n,W)
    endpoints.update(product_1=product_bound(values,counts,n,1.),
                     product_09=product_bound(values,counts,n,.9))
    result={}
    for name in NAMES:
        lower=endpoints[name]
        require(np.isfinite(lower).all(),"Missing endpoint")
        ok=lower[1:]>floors
        result[name]=dict(equal_mix=lower[0],equal_mix_all=bool((lower[0]>floors).all()),
                          successes=ok.sum(0),by_direction=[ok[:,:3].all(1).sum(),ok[:,3:].all(1).sum()],
                          joint=int(ok.all(1).sum()))
    return result
def first_n(gap,W):
    if gap<=0:
        return None
    min_real=np.log(40)*W**2/(2*gap**2)
    return 60*(math.floor(min_real/60)+1)
def run(root):
    results=read_json(root/"results.json")
    path=root/"selected_dev.npz"
    require(results["diagnostic_hash"]==file_hash(path),"Bad selected predictions")
    with np.load(path,allow_pickle=False) as arr:
        values,floors,W=pack(results,arr)
        average=values.mean((0,1))
        gap=average-floors
        components=[]
        for j,label in enumerate(LABELS):
            base=(512,256,None)[j%3]
            passable=first_n(gap[j],W[j])
            row=dict(name=label,mean=average[j],floor=floors[j],gap=gap[j],hb_RMS_width=W[j],
                     hb_60_best=1-W[j]*np.sqrt(np.log(40)/120),hb_first_equal_mix=passable)
            if base is not None:
                row.update(rmse=np.sqrt((1-average[j])*base),rmse_ceiling=np.sqrt((1-floors[j])*base))
            components.append(row)
        pc={}
        for d in DIRECTIONS:
            z=arr[d+"_null_draws"]
            pc[d]=np.quantile(z,[.9,.95,.99],axis=0,method="linear")
        corr=[]
        for i in range(3):
            a=values[:,:,i].ravel()
            b=values[:,:,i+3].ravel()
            corr.append(np.corrcoef(a,b)[0,1] if a.std()>0 and b.std()>0 else None)
    grid={str(n):summary_for_n(values,floors,W,n,draws=B) for n in GRID}
    implied={k:next((n for n in GRID if grid[str(n)][k]["joint"]>=.9*B),None) for k in NAMES}
    proj={str(n):results["capture"]["seconds_this_job"]*(n/90)/3600 for n in GRID}
    plan=Path(__file__).with_name("planning-scope.md")
    if not plan.exists():
        plan=Path(__file__).resolve().parents[2]/"planning-scope.md"
    output=dict(protocol="Conditional planning only",source=file_hash(__file__),seed=SEED,
             plan=file_hash(plan),draws=B,levels=LABELS,
             selected=results["selected"],fit_id=results["id"],results_source=file_hash(root/"results.json"),
             component=components,point_shortfalls=[LABELS[i] for i in np.flatnonzero(gap<=0)],
             all_positive=bool((gap>0).all()),assumption_grid=grid,first90=implied,
             null_quantiles=pc,group_correlations=corr,rough_gpu_hours_for_n_new_groups=proj)
    atomic_json(root/"planning.json",numeric(output))
    with (root/"planning.csv").open("w",encoding="utf8",newline="") as stream:
        w=csv.writer(stream,lineterminator="\n")
        w.writerow(["N","method","draws","joint","radial_to_arm","arm_to_radial","equal_mix_all",*LABELS])
        for n in GRID:
            for m in NAMES:
                d=grid[str(n)][m]
                w.writerow([n,m,B,d["joint"],*d["by_direction"],d["equal_mix_all"],*d["successes"]])
    print("planning",output["point_shortfalls"],implied,flush=True)
