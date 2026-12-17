"""Load the verified train/dev shards and reconstruct signed targets and matched views."""
from __future__ import annotations
import json, math, hashlib, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np
import phase1_inputs as q
import phase1_capture as capture
from phase1_inputs import (LAYERS, LEVELS, VIEWS, BASE, ORDERS, TEMPLATES, require,
                           read_json, file_hash, digest, atomic_json)

NTR=60
NDEV=30
TARGETS=("margin","x","side")
PRIMARY=("image_mean","final_reach")
TEXT=("final_reach","word_reach","final_position","word_position")
SITES=(*capture.SITES,*TEXT)
FAMILIES={"radial":[0,1,2],"arm":[0,3,4]}
DIRECTIONS={"radial_to_arm":("radial","arm"),"arm_to_radial":("arm","radial")}
def numeric(x):
    if isinstance(x,np.ndarray):
        return numeric(x.tolist())
    if isinstance(x,np.generic):
        return numeric(x.item())
    if isinstance(x,dict):
        return {str(k):numeric(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [numeric(v) for v in x]
    if isinstance(x,float):
        require(math.isfinite(x),"Invalid numerical output")
    return x
def labels_from_geometry(gs,rows):
    """All targets come from continuous coordinates. Mirror nuisance fields describe the parent."""
    Y=np.empty((3,len(gs),7,3))
    cues=np.empty((len(gs),7,7))
    design=[]
    for i,g in enumerate(gs):
        require(g["split"]==("train" if i<NTR else "dev") and g["replicate"]==i%(4 if i<NTR else 2),"Wrong split order")
        design.append([g["cell"],g["replicate"],g["L0"],g["m0"],int(g["disagree"])])
        for j,name in enumerate(LEVELS):
            for v,view in enumerate(VIEWS):
                s=rows[view,g["group_id"],name]["labels"]
                bx,by=s["button"]
                px,py=s["pin"]
                d=s["d"]
                L=s["L"]
                m=L-d
                require(math.isclose(d,math.hypot(bx-px,by-py),abs_tol=1e-9,rel_tol=0)
                        and m==s["m"] and (m>=0)==s["reach"],"Margin truth")
                side=1 if bx>px else -1
                require(bx!=px and (side>0)==(s["relative_side"]=="Right"),"Side labels")
                Y[v,i,j]=[m,bx-224,side]
                if v==0:
                    cues[i,j]=[d,L,bx,by,bx-px,by-py,math.dist(s["tip"],s["button"])]
    require(np.array_equal(Y[2],Y[0]) and np.allclose(Y[1],Y[0]*[1,-1,-1],atol=1e-9,rtol=0),"Paired view coordinates")
    require(np.array_equal(Y[0,:,0,0],np.array(design)[:,3]),"Base margin")
    require(((Y[0,:,:,0]-Y[0,:,:1,0])==[0,-16,16,-16,16,0,0]).all(),"Wrong signs")
    design=np.asarray(design,dtype=int)
    for cols in FAMILIES.values():
        endpoints=np.take(Y[0],cols[1:],axis=1)
        realized=endpoints[:,:,1]*endpoints[:,:,2]<0
        require(np.all(realized==design[:,4:5].astype(bool)),"Designated side mismatch")
    return Y,cues,design

def recompute_score(row):
    vals=row["surface_log_probs"]
    a,b=row["candidates"]
    merged=[np.logaddexp(vals[t],vals[t.capitalize()]) for t in (a,b)]
    margin=merged[0]-merged[1]
    require(abs(margin-row["margin"])<1e-8 and row["correct"]==(row["prediction"]==row["answer"]),"Score mismatch")
    return row["margin"]*(row["polarity"] if row["polarity"] is not None else 1)

class Archive:
    def __init__(self,nworkers=5):
        self.cfg,self.gs,self.rows,self.proof=q.load_inputs()
        self.Y,self.cues,self.design=labels_from_geometry(self.gs,self.rows)
        rt=capture.RUNTIME_DIR
        run=read_json(rt/"run.json")
        self.run_id=run["run_id"]
        meta=run["config"]
        require(self.run_id==digest(meta) and meta["source_sha"]==file_hash(capture.__file__)
                and meta["tokens"]==file_hash(BASE/"tokens.json") and meta["input_id"]==self.proof["id"]
                and all(digest(meta[k])==digest(v) for k,v in q.config_meta().items()),"Mismatched capture metadata")
        require(meta["sites"]==list(capture.SITES) and digest(meta["model_processor"])==q.PROCESSOR,"Wrong capture site or processor")
        self.summary=read_json(rt/"summary.json")
        index=read_json(rt/"index.json")
        require(self.summary["run_id"]==self.run_id and self.summary["markers"]==digest(index["markers"]) and
                self.summary["groups"]==90 and self.summary["view_shards"]==len(index["checks"])==len(index["markers"])==270
                and self.summary["prior_max"]<=.1 and self.summary["rows"]==31842,"Missing groups or archive drift")
        all_entries=[(idx,g,v,view) for idx,g in enumerate(self.gs) for v,view in enumerate(VIEWS)]
        self.markers=index["markers"]
        self.checks={(c["group"],c["view"]):c for c in index["checks"]}
        require(len(self.checks)==270 and sum(k["prior_n"] for k in self.checks.values())==2520,"Check count")
        self.vary=any(k.startswith("order_visual") for c in self.checks.values() for k in c["shapes"])
        estimated=3*90*7*3*capture.WIDTH*4*(24+7*(8 if self.vary else 1))
        required_gb=estimated/2**30+5
        if sysmem:=os.environ.get("SLURM_MEM_PER_NODE"):
            require(float(sysmem)/1024>required_gb,"Insufficient allocated memory for dense features")
        if hasattr(os,"sysconf"):
            require(os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")/2**30>required_gb,"Insufficient host memory")
        print("estimated feature GiB",round(estimated/2**30,2),"require with headroom",round(required_gb,2),flush=True)
        self.sites={}
        for site in SITES:
            t,o=(2,2) if site.endswith("_position") else ((4,2) if site in TEXT or self.vary else (1,1))
            # [view, group, image, template, order, layer, feature]
            self.sites[site]=np.empty((3,90,7,t,o,3,capture.WIDTH),dtype=np.float32)
        self.behavior=np.empty((3,90,7,6,2),dtype=np.float64)
        self.mass=np.empty_like(self.behavior)
        self.area=np.empty((3,90,7,3),dtype=np.float64)
        self.masks=np.empty((3,90,7,3,256),dtype=np.float32)
        self.question_counts=Counter()
        with ThreadPoolExecutor(max_workers=nworkers) as ex:
            for stats in ex.map(self._read,all_entries):
                self.question_counts.update(stats)
        require(sum(self.question_counts.values())==31842,"Question count")
        require(np.array_equal(self.masks[0],self.masks[2]) and np.array_equal(self.masks[0].reshape(90,7,3,16,16),
                  self.masks[1].reshape(90,7,3,16,16)[...,::-1]),"Incorrect mask pairing")
        require(all(np.isfinite(a).all() for a in self.sites.values()),"Feature corruption")
        require(np.isfinite(self.behavior).all() and np.isfinite(self.area).all(),"Missing values")
        self.ids=[g["group_id"] for g in self.gs]
        self.fingerprint=digest(dict(run=self.run_id,index=file_hash(rt/"index.json"),summary=file_hash(rt/"summary.json"),
                                     groups=self.ids,inputs=self.proof["id"]))
    def _read(self,task):
        idx,g,v,view=task
        gid=g["group_id"]
        folder=capture.folder(g,view)
        require(file_hash(folder/"complete.json")==self.markers[gid+"/"+view],"Wrong capture files")
        entries=[self.rows[view,gid,k] for k in LEVELS]
        checks=capture.validate_shard(g,view,self.run_id,entries,self.cfg)
        require(checks==self.checks[gid,view],"Changed checks")
        rows=read_json(folder/"rows.json")
        counts=Counter()
        old=capture.prior_rows(gid) if idx>=NTR and v==0 else None
        image_ids={name:[] for name in LEVELS}
        for r in rows:
            j,t,o=r["judgment"],r["template"],r["order"]
            counts[view+"_"+g["split"]+"_"+j]+=1
            aligned=recompute_score(r)
            if t=="P":
                continue
            i=LEVELS.index(r["name"])
            k=TEMPLATES.index((j,t))
            n=ORDERS.index(o)
            if old is not None:
                err=capture.compare(r,old[r["name"],j,t,o])
                require(err==r["prior_abs_error"] and err<=.1,"Dev drift")
            self.behavior[v,idx,i,k,n]=aligned
            self.mass[v,idx,i,k,n]=r["candidate_mass"]
            image_ids[r["name"]].append((r["prompt_length"],r["visual_sha256"]))
        with np.load(folder/"features.npz",allow_pickle=False) as data:
            required={"final","word","visual","masks"}
            for i,name in enumerate(LEVELS):
                sig=image_ids[name]
                require(len(sig)==12 and len(set(a for a,b in sig))==len(set(sig)),"Prompt parity")
                if len(set(b for a,b in sig))>1:
                    required.add("order_visual_"+str(i))
            require(set(data.files)==required and set(checks["shapes"])==required,"Visual/final keys")
            for which in ("final","word"):
                a=data[which]
                require(a.shape==(7,12,3,capture.WIDTH),"Bad text capture")
                for kind,start,end in (("_reach",0,8),("_position",8,12)):
                    self.sites[which+kind][v,idx]=a[:,start:end].reshape(7,(end-start)//2,2,3,capture.WIDTH)
            visual=data["visual"]
            require(visual.shape==(7,3,len(capture.SITES),capture.WIDTH),"Unexpected visual shape")
            for i in range(7):
                key="order_visual_"+str(i)
                if key in required:
                    value=data[key]
                    require(self.vary and value.shape==(12,3,7,capture.WIDTH) and np.array_equal(value[0],visual[i]),"Order map")
                    value=value[:8].reshape(4,2,3,7,capture.WIDTH)
                else:
                    value=visual[i][None,None]
                for j,site in enumerate(capture.SITES):
                    self.sites[site][v,idx,i]=value[:,:,:,j,:]
            m=data["masks"]
            require(m.shape==(7,3,256) and m.min()>=0 and m.max()<=1,"Mask range")
            self.masks[v,idx]=m
            # Pixel area used for the cue model comes from the original full-resolution mask.
            self.area[v,idx]=m.sum(-1)*28**2
            if v==0:
                for i,e in enumerate(entries):
                    for j,obj in enumerate(q.OBJECTS):
                        h=e["masks"][obj]
                        mask=q.read_png(q.SOURCE,h["path"],h["sha256"],"L")
                        require(np.array_equal(q.coverage(mask),m[i,j]),"Mask pooling agreement")
                        self.area[v,idx,i,j]=np.asarray(mask,dtype=float).sum()/255
        return counts
    def features(self,site,block):
        return self.sites[site][...,LAYERS.index(block),:]
