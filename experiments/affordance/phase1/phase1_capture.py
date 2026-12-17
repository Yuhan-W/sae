"""Single-GPU train/dev extraction. Run from the Q4 source root."""
from __future__ import annotations
import os, time, sys, platform, math, json, hashlib, argparse
from collections import Counter
from pathlib import Path
import phase1_inputs as q
import numpy as np
from phase1_inputs import (BASE, ROOT, require, read_json, atomic_json, digest, file_hash,
                          LAYERS, LEVELS, VIEWS, TEMPLATES, ORDERS, OLD_DEV, bh)
from experiments.visual_binding.common import atomic_npz, complete_shard, finish_shard

WIDTH=3584
SITES=("image_mean","arm","button","base","arm_fixed","button_fixed","base_fixed")
RUNTIME_DIR=BASE/"captures"
def visual_weights(current,reference):
    m=np.vstack([np.ones((1,256)),current,reference])
    require(m.shape==(7,256) and np.all(m>=0) and np.all(m.sum(1)>0),"Pool weights")
    return (m/m.sum(axis=1,keepdims=True)).astype(np.float32)
def pool(visual,weights):
    require(visual.shape==(3,256,WIDTH),"Visual grid")
    return weights@visual
def labels(entry,cfg,j):
    s=entry["labels"]
    if j=="reach_pos":
        return "yes" if s["reach"] else "no"
    if j=="reach_neg":
        return "no" if s["reach"] else "yes"
    if j=="position":
        return s["relative_side"].lower()
    flag,answer=bh._probe_targets(s,cfg)[j]
    require(flag,"Ineligible probe")
    return answer
def question_metadata(entry,cfg,p):
    j,t,o,text=p
    return dict(judgment=j,template=t,order=o,prompt=text,candidates=list(bh.OPTIONS[j]),
                first_listed=bh.OPTIONS[j][ORDERS.index(o)],polarity=bh.POLARITY.get(j),answer=labels(entry,cfg,j))
def prior_rows(gid):
    d=OLD_DEV/"groups"/gid
    require(gid.startswith("dev_") and complete_shard(d,read_json(OLD_DEV/"run.json")["run_id"]),"Missing historical dev shard")
    rows=read_json(d/"rows.json")
    index={(r["image_name"],r["judgment"],r["template"],r["order"]):r for r in rows}
    require(len(rows)==len(index)==84 and all(r["group_id"]==gid and r["wording"]=="P1" and
            r["schedule"]=="full" for r in rows),"Prior row count or prompt schedule")
    return index
def compare(row,old):
    for k in ("prompt","answer","first_listed","candidates","token_ids","polarity"):
        require(row[k]==old[k],"Prior mismatch "+k)
    return abs(row["margin"]-old["margin"])
def array_hash(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()
def compare_cache(one,two):
    # Recompute a duplicate before ever using its cached result.
    require(digest(one[0])==digest(two[0]),"Blank scores differ")
    for a,b in zip(one[1:],two[1:]):
        require(np.array_equal(a,b),"Blank tensor mismatch")

class ScoreCall:
    """Keep the original scorer, including its multi-token path, on this one prefix."""
    def __init__(self,backend,inputs,logits,text):
        self.b,self.i,self.l,self.text=backend,inputs,logits,text
    def prepare(self,image,questions):
        require(questions==[self.text],"Score prompt")
        return self.i
    def score(self,inputs,surfaces):
        require(inputs is self.i,"Score input")
        return self.b.score(inputs,surfaces,prefix_logits=self.l)

class Capture:
    def __init__(self,backend,token_data):
        self.b=backend
        self.tokens={(j,t,o,text):(ids,pos) for j,t,o,text,ids,pos in token_data["prompts"]}
        self.cache={}
        self.replayed=set()
        self.stats=Counter()
        self.parity=set()
        self.candidates=token_data["candidates"]

    def compute(self,im,p):
        import torch
        j,t,o,text=p
        ids,pos=self.tokens[p]
        inputs=self.b.prepare(im,[text])
        require(inputs["input_ids"][0].tolist()==ids and bool(inputs["attention_mask"].all()),"Prompt layout")
        require(inputs["image_grid_thw"].tolist()==[[1,32,32]],"Grid")
        mask=inputs["input_ids"]==self.b.model.config.image_token_id
        require(int(mask.sum())==256,"Merged count")
        if pos is not None:
            require(pos>int(torch.nonzero(mask[0])[-1,0]),"Question token precedes image")
        word={}
        handles=[]
        def get_word(key):
            def hook(module,args,output):
                state=output[0] if isinstance(output,tuple) else output
                word[key]=state[0,pos].detach().float().cpu().numpy()
            return hook
        try:
            if pos is not None:
                for layer in LAYERS:
                    handles.append(self.b.model.model.language_model.layers[layer].register_forward_hook(get_word(layer)))
            logits,save=self.b.forward(inputs,capture=pos is not None,logit_start=-1)
        finally:
            for handle in handles:
                handle.remove()
        self.stats["scheduled_forwards"]+=1
        # Score numerical surfaces with a fixed dummy truth. Attach labels only after any cache lookup.
        stub=dict(prompt=text,candidates=list(bh.OPTIONS[j]),first_listed=bh.OPTIONS[j][ORDERS.index(o)],
                  polarity=bh.POLARITY.get(j),answer=bh.OPTIONS[j][0])
        out=bh._score_row(stub,im,ScoreCall(self.b,inputs,logits,text))
        score={k:v for k,v in out.items() if k not in stub and k!="correct"}
        require(all(score["token_ids"][k]==self.candidates[k] for k in score["token_ids"]),"Candidate IDs")
        self.stats["suffix_forwards"]+=int(any(v>1 for v in score["n_tokens"].values()))
        if pos is None:
            return score,None,None,None
        fin=np.stack([save[f"last_{l}"][0] for l in LAYERS])
        words=np.stack([word[l] for l in LAYERS])
        vis=np.stack([save[f"visual_{l}"][0] for l in LAYERS])
        require(fin.shape==words.shape==(3,WIDTH) and vis.shape==(3,256,WIDTH),"Layer dimensions")
        # Validate single-forward word hooks against the stock explicit-position API.
        if p not in self.parity:
            logits2,explicit=self.b.forward(inputs,capture=True,patch_positions=torch.tensor([pos],device=self.b.device),
                                            logit_start=-1)
            require(torch.equal(logits,logits2),"Explicit replay logits")
            require(all(np.array_equal(word[l],explicit[f"last_{l}"][0]) and
                        np.array_equal(save[f"visual_{l}"],explicit[f"visual_{l}"]) for l in LAYERS),"Explicit hook parity")
            direct=bh._score_row(stub,im,self.b)
            require(digest(out)==digest(direct),"Stock scoring mismatch")
            self.stats["extra_replay_forwards"]+=2
            self.stats["suffix_forwards"]+=int(any(v>1 for v in score["n_tokens"].values()))
            self.parity.add(p)
        return score,fin,words,vis

    def get(self,im,entry,p):
        if entry["view"]!="blank":
            return self.compute(im,p),False
        # The run, pixel hash, exact text, template, order and fixed layout define this cache.
        # Ground truth and masks are never part of a cached score or pooled feature.
        key=(entry["image_sha256"],p)
        if key in self.replayed:
            self.stats["blank_cache_hits"]+=1
            return self.cache[key],True
        val=self.compute(im,p)
        if key in self.cache:
            compare_cache(val,self.cache[key])
            self.replayed.add(key)
        else:
            self.cache[key]=val
        return val,False

    def image(self,entry,im,weights,cfg,old):
        rows=[]
        anchor=None
        layouts={}
        finals,words,pools=[],[],[]
        visual_ids=[]
        for r,p in enumerate(q.prompts(entry,cfg)):
            j,t,o,text=p
            (score,fin,word,vis),hit=self.get(im,entry,p)
            row=dict(**question_metadata(entry,cfg,p),**score,cache_hit=hit,name=entry["name"],
                     group=entry["group_id"],view=entry["view"],image_sha256=entry["image_sha256"])
            row["correct"]=row["answer"]==row["prediction"]
            if old is not None and r<12:
                row["prior_abs_error"]=compare(row,old[entry["name"],j,t,o])
            rows.append(row)
            if r>=12:
                require(fin is None and word is None and vis is None,"Unexpected probe tensor")
                continue
            require((j,t)==TEMPLATES[r//2] and o==ORDERS[r%2],"Paired order")
            ids,pos=self.tokens[p]
            row["predicate_id"]=ids[pos]
            row["predicate_index"]=pos
            row["prompt_length"]=len(ids)
            finals.append(fin)
            words.append(word)
            vh=array_hash(vis)
            visual_ids.append(vh)
            if len(ids) in layouts:
                require(layouts[len(ids)]==vh,"Unequal visual prefix in matched layouts")
            layouts[len(ids)]=vh
            row["visual_sha256"]=vh
            if anchor is None:
                anchor=(vh,pool(vis,weights))
            pools.append(anchor[1] if anchor[0]==vh else pool(vis,weights))
        require(len(pools)==12,"Prompt count")
        distinct=len(set(visual_ids))
        self.stats["images"]+=1
        self.stats["unequal_across_lengths"]+=int(distinct>1)
        require(all(np.isfinite(a).all() for a in (finals,words,pools)),"Nonfinite activations")
        return np.stack(finals),np.stack(words),np.stack(pools) if distinct>1 else pools[0],rows

def folder(g,view):
    return RUNTIME_DIR/"groups"/g["group_id"]/view
def filenames():
    return ["features.npz","rows.json","checks.json"]
def validate_shard(g,view,run_id,entries,cfg,verify_bytes=True):
    d=folder(g,view)
    if verify_bytes:
        require(complete_shard(d,run_id),"Incomplete view")
    tag=read_json(d/"complete.json")
    require(tag["run_id"]==run_id and sorted(tag["files"])==sorted(filenames()),"Wrong checkpoint")
    rows=read_json(d/"rows.json")
    expected=[(e,p) for e in entries for p in q.prompts(e,cfg)]
    require(len(expected)==len(rows),"Missing prompts")
    for row,(e,p) in zip(rows,expected,strict=True):
        key=question_metadata(e,cfg,p)
        require(all(key[k]==row[k] for k in key) and row["group"]==g["group_id"] and row["view"]==view and
                row["name"]==e["name"] and row["image_sha256"]==e["image_sha256"],"Score/feature join")
    checks=read_json(d/"checks.json")
    require(checks["source"]==digest(entries) and checks["rows"]==len(rows) and
            checks["run_id"]==run_id,"Input binding")
    return checks

def capture_one(cap,g,view,run_id,entries,cfg,job):
    d=folder(g,view)
    if complete_shard(d,run_id):
        return validate_shard(g,view,run_id,entries,cfg,False)
    start=time.monotonic()
    before=cap.stats.copy()
    features={}
    scores=[]
    finals=[]; words=[]; visual=[]; masks=[]
    old=prior_rows(g["group_id"]) if view=="original" and g["split"]=="dev" else None
    for i,entry in enumerate(entries):
        im,m=q.read_view(entry)
        masks.append(m)
        weights=visual_weights(m,masks[0])
        fin,word,pools,rows=cap.image(entry,im,weights,cfg,old)
        finals.append(fin)
        words.append(word)
        scores.extend(rows)
        if pools.ndim==4:
            features["order_visual_"+str(i)]=pools
            pools=pools[0]
        visual.append(pools)
    features.update(final=np.stack(finals),word=np.stack(words),visual=np.stack(visual),masks=np.stack(masks))
    prior=[r["prior_abs_error"] for r in scores if "prior_abs_error" in r]
    require(len(prior)==(84 if old is not None else 0),"Historical row count")
    require(all(np.isfinite(a).all() for a in features.values()),"Nonfinite saved values")
    atomic_npz(d/"features.npz",**features)
    atomic_json(d/"rows.json",scores)
    counts=dict(cap.stats-before)
    checks=dict(job=job,group=g["group_id"],view=view,run_id=run_id,source=digest(entries),counts=counts,
                prior_n=len(prior),prior_max=max(prior,default=0),prior_sum=sum(prior),rows=len(scores),
                shapes={k:list(a.shape) for k,a in features.items()},seconds=time.monotonic()-start)
    atomic_json(d/"checks.json",checks)
    finish_shard(d,run_id,filenames())
    return validate_shard(g,view,run_id,entries,cfg)
def run():
    import torch, transformers, PIL
    from experiments.visual_binding.model import Backend,visual_geometry
    start=time.monotonic()
    job=os.environ["SLURM_JOB_ID"]
    require(torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name(0),"Expected one A100")
    require(os.environ["HF_HUB_OFFLINE"]=="1","Use cached model")
    require(file_hash(BASE/"input_id.json")=="bbe11b4dae3c118a0c7ccdeae1a2dbe6bebf24a3f7ceb99efe74be9b3980de76" and file_hash(BASE/"tokens.json")=="912f3fd452e5cd0a719b3c42ba426a1f3bfe8c414847779fc003eb8b1b2b2ff3","CPU input audit")
    cfg,gs,plan,proof=q.load_inputs()
    token_data=read_json(BASE/"tokens.json")
    require(token_data["inputs"]==proof["id"] and token_data["processor"]==q.PROCESSOR,"Token binding")
    require(len(token_data["prompts"])==58 and all(len(z)==1 for z in token_data["candidates"].values()),"Candidate audit")
    require(sum(n["reach"]+n["position"]+n["probes"] for n in proof["counts"].values())==31842,"Workload")
    old_meta=read_json(OLD_DEV/"run.json")
    old=old_meta["spec"]["config"]
    require(old["dataset_id"]==q.DATASET and digest(old["model"]["processor"])==q.PROCESSOR and
            old["model"]["revision"]==q.REV and old["model"]["model"]==q.MODEL,"Historical comparison")
    torch.manual_seed(q.SEED)
    torch.cuda.manual_seed_all(q.SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    print("load",job,torch.cuda.get_device_name(0),proof["id"],flush=True)
    b=Backend.load(q.MODEL,q.REV,"cuda","bfloat16",list(LAYERS),8,448)
    require(digest(b.processor_spec())==q.PROCESSOR,"Incompatible processor")
    require(b.processor.image_processor.merge_size==2,"Unexpected merge")
    yx=visual_geometry([1,32,32],2,448,[{"shape":"circle"},{"shape":"square"}],.05)["merged_yx"]
    require(np.array_equal(yx,np.indices((16,16)).reshape(2,-1).T),"Non-raster order")
    conf=dict(**q.config_meta(),model_processor=b.processor_spec(),source_sha=file_hash(__file__),
              input_id=proof["id"],tokens=file_hash(BASE/"tokens.json"),sites=SITES,smoke=q.SMOKE,
              historical=old_meta["run_id"],software=[platform.python_version(),np.__version__,PIL.__version__,
              str(torch.__version__),str(torch.version.cuda),transformers.__version__],gpu=torch.cuda.get_device_name(0),
              attention="sdpa",use_cache=False)
    run_id=digest(conf)
    q.exact(RUNTIME_DIR/"run.json",dict(run_id=run_id,config=conf))
    cap=Capture(b,token_data)
    order=[next(g for g in gs if g["group_id"]==key) for key in q.SMOKE]+[g for g in gs if g["group_id"] not in q.SMOKE]
    require(len(order)==90 and len(set(g["group_id"] for g in order))==90,"Worklist")
    checks=[]
    loaded=time.monotonic()
    print("ready",run_id,"load",round(loaded-start,2),flush=True)
    for idx,g in enumerate(order,1):
        for view in VIEWS:
            entries=[plan[view,g["group_id"],key] for key in LEVELS]
            checks.append(capture_one(cap,g,view,run_id,entries,cfg,job))
        print("groups",idx,g["group_id"],"elapsed",round(time.monotonic()-start,2),dict(cap.stats),flush=True)
        if idx==len(q.SMOKE):
            require(sum(x["prior_n"] for x in checks)==84,"Smoke missed dev comparison")
            # Cross-session numerical drift is logged for all dev prompts.
            # Large deviations stop capture before the remaining groups.
            require(max(x["prior_max"] for x in checks)<=.10,"Check archive drift before proceeding")
            elapsed=time.monotonic()-loaded
            projected=loaded-start+elapsed*len(order)/idx
            smoke=dict(job=job,run_id=run_id,seconds=elapsed,projected_seconds=projected,
                       prior_max=max(x["prior_max"] for x in checks),counts=dict(cap.stats),
                       explicit_prompt_parity=len(cap.parity),gpu_peak_bytes=torch.cuda.max_memory_allocated())
            atomic_json(RUNTIME_DIR/f"smoke_{job}.json",smoke)
            print("smoke",smoke,flush=True)
            require(projected<=5*3600,"Reproject Phase 1 budget")
    totals=Counter()
    for ch in checks:
        totals.update(ch["counts"])
    rows=sum(x["rows"] for x in checks)
    require(rows==31842 and totals["scheduled_forwards"]+totals["blank_cache_hits"]==rows and
            totals["images"]==1890 and sum(x["prior_n"] for x in checks)==2520,"Completeness")
    markers={g["group_id"]+"/"+v:file_hash(folder(g,v)/"complete.json") for g in gs for v in VIEWS}
    summary=dict(run_id=run_id,job=job,groups=len(gs),view_shards=len(checks),rows=rows,counts=dict(totals),
                 seconds_this_job=time.monotonic()-start,load_seconds=loaded-start,
                 prior_max=max(x["prior_max"] for x in checks),prior_mae=sum(x["prior_sum"] for x in checks)/2520,
                 parity_prompts_this_job=len(cap.parity),gpu_peak_bytes=torch.cuda.max_memory_allocated(),markers=digest(markers))
    atomic_json(RUNTIME_DIR/"index.json",dict(markers=markers,checks=checks))
    atomic_json(RUNTIME_DIR/"summary.json",summary)
    print("COMPLETE",summary,flush=True)
if __name__=="__main__":
    require(sys.argv[1:]==["train-dev"],"Only train-dev allowed")
    run()
