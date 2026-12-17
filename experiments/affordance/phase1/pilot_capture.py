"""One A100 for the independent training-size pilot. No test inputs or fit selection."""
from __future__ import annotations
import sys,os,time,platform
from collections import Counter
import numpy as np
import pilot_inputs as p
from pilot_inputs import (PILOT,CAPTURE,BASE,c,q,SMOKE,LEVELS,VIEWS,require,file_hash,digest,read_json,exact)
from experiments.visual_binding.common import complete_shard

def pixels(preflight_sha):
    # Both scripts and dependency versions differ. Compare actual decoded pixels to the
    # exhaustive replay by the archived v1 generator under its original dependencies.
    check=PILOT/"p1_pixel_check.json"
    require((BASE/"renderer_audit.code").read_text().strip()=="0" and
            file_hash(check)=="5e2f0df9c3ec19f9afdc01578eecb9c698a5a8064b0ff23cc7946ca4444abef1","Pixel audit")
    result=read_json(check)
    s=result["summary"]
    require(s["versions_v1"]==["2.2.6","12.3.0","5047a1286f7234b27433a06574d2ac9403e093298b243ff562440f271c59c123"] and
            s["versions_burst"]==[np.__version__,p.ds.PILLOW_VERSION,file_hash(p.ds.__file__)],"Rendering versions")
    require(s["program"]==file_hash(BASE/"pilot_audit.py") and s["preflight"]==preflight_sha and
            s["roster"]==p.ROSTER and not s["pixel_mismatches"] and s["previous"]==q.DATASET and
            s["pilot"]==read_json(PILOT/"preflight.json")["config"]["dataset"],"Renderer linkage")
    require(len(result["original"])==990 and len(result["pilot"])==1980 and s["labels"]==["rgb","arm","button","base"],
            "Image and mask coverage")
    require(digest(result["original"])==s["old_pixels"]=="87aecb5ac13300270e1a0fc3c8fcb23c8d7e8c354b23edb2a8ca32e6ad8ce3ab"
            and digest(result["pilot"])==s["pilot_pixels"]=="dc517f5a9c3ab89b8770e4c7c3fa982af3febaf18021392a9facdea5a4f662ff",
            "Decoded raster parity with historical v1")
    return dict(sha256=file_hash(check),**s)
def parity(model,tokens):
    # Only the existing original train reference is repeated. It is excluded from the 180 new groups.
    ref="train_c02_r1"
    proof=read_json(BASE/"input_id.json")
    parent=BASE/"inputs/train/manifest.json"
    require(file_hash(parent)==proof["hashes"]["original/train"],"Train manifest")
    entry=next(r for r in read_json(parent)["entries"] if r["group_id"]==ref and r["name"]=="reference")
    require(entry["split"]=="train" and entry["view"]=="original","Original train only")
    im=q.read_png(p.OLD,entry["image"],entry["image_sha256"],"RGB")
    masks=np.stack([q.coverage(q.read_png(p.OLD,entry["masks"][obj]["path"],
                                      entry["masks"][obj]["sha256"],"L")) for obj in q.OBJECTS])
    rt=BASE/"captures"
    meta=read_json(rt/"summary.json")
    folder=rt/"groups"/ref/"original"
    index=read_json(rt/"index.json")["markers"]
    require(digest(index)==meta["markers"] and file_hash(folder/"complete.json")==index[ref+"/original"]
            and complete_shard(folder,meta["run_id"]),"Reference integrity")
    cfg=p.ds.load_dataset(p.OLD,False)["config"]
    engine=c.Capture(model,tokens)
    f,w,v,rows=engine.image(entry,im,c.visual_weights(masks,masks),cfg,None)
    prior=[a for a in read_json(folder/"rows.json") if a["name"]=="reference"]
    require(len(rows)==len(prior)>=12,"Reference row count")
    with np.load(folder/"features.npz",allow_pickle=False) as z:
        for key,a in (("masks",masks),("final",f),("word",w),("visual",v)):
            require(np.array_equal(a,z[key][0]),"Changed train activation "+key)
    require(all(all(a[t]==b[t] for t in ("margin","prompt","template","order","group","answer","token_ids","judgment",
                 "prediction","surface_log_probs","candidate_mass")) for a,b in zip(rows,prior,strict=True)),"Score mismatch")
    return dict(reference=ref,rows=len(rows),counts=dict(engine.stats),status="exact")
def run(preflight_sha):
    start=time.monotonic()
    import torch,transformers,PIL
    from experiments.visual_binding.model import Backend,visual_geometry
    job=os.environ["SLURM_JOB_ID"]
    require(job.isnumeric() and torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name(0),"Allocation")
    require(os.environ["HF_HUB_OFFLINE"]=="1","Offline model")
    require(file_hash(PILOT/"preflight.json")==preflight_sha,"Frozen preflight")
    require(not CAPTURE.exists(),"Existing acquisition. Stop for inspection.")
    cfg,groups,plan,pre=p.verify()
    decoded=pixels(preflight_sha)
    software=[platform.python_version(),np.__version__,PIL.__version__,str(torch.__version__),str(torch.version.cuda),
              transformers.__version__]
    old=read_json(BASE/"captures/run.json")["config"]
    require(torch.cuda.get_device_name(0)==old["gpu"],"Match primary accelerator SKU")
    require(software==old["software"] and old["dtype"]=="bfloat16" and old["attention"]=="sdpa","Software")
    tokens=read_json(BASE/"tokens.json")
    torch.manual_seed(q.SEED)
    torch.cuda.manual_seed_all(q.SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    print("LOAD",job,torch.cuda.get_device_name(0),preflight_sha,flush=True)
    model=Backend.load(q.MODEL,q.REV,"cuda","bfloat16",list(q.LAYERS),8,448)
    require(digest(model.processor_spec())==q.PROCESSOR and model.processor.image_processor.merge_size==2,"Processor")
    raster=visual_geometry([1,32,32],2,448,[{"shape":"circle"},{"shape":"square"}],.05)["merged_yx"]
    require(np.array_equal(raster,np.indices((16,16)).reshape(2,-1).T),"Merged raster")
    check=parity(model,tokens)
    print("PARITY",check,flush=True)
    cap=c.Capture(model,tokens)
    spec=dict(preflight=preflight_sha,code=file_hash(__file__),launch=file_hash(BASE/"pilot.sbatch"),
              software=software,device=torch.cuda.get_device_name(0),sites=c.SITES,smoke=SMOKE,config=pre["config"],
              source_run=read_json(BASE/"captures/run.json")["run_id"],parity=check,decoded=decoded)
    run_id=digest(spec)
    exact(CAPTURE/"run.json",dict(run_id=run_id,config=spec))
    gs={g["group_id"]:g for g in groups}
    order=[gs[gid] for gid in SMOKE]+[g for gid,g in gs.items() if gid not in SMOKE]
    require(len(gs)==len(order)==180 and all(g["split"]=="addtrain" for g in order[:60]),"Capture order")
    points=[]
    loaded=time.monotonic()
    for i,g in enumerate(order,1):
        gid=g["group_id"]
        for v in VIEWS:
            entries=[plan[v,gid,k] for k in LEVELS]
            check=c.capture_one(cap,g,v,run_id,entries,cfg,job)
            require(check["job"]==job and check["prior_n"]==0,"Pilot job identity")
            points.append(check)
        require(cap.stats["unequal_across_lengths"]==0,"New visual layout requires separate analysis")
        if i==len(SMOKE):
            elapsed=time.monotonic()-loaded
            projection=loaded-start+elapsed*180/len(SMOKE)
            phase1_total=3407+projection+4543
            smoke=dict(run_id=run_id,job=job,seconds=elapsed,load_and_check=loaded-start,counts=dict(cap.stats),
                      projected=projection,phase1_total=phase1_total,peak=torch.cuda.max_memory_allocated())
            exact(CAPTURE/"smoke.json",smoke)
            print("SMOKE",smoke,flush=True)
            require(projection<=2.9*3600 and phase1_total<=5*3600,"Reconsider full allocation")
        if i%10==0 or i==4:
            print("GROUPS",i,gid,round(time.monotonic()-start,1),dict(cap.stats),flush=True)
    totals=Counter()
    for r in points:
        totals.update(r["counts"])
    require(len(points)==540 and totals["images"]==3780 and totals==cap.stats and len(cap.parity)==48,"Capture count")
    require(sum(r["rows"] for r in points)==pre["rows"]==totals["scheduled_forwards"]+totals["blank_cache_hits"],
            "Logical score accounting")
    markers={g["group_id"]+"/"+v:file_hash(c.folder(g,v)/"complete.json") for g in groups for v in VIEWS}
    exact(CAPTURE/"index.json",dict(markers=markers,checks=points))
    summary=dict(run_id=run_id,job=job,groups=len(gs),rows=pre["rows"],view_shards=len(points),counts=dict(totals),
                 peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start,parity_prompts=len(cap.parity),
                 markers=digest(markers),index=file_hash(CAPTURE/"index.json"))
    exact(CAPTURE/"summary.json",summary)
    print("COMPLETE",summary,flush=True)
if __name__=="__main__":
    require(len(sys.argv)==2 and len(sys.argv[1])==64,"SHA-256 required")
    run(sys.argv[1])
