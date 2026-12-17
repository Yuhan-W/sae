"""Run the complete Phase 1 train/dev analysis after a verified capture exit. No accelerator."""
from __future__ import annotations
import os, time, sys, json, hashlib, platform, resource, zipfile
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=""
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import phase1_inputs as q
import phase1_capture as c
from phase1_data import Archive, require, BASE, read_json, file_hash, atomic_json, numeric
import phase1_fit as f
import phase1_diagnostics as diag
import phase1_dual as verify
import phase1_behavior_controls as controls
import phase1_planning as study

SCRIPTS=["phase1_"+s+".py" for s in ("inputs","capture","data","fit","diagnostics","dual","behavior_controls","planning","analyze")]
def compress(out,files):
    require(not out.exists(),"New archive path required")
    tmp=out.with_suffix(".partial")
    hashes={name:file_hash(p) for name,p in files.items()}
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in files.items():
            require(Path(name).name==name,"Archive member name")
            z.write(p,name)
        z.writestr("hashes.json",json.dumps(hashes,sort_keys=True,indent=2)+"\n")
    with zipfile.ZipFile(tmp) as z:
        require(all(q.sha(z.read(k))==v for k,v in hashes.items()),"Archive verification")
    tmp.replace(out)
    return dict(filename=out.name,size=out.stat().st_size,sha256=file_hash(out),members=len(files))

def execute(version):
    require(version.isalnum(),"Version identifier")
    dest=BASE/("fit_"+version)
    dest.mkdir(exist_ok=True)
    cpus=len(os.sched_getaffinity(0))
    workers=min(6,cpus,int(os.environ.get("SLURM_CPUS_PER_TASK",cpus)))
    steps={}
    def do(name,fn,*args):
        t=time.monotonic()
        print("START",name,flush=True)
        result=fn(*args)
        steps[name]=round(time.monotonic()-t,3)
        print("END",name,steps[name],"s",flush=True)
        return result
    cache=c.RUNTIME_DIR
    meta=read_json(cache/"summary.json")
    job=meta["job"]
    require(job.isnumeric() and (BASE/("capture-"+job+".code")).read_text().strip()=="0","Capture exit")
    require(meta["view_shards"]==270 and meta["rows"]==31842 and meta["groups"]==90,"Acquisition count")
    script_hashes={n:file_hash(BASE/n) for n in SCRIPTS+["planning-scope.md"]}
    q.exact(dest/"analysis_spec.json",dict(version=version,input=file_hash(cache/"summary.json"),code=script_hashes))
    data=do("capture validation",Archive,workers)
    print("archive",data.fingerprint,"visual variation",data.vary,"workers",workers,flush=True)
    do("readouts",f.analyze,data,dest,workers)
    do("verification",verify.audit,data,dest)
    do("derived diagnostics",diag.analyze,data,dest,workers)
    do("behavior",controls.run,data,dest)
    do("planning",study.run,dest)
    results=read_json(dest/"results.json")
    selected=results["selected"]
    require(read_json(dest/"planning.json")["selected"]==selected==read_json(dest/"diagnostics.json")["selected"],"Selection join")
    markers={}
    for g in data.gs:
        for v in q.VIEWS:
            folder=c.folder(g,v)
            markers[g["group_id"]+"/"+v]=dict(marker=read_json(folder/"complete.json"),
                                               bytes=(folder/"features.npz").stat().st_size)
    atomic_json(dest/"capture_files.json",markers)
    record=dict(job=os.environ.get("SLURM_JOB_ID"),workers=workers,version=version,steps=steps,
                peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,python=platform.python_version(),
                capture_feature_bytes=sum(v["bytes"] for v in markers.values()),programs=script_hashes,
                capture=data.run_id,fit=results["id"],source_inputs=data.fingerprint,selected=selected)
    atomic_json(dest/"timing.json",numeric(record))
    core={k:dest/k for k in ("results.json","fit_run.json","analysis_spec.json","diagnostics.json","behavior_controls.json",
                             "dual_check.json","planning.json","planning.csv","timing.json","selected_dev.npz","contrasts.npz",
                             "capture_files.json")}
    core.update({"capture_"+k:cache/k for k in ("run.json","summary.json","index.json")})
    core["selected_fit.npz"]=dest/selected/"fit.npz"
    core["smoke.json"]=cache/f"smoke_{job}.json"
    out1=do("archive",compress,BASE/f"q4_p1_core_20261217_{version}.zip",core)
    allfits={k+"_"+name:dest/k/name for k in results["candidates"] for name in (*f.DATAFILES,"complete.json")}
    out2=do("fitted weights",compress,BASE/f"q4_p1_fits_20261217_{version}.zip",allfits)
    bundle=dict(core=out1,fits=out2,selected=selected,elapsed=steps)
    atomic_json(BASE/f"bundle_{version}.json",bundle)
    print("CORE",out1,flush=True)
    print("FITS",out2,flush=True)
    print("COMPLETE",selected,results["id"],flush=True)
if __name__=="__main__":
    require(len(sys.argv)==2,"An explicit output identifier is required")
    execute(sys.argv[1])
