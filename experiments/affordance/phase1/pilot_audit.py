"""Archive parity check only. Never access a test image or any model."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import sys,hashlib,json,io
from pathlib import Path
import numpy as np
import pilot_inputs as p
from pilot_inputs import q,BASE,PILOT,NEW,OLD,SPECS,require,file_hash,digest,read_json

LABELS=("rgb","arm","button","base")
V1="5047a1286f7234b27433a06574d2ac9403e093298b243ff562440f271c59c123"
OLD_VERSIONS=["2.2.6","12.3.0",V1]
NEW_VERSIONS=["2.5.5","13.0.0",q.PINNED["affordance/dataset"]]
def versions(man):
    return [man["config"][k] for k in ("numpy_version","pillow_version","generator_sha256")]
def sheet(groups):
    return [(g["group_id"]+"/"+k,s) for g in groups for k,s in sorted(g["images"].items())]
def stamps(arr):
    require(arr[0].mode=="RGB" and all(x.mode=="L" for x in arr[1:]) and all(x.size==(448,448) for x in arr),"Geometry")
    return [hashlib.sha256(x.tobytes()).hexdigest() for x in arr]
def render(api,s):
    im,m=api.render_image(s)
    return [im]+[m[k] for k in LABELS[1:]]
def files(root,s):
    a=[q.read_png(root,s["image"],s["image_sha256"],"RGB")]
    for name in LABELS[1:]:
        m=s["masks"][name]
        a.append(q.read_png(root,m["path"],m["sha256"],"L"))
    return a
def versions_now(api):
    return [api.np.__version__,api.PILLOW_VERSION,file_hash(api.__file__)]
def collect(g,fn,workers):
    pairs=sheet(g)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows=dict(pool.map(fn,pairs))
    require(len(rows)==11*len(g),"Complete raster records")
    return rows
def primary():
    old=p.ds.load_dataset(OLD,False)
    require(old["dataset_id"]==q.DATASET and versions(old)==OLD_VERSIONS,"Prior version")
    groups=[g for g in old["groups"] if g["split"] in ("train","dev")]
    require(len(groups)==90,"Training and dev only")
    return old,groups
def burst():
    p.pin()
    old,groups=primary()
    new=p.ds.load_dataset(NEW,False)
    require(versions(new)==versions_now(p.ds)==NEW_VERSIONS and new["config"]["splits"]==list(SPECS),"New versions")
    changed=sorted(k for k in set(old["config"])|set(new["config"]) if old["config"].get(k)!=new["config"].get(k))
    require(changed==["generator_sha256","numpy_version","pillow_version","split_specs","splits"],"Unexpected design change")
    require(p.validate_groups(new["groups"])==p.ROSTER,"Pilot roster")
    def check_old(t):
        name,s=t
        stored=stamps(files(OLD,s))
        values=render(p.ds,s)
        other=stamps(values)
        blobs=[]
        for x in values:
            b=io.BytesIO()
            x.save(b,format="PNG")
            blobs.append(hashlib.sha256(b.getvalue()).hexdigest())
        hashes=[s["image_sha256"]]+[s["masks"][k]["sha256"] for k in LABELS[1:]]
        return name,dict(stored=stored,pixel_mismatch=[k for j,k in enumerate(LABELS) if stored[j]!=other[j]],
                           png_mismatch=[k for j,k in enumerate(LABELS) if blobs[j]!=hashes[j]])
    orig=collect(groups,check_old,6)
    print("Prior re-rendered",len(orig),flush=True)
    fresh=collect(new["groups"],lambda t:(t[0],stamps(files(NEW,t[1]))),6)
    mismatch={k:r["pixel_mismatch"] for k,r in orig.items() if r["pixel_mismatch"]}
    hist={k:r["stored"] for k,r in orig.items()}
    n_png=sum(len(r["png_mismatch"]) for r in orig.values())
    summary=dict(versions_v1=OLD_VERSIONS,versions_burst=NEW_VERSIONS,changed=changed,labels=LABELS,
          n_old=len(orig),n_pilot=len(fresh),pixel_mismatches=mismatch,png_mismatches=n_png,old_pixels=digest(hist),
          pilot_pixels=digest(fresh),previous=old["dataset_id"],pilot=new["dataset_id"],roster=p.ROSTER,
          program=file_hash(__file__),preflight=file_hash(PILOT/"preflight.json"))
    doc=dict(summary=summary,original=hist,pilot=fresh)
    path=PILOT/"p1_pixel_check.json"
    q.exact(path,doc)
    print("DIGEST",file_hash(path),len(mismatch),n_png,flush=True)
    require(not mismatch,"Rendering mismatch, do not run model")
def local():
    # Run under the historical environment. Compute the pilot roster independently from the three locked seeds.
    root=BASE.parents[1]/"pilot"
    sys.path.insert(0,str(root.resolve()))
    import renderer_v1 as v
    require(versions_now(v)==OLD_VERSIONS,"Must use the original renderer")
    old,prior=primary()
    v.SPLITS=dict(SPECS)
    new=[g for name in SPECS for g in v.plan_groups(name)]
    require(p.validate_groups(new)==p.ROSTER,"Geometry changed in the original stack")
    def calculate(row):
        name,s=row
        return name,stamps(render(v,s))
    historical=collect(prior,calculate,3)
    fresh=collect(new,calculate,3)
    results=dict(versions=OLD_VERSIONS,n_prior=len(historical),n_pilot=len(fresh),roster=p.ROSTER,
                 prior=digest(historical),pilot=digest(fresh),script=file_hash(__file__))
    q.exact(root/"historical_render_check.json",dict(summary=results,original=historical,pilot=fresh))
    print("Historical parity fingerprints",results,flush=True)
def compare():
    root=BASE.parents[1]/"pilot"
    left=read_json(root/"historical_render_check.json")
    right=read_json(root/"p1_pixel_check.json")
    require(right["summary"]["program"]==left["summary"]["script"]==file_hash(__file__),"Script identity")
    for section in ("original","pilot"):
        require(set(left[section])==set(right[section]),"Missing roster")
        mismatched=[(k,i) for k,x in left[section].items() for i,y in enumerate(x) if right[section][k][i]!=y]
        print(section,len(mismatched),mismatched[:5])
        require(not mismatched,"Decoded inputs differ")
    require(not right["summary"]["pixel_mismatches"],"Primary repeat mismatch")
    doc=dict(historical=left["summary"],school=right["summary"],identical=True,
             prior_rasters=4*len(left["original"]),pilot_rasters=4*len(left["pilot"]),
             source=file_hash(root/"p1_pixel_check.json"),legacy_check=file_hash(root/"historical_render_check.json"))
    q.exact(root/"pixel_parity.json",doc)
    print("VERIFIED",doc["prior_rasters"],doc["pilot_rasters"])
if __name__=="__main__":
    require(len(sys.argv)==2,"Expected verification task")
    {"historical":local,"school":burst,"compare":compare}[sys.argv[1]]()
