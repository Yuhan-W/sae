"""Q4 Phase 1 train/dev-only inputs, frozen geometry, paired prompts and controls."""
from __future__ import annotations
import hashlib, io, json, math, os, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageColor

ROOT=Path.cwd().resolve()
sys.path.insert(0,str(ROOT))
from experiments.affordance import dataset as ds, behavior as bh
from experiments.visual_binding.common import atomic_json, file_hash, digest, read_json

BASE=Path(__file__).resolve().parent
SOURCE=ROOT/"data/affordance/v1"
CONTROLS=BASE/"data/affordance/controls_v1"
SPLITS=("train","dev")
GROUPS={"train":60,"dev":30}
DATASET="8b96b3433c6c8cd4a9da34b8ee89e8831fafe77388de3d700abe8b22b90c4830"
MODEL="Qwen/Qwen2-VL-7B-Instruct"
REV="eed13092ef92e448dd6875b2a00151bd3f7db0ac"
PROCESSOR="5d70e85cd8f548ea57407e6f57cab284f0c2ea04dbd6655dd7d4067aca0fa677"
OLD_DEV=ROOT/"runs/q4_affordance/phase0c/dev_full"
SEED=20261115
LAYERS=(6,14,24)
VIEWS=("original","mirror","blank")
LEVELS=("reference","radial_out","radial_in","arm_short","arm_long","arc","rotation")
OBJECTS=("arm","button","base")
TEMPLATES=tuple((j,t) for j in ("reach_pos","reach_neg","position") for t in ("A","B"))
ORDERS=("forward","reverse")
PREDICATE={("reach_pos","A"):"reach",("reach_pos","B"):"reach",
           ("reach_neg","A"):"too far",("reach_neg","B"):"beyond",
           ("position","A"):"side",("position","B"):"side"}
SMOKE=("train_c00_r0","train_c02_r1","train_c04_r2","dev_c02_r1")
SCHEMA="q4-train-dev-1"
PINNED={
"affordance/behavior":"2da5f25339d7c1c22fe99e4cb271ffb396be0f387e35f5b40419eeaa142be4e8",
"affordance/dataset":"a9a45461c5b7f3da0de27ac0352df078d145ae695c9161771b81a5a43afcc439",
"visual_binding/model":"104b1b57e311223b8b13ee9e6e33da710f173514d278d02d9911ff26efbef419",
"visual_binding/dataset":"1eb1a9c70ea01c81a7d5296cb9af31cb6bd543fe6a4789d425a6b50ffb62c9de",
"visual_binding/common":"a326ec6c7c44fa4574a1cfe9453cf7320be918da239d352f126dba8bae76ae62"}
def require(ok,msg):
    if not ok:
        raise ValueError(msg)
def exact(path,value):
    if path.exists():
        require(digest(read_json(path))==digest(value),"Existing input mismatch "+str(path))
    else:
        atomic_json(path,value)
def sha(blob):
    return hashlib.sha256(blob).hexdigest()
def source_hashes():
    for name,h in PINNED.items():
        require(file_hash(ROOT/"experiments"/(name+".py"))==h,"Dependency changed "+name)
    return {**PINNED,"protocol":file_hash(__file__)}
def groups():
    source_hashes()
    man=ds.load_dataset(SOURCE,verify_images=False)
    require(man["dataset_id"]==DATASET,"Wrong source manifest")
    cfg=man["config"]
    require((cfg["size"],cfg["token_px"],cfg["button_radius"],cfg["base_radius"])==(448,28,8,11),"Wrong geometry")
    result=[]
    for split in SPLITS:
        have=[g for g in man["groups"] if g["split"]==split]
        ref=ds.plan_groups(split)
        require(len(have)==len(ref)==GROUPS[split],"Wrong split count")
        for g,want in zip(have,ref,strict=True):
            require(g["group_id"]==want["group_id"],"Bad group order")
            frozen=ds._frozen_group(g)
            # Angle bins and changed-pixel summaries are renderer annotations.
            keys=set(want)-{"edits","hybrids"}
            for key,record in want["images"].items():
                # Only independent libm recomputation of tip x/y can round differently.
                # The frozen coordinates, image bytes and masks stay hash-exact.
                tip=frozen["images"][key]["tip"]
                require(np.allclose(tip,record["tip"],atol=1e-12,rtol=0),"Tip reconstruction")
                record["tip"]=tip
            require(all(digest(frozen[k])==digest(want[k]) for k in keys),"Geometry mismatch "+g["group_id"])
            require([g["images"][name]["m"]-g["m0"] for name in LEVELS]==[0,-16,16,-16,16,0,0],"Signed slots")
            result.append(g)
    require(len({g["group_id"] for g in result})==90,"Duplicate groups")
    frozen=[{k:v for k,v in ds._frozen_group(g).items() if k not in ("edits","hybrids")} for g in result]
    require(digest(frozen)=="1b9c932641e2d20b942ee7337e3965bcf68fcd068afe2e387549cb480eeea0ec","Frozen geometry")
    return cfg,result
def read_png(root,rel,expected,fmt):
    p=(root/rel).resolve()
    require(p.is_relative_to(root.resolve()),"Path escape")
    data=p.read_bytes()
    require(sha(data)==expected,"PNG digest "+rel)
    with Image.open(io.BytesIO(data)) as im:
        require(im.mode==fmt and im.size==(448,448),"Unexpected PNG")
        return im.copy()
def write_png(path,im):
    f=io.BytesIO()
    im.save(f,format="PNG")
    raw=f.getvalue()
    if path.exists():
        require(path.read_bytes()==raw,"Existing PNG mismatch "+str(path))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".partial")
        tmp.write_bytes(raw)
        tmp.replace(path)
    return sha(raw)
def flip_coord(p):
    return [448-p[0],p[1]]
def transformed(spec,view):
    require(view in VIEWS,"Wrong transform")
    d={k:v for k,v in spec.items() if k not in ("image","image_sha256","masks")}
    if view=="mirror":
        for key in ("button","pin","tip"):
            d[key]=flip_coord(d[key])
        for key in ("phi","theta_b"):
            d[key]=(180-d[key]+180)%360-180
        x,y=d["button"]
        px,py=d["pin"]
        d["relative_side"]="Right" if x>px else "Left"
        d["image_half"]="Right" if x>=224 else "Left"
        d["half_disagrees"]=d["relative_side"]!=d["image_half"]
        require(x==224 or d["image_half"]!=spec["image_half"],"Image half reflection")
        require(x!=px and d["relative_side"]!=spec["relative_side"],"Relative reflection")
        require(abs(math.hypot(px-x,py-y)-d["d"])<1e-8 and d["L"]-d["d"]==d["m"],"Mirror geometry")
        require((d["m"]>=0)==d["reach"] and y==spec["button"][1] and py==spec["pin"][1],"Mirror truth")
        require(all(np.allclose(flip_coord(d[k]),spec[k],rtol=0,atol=1e-12) for k in ("button","pin","tip")),"Mirror involution")
    return d
def coverage(mask):
    a=np.asarray(mask.resize((16,16),Image.Resampling.BOX),dtype=np.float64).ravel()/255.
    require(a.size==256 and a.min()>=0 and a.max()<=1 and a.sum()>0,"Invalid pool")
    return a
def checks():
    require(flip_coord([37.5,10])==[410.5,10],"Pixel center")
    m=np.zeros((448,448),dtype=np.uint8)
    m[28:56,84:112]=255
    a=Image.fromarray(m)
    b=a.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    require(np.array_equal(np.flatnonzero(coverage(a)),[19]) and
            np.array_equal(np.flatnonzero(coverage(b)),[28]),"Raster cells")
    require(np.flatnonzero(np.asarray(b)[30]).tolist()==list(range(336,364)),"Mirror columns")
def spec_inputs(g,name):
    require(g["split"] in SPLITS and name in LEVELS,"Forbidden input")
    gid=g["group_id"]
    require(gid==f'{g["split"]}_c{g["cell"]:02d}_r{g["replicate"]}',"Unbound ID")
    src=g["images"][name]
    stem=f"{gid}_{name}"
    require(src["image"]==f"images/{stem}.png","Wrong source")
    im=read_png(SOURCE,src["image"],src["image_sha256"],"RGB")
    masks={}
    for obj in OBJECTS:
        m=src["masks"][obj]
        require(m["path"]==f"masks/{stem}_{obj}.png","Wrong source mask")
        masks[obj]=read_png(SOURCE,m["path"],m["sha256"],"L")
    return im,masks
def build_group(g):
    split,gid=g["split"],g["group_id"]
    entries={view:[] for view in VIEWS}
    for name in LEVELS:
        src=g["images"][name]
        im,masks=spec_inputs(g,name)
        for view in VIEWS:
            item=dict(split=split,group_id=gid,name=name,source_sha256=src["image_sha256"],
                      source_masks={k:v["sha256"] for k,v in src["masks"].items()},
                      view=view,labels=transformed(src,view))
            if view=="original":
                item.update(image=src["image"],image_sha256=src["image_sha256"],masks=src["masks"])
            else:
                root=CONTROLS/view/split
                if view=="mirror":
                    pic=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    require(np.array_equal(np.asarray(pic)[:,::-1],np.asarray(im)),"RGB reversal")
                else:
                    color=ImageColor.getrgb(ds.BACKGROUNDS[src["background"]])
                    pic=Image.new("RGB",im.size,color)
                    require(pic.getextrema()==tuple((v,v) for v in color),"Blank RGB")
                rel=f"{gid}/{name}.png"
                item.update(image=rel,image_sha256=write_png(root/rel,pic),masks={})
                for obj,mask in masks.items():
                    if view=="mirror":
                        derived=mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                        require(np.array_equal(np.asarray(derived)[:,::-1],np.asarray(mask)),"Mask reversal")
                        require(np.array_equal(coverage(derived).reshape(16,16)[:,::-1].ravel(),coverage(mask)),"Coverage reversal")
                        if obj=="button":
                            x0,_,x1,_=mask.getbbox()
                            x2,_,x3,_=derived.getbbox()
                            require((x2,x3)==(448-x1,448-x0),"Occupied columns")
                        path=f"{gid}/{name}_{obj}.png"
                        item["masks"][obj]=dict(path=path,sha256=write_png(root/path,derived),parent=False)
                    else:
                        item["masks"][obj]=dict(**src["masks"][obj],parent=True)
            entries[view].append(item)
    return entries
def root_of(view,split):
    require(split in SPLITS and view in VIEWS,"Bad root")
    return SOURCE if view=="original" else CONTROLS/view/split
def path_of(view,split):
    return (BASE/"inputs"/split/"manifest.json") if view=="original" else (root_of(view,split)/"manifest.json")
def read_view(entry):
    root=root_of(entry["view"],entry["split"])
    im=read_png(root,entry["image"],entry["image_sha256"],"RGB")
    masks=[read_png(SOURCE if m.get("parent") else root,m["path"],m["sha256"],"L")
           for m in (entry["masks"][obj] for obj in OBJECTS)]
    return im,np.stack([coverage(m) for m in masks])
def prompts(entry,cfg):
    labels=entry["labels"]
    judgements=[(j,t,o,bh.build_prompt("P1",j,t,o,labels)) for j,t in TEMPLATES for o in ORDERS]
    extra=[(j,"P",o,bh.build_prompt(None,j,"P",o,labels)) for j,(eligible,_) in bh._probe_targets(labels,cfg).items()
           if eligible for o in ORDERS]
    return judgements+extra
def token_location(tokenizer,ids,text,j,t):
    if (j,t) not in PREDICATE:
        return None
    subject=text.rsplit(" Answer ",1)[0]
    term=PREDICATE[j,t]
    require(subject.count(term)==1,"Nonunique predicate")
    start=subject.index(term)
    enc=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    a=enc["input_ids"]
    matches=[k for k in range(len(ids)-len(a)+1) if ids[k:k+len(a)]==a]
    require(len(matches)==1,"Prompt IDs do not align with chat template")
    idx=[i for i,(left,right) in enumerate(enc["offset_mapping"]) if left<start+len(term) and right>start]
    require(idx and enc["offset_mapping"][idx[-1]][1]==start+len(term),"Span does not end on token boundary")
    loc=matches[0]+idx[-1]
    require(loc<len(ids)-1 and ids[loc]==a[idx[-1]],"Predicate capture index")
    return loc
def config_meta():
    return dict(schema=SCHEMA,source=DATASET,seed=SEED,model=MODEL,rev=REV,processor=PROCESSOR,
                levels=LEVELS,views=VIEWS,splits=SPLITS,layers=LAYERS,objects=OBJECTS,
                templates=TEMPLATES,orders=ORDERS,wording="P1",schedule="full",source_code=source_hashes(),
                mirror="flip columns j -> 447-j, x -> 448-x",blank="background RGB and parent masks",
                merged=[16,16],dtype="bfloat16",batch=1,h=3584)
def load_inputs():
    cfg,gs=groups()
    hashes={}
    rows={}
    for view in VIEWS:
        for split in SPLITS:
            path=path_of(view,split)
            hashes[f"{view}/{split}"]=file_hash(path)
            m=read_json(path)
            require(m["split"]==split and m["view"]==view and digest(m["config"])==digest(config_meta()),"Manifest metadata")
            expected=[(g,n) for g in gs if g["split"]==split for n in LEVELS]
            for r,(g,name) in zip(m["entries"],expected,strict=True):
                require((r["group_id"],r["split"],r["view"],r["name"])==(g["group_id"],split,view,name),"Manifest order")
                src=g["images"][name]
                require(r["source_sha256"]==src["image_sha256"] and digest(r["labels"])==digest(transformed(src,view)),
                        "Parent binding")
                require(r["source_masks"]=={k:v["sha256"] for k,v in src["masks"].items()},"Mask binding")
                rows[view,g["group_id"],name]=r
    proof=read_json(BASE/"input_id.json")
    require(proof["hashes"]==hashes and proof["id"]==digest(hashes),"Input ID mismatch")
    return cfg,gs,rows,proof
def prepare():
    checks()
    cfg,gs=groups()
    metadata=config_meta()
    paths={}
    counts={}
    for sp in SPLITS:
        subset=[g for g in gs if g["split"]==sp]
        with ThreadPoolExecutor(max_workers=6) as ex:
            inputs=list(ex.map(build_group,subset))
        for view in VIEWS:
            name=f"{view}/{sp}"
            out=path_of(view,sp)
            entries=[item for group in inputs for item in group[view]]
            counts[name]={"images":len(entries),"reach":len(entries)*8,"position":len(entries)*4,
                          "probes":sum(len(prompts(e,cfg))-12 for e in entries)}
            exact(out,dict(config=metadata,view=view,split=sp,entries=entries))
            paths[name]=file_hash(out)
            print(name,counts[name],flush=True)
    exact(BASE/"input_id.json",dict(id=digest(paths),hashes=paths,counts=counts))
    _,_,rows,proof=load_inputs()
    require(len(rows)==1890,"Input view count")
    print("verified",proof["id"],flush=True)
def preflight_processor():
    from experiments.visual_binding.model import Backend
    proc=Backend.load_processor(MODEL,REV,448)
    require(digest(Backend.describe_processor(proc))==PROCESSOR,"Processor mismatch")
    cfg,gs,rows,proof=load_inputs()
    archive=read_json(OLD_DEV/"run.json")
    require(archive["spec"]["config"]["dataset_id"]==DATASET and
            digest(archive["spec"]["config"]["model"]["processor"])==PROCESSOR,"Prior dev run")
    seen={}
    for entry in rows.values():
        for j,t,o,prompt in prompts(entry,cfg):
            seen[j,t,o,prompt]=entry
    evidence=[]
    for (j,t,o,text),entry in sorted(seen.items()):
        im,_=read_view(entry)
        prompt=proc.apply_chat_template([dict(role="user",content=[{"type":"image"},{"type":"text","text":text}])],
                                        tokenize=False,add_generation_prompt=True)
        inputs=proc(text=[prompt],images=[im],return_tensors="pt")
        ids=inputs["input_ids"][0].tolist()
        require(inputs["image_grid_thw"][0].tolist()==[1,32,32],"Visual grid")
        token=token_location(proc.tokenizer,ids,text,j,t)
        evidence.append([j,t,o,text,ids,token])
    tokens={a:proc.tokenizer.encode(a,add_special_tokens=False) for opts in bh.OPTIONS.values() for v in opts for a in (v,v.capitalize())}
    exact(BASE/"tokens.json",dict(inputs=proof["id"],processor=PROCESSOR,prompts=evidence,candidates=tokens))
    print("verified",len(evidence),"prompts",tokens,file_hash(BASE/"tokens.json"),flush=True)
if __name__=="__main__":
    require(sys.argv[1:]==["prepare"],"Expected prepare")
    prepare()
    preflight_processor()
