"""CPU-only prelaunch checks on NYU. Do not launch unless the final receipt and exit status agree."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
import platform
import sys

import numpy as np
import PIL

import polar_capture as c
import polar_design as d
import polar_raster as r
from phase1_inputs import require, file_hash, read_json, digest, exact, BASE
from experiments.visual_binding.common import complete_shard


def reference(tokens):
    gid = "train_c02_r1"
    manifest = BASE/"inputs/train/manifest.json"
    expected = read_json(BASE/"input_id.json")["hashes"]["original/train"]
    require(file_hash(manifest)==expected, "Historical train index")
    rows = [z for z in read_json(manifest)["entries"] if z["group_id"]==gid]
    require(tuple(z["name"] for z in rows)==d.q.LEVELS and rows[0]["name"]=="reference", "Slot order")
    ref = rows[0]
    require(ref["split"]=="train" and ref["view"]=="original", "Train reference only")
    d.q.read_png(d.previous.OLD,ref["image"],ref["image_sha256"],"RGB")
    folder = BASE/"captures"/"groups"/gid/"original"
    old = read_json(BASE/"captures/summary.json")
    index = read_json(BASE/"captures/index.json")["markers"]
    require(digest(index)==old["markers"] and file_hash(folder/"complete.json")==index[gid+"/original"] and
            complete_shard(folder,old["run_id"]),"Training capture identity")
    scheduled = read_json(folder/"rows.json")
    prompts = r.prompts(ref["labels"])
    known = {tuple(z[:4]) for z in tokens["prompts"]}
    require(len([z for z in scheduled if z["name"]=="reference"])==18,"Reference prompt count")
    for z,prompt in zip(scheduled[:2],prompts,strict=True):
        require(z["name"]=="reference" and z["group"]==gid and prompt in known and
                tuple(z[k] for k in ("judgment","template","order","prompt"))==prompt,"Historical feature source")
    require(len({z["visual_sha256"] for z in scheduled[:12]})==1, "Historical visual parity")
    with np.load(folder/"features.npz", allow_pickle=False) as z:
        x = z["visual"]
        require(x.shape==(7,3,7,3584) and np.isfinite(x).all() and x.dtype==np.float32,"Historical array")
        require(d.q.LAYERS[0]==6 and c.c.SITES[0]=="image_mean","Original readout")
    return dict(gid=gid, level="reference", image_sha256=ref["image_sha256"], feature=r.sha(x[0,0,0]),
                prompts=digest(prompts), file=file_hash(folder/"features.npz"))


def versions():
    import torch, transformers
    software = [platform.python_version(),np.__version__,PIL.__version__,str(torch.__version__),
                str(torch.version.cuda),transformers.__version__]
    old = read_json(BASE/"captures/run.json")["config"]
    require(software==old["software"] and software[1:3]==["2.5.5","13.0.0"] and
            old["dtype"]=="bfloat16" and old["attention"]=="sdpa","Software compatibility")
    require(os.environ["HF_HUB_OFFLINE"]=="1","Offline behavior")
    return software


def screen():
    sources = r.locked_inputs()
    require(sources=={k:file_hash(d.HERE/k) for k in r.CORE}, "Uploaded files")
    c.weights(d.previous.PILOT / d.ZIP_NAME)
    groups = d.plan()
    require(digest(groups)==d.ROSTER, "Scheduled sample")
    tokens = r.check_schedule(groups,BASE/"tokens.json")
    counts = Counter((g["background"],p) for g in groups for p in r.prompts(g))
    require(len(counts)==16 and min(counts.values())>=2 and sum(v-2 for v in counts.values())==928,
            "Replay eligibility")
    return dict(software=versions(),reference=reference(tokens),sources=sources,
                minimum_repeats=min(counts.values()), roster=d.ROSTER)


def main():
    require(not (d.HERE/"ready.json").exists() and not c.OUT.exists(), "Preserve prior work")
    init = screen()
    print("CPU SOURCE AND HISTORY OK",init["software"],init["reference"]["feature"],flush=True)
    audit_path = d.HERE/"inputs.json"
    r.prepare(True,d.previous.PILOT/"p1_pixel_check.json",BASE/"tokens.json",audit_path,6)
    stamp = file_hash(audit_path)
    audit, bank, _ = c.load_audit(stamp)
    def check(pair):
        return len(c.inputs(*pair))
    with ThreadPoolExecutor(max_workers=4) as pool:
        count = sum(pool.map(check,zip(audit["groups"],audit["records"],strict=True)))
    require(count==7920 and len(bank)==4 and init["sources"]==audit["sources"], "Dry load")
    result = dict(**init,inputs=stamp,levels=count,calls=c.TOTAL,identity=audit["summary"]["pixels"],
                  edges=audit["summary"]["edge_stats"],state="cpu_checks_passed")
    exact(d.HERE/"ready.json",result)
    print("READY",stamp,count,c.TOTAL,flush=True)


if __name__=="__main__":
    require(sys.argv[1:]==["prepare"], "Explicit preparation required")
    main()
