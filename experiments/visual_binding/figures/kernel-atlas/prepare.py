"""Compute two views of the same centered motion-by-patch response."""
import base64
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.visual_binding.spectral import joint_modes as jm

HERE = Path(__file__).resolve().parent
RESULT = HERE.parents[1] / "results"
ROOT = Path("tmp/p2")
ll = jm.ll
phi = ll.phi
proj = phi @ phi.T / 81
np.testing.assert_allclose(proj @ proj, proj, atol=1e-10)
np.testing.assert_array_equal(ll.P, np.indices((9,9))[::-1].reshape(2,-1).T - 4)
rows = list(json.loads((RESULT / "natural-p2/panels.json").read_text())["rows"].values())


def load_inputs(key):
    if key == "qwen":
        a = np.load(jm.qw.CACHE / "paired-trained.npz")
        q = jm.qw.decode(a["q"])
        obj = a["object_k"]
        z = np.load(jm.qw.CACHE / "switch.npz")
        np.testing.assert_array_equal(z["points"][0], ll.META["rows"]["B0"]["points"])
        syn = jm.qw.decode(z["k"][0])
    else:
        a = [ll.load(f"A{i:02d}") for i in range(24)]
        q = ll.decode(np.stack([u["q"] for u in a]))
        obj = np.stack([u["obj"] for u in a])
        syn = ll.decode(ll.load("K00")["k"][0])
    q = q.reshape(24,81,-1).astype(float)
    q -= q.mean(1,keepdims=True)
    b = np.load(f"tmp/direct/{key}.npz")["motion/smooth/128"]
    np.testing.assert_allclose(phi.T @ q[ll.FIT].mean(0)/81,b,atol=1e-6)
    return q, obj, syn, phi @ b


def images(key, syn):
    with zipfile.ZipFile(ll.CACHE/"panels.zip") as z:
        yield "Synthetic B0", syn, Image.open(io.BytesIO(z.read("B0"))).convert("RGB")
    for num in [330500,383209]:
        i = next(i for i,row in enumerate(rows) if row["id"]==num)
        k = ll.decode(np.load(ROOT/key/f"{i}.npz")["k"])
        photo = Image.open(ROOT/"images"/f"{num:012}.jpg").convert("RGB")
        side = max(photo.size)
        im = Image.new("RGB",(side,side),"#808080")
        im.paste(photo,tuple(rows[i]["pad"]))
        yield f"COCO {num}", k, im


def score(q, k, single=False):
    # Keep query heads distinct even within shared KV groups.
    x = q.reshape(81,len(k),-1,128).transpose(1,2,0,3).astype("f")
    k = k.astype("f")
    k -= k.mean(1,keepdims=True)
    y = x @ (k[:,None].swapaxes(-1,-2) / np.sqrt(np.float32(128)))
    y = y.reshape(-1,81,k.shape[1])
    return y if single else y.mean(0,dtype=float)


def energy(x):
    return np.einsum("hij,hij->h",x,x,dtype=float)


def build(key):
    q,obj,syn,fit = load_inputs(key)
    test = q[ll.TEST]
    mu = test.mean(0)
    start,heads = (16,28) if key=="qwen" else (20,32)
    out = []
    for name,k,im in images(key,syn):
        h = score(mu,k,True)
        s = h.mean(0,dtype=float)
        e = energy(h)
        if not out:
            top = int(e.argmax())
        # The same B0-selected head is used on both photographs.
        stacked = energy((phi.T.astype("f") / 9) @ h).sum()/e.sum()
        np.testing.assert_allclose(s.mean(0),0,atol=1e-6)
        np.testing.assert_allclose(s.mean(1),0,atol=1e-6)
        for label,raw,pred in [
            ("Held-out mean",s,proj@s),
            ("One trajectory",score(test[0],k),None),
            ("Frozen donors",s,score(fit,k)),
            (f"Block {start+top//heads} · head {top%heads}",h[top],None)
        ]:
            out.append((name,label,raw,proj@raw if pred is None else pred,im,stacked))
        del h
    cross = np.load(RESULT/"kernel-transfer"/f"{key}.npz")["cross"]
    np.testing.assert_allclose(score(test[0],obj[ll.TEST[0]].transpose(1,0,2) * np.sqrt(128)),cross[0],atol=1e-6)
    for label,raw in [("Held-out mean",cross.mean(0)),("One trajectory",cross[0])]:
        out.append(("Moving object",label,raw,proj@raw,None,None))
    return out


def encode(x):
    return base64.b64encode(x).decode()


def main():
    records = []
    for key,model in zip(["qwen","llava"],jm.MODELS):
        for name,label,s,r,im,stacked in build(key):
            ratio = 1 - np.sum((s-r)**2)/np.sum(s**2)
            if label!="Frozen donors":
                np.testing.assert_allclose((s-r).ravel()@r.ravel(),0,atol=1e-6)
            pic = io.BytesIO()
            if im:
                im.resize((160,160)).save(pic,format="JPEG",quality=91)
            records.append(dict(model=model,name=name,label=label,coverage=ratio,
                stacked=stacked,side=int(np.sqrt(s.shape[1])),image=encode(pic.getvalue()),
                raw=encode(s.astype("<f4")),fit=encode(r.astype("<f4"))))
            print(model,name,label,round(ratio,4),round(stacked or 0,4),flush=True)
    (HERE/"data.js").write_text("const records="+json.dumps(records,allow_nan=False)+";\n")

if __name__=="__main__":
    main()
