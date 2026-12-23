"""Sample outer coordinates while preserving every inner grid cell."""
import base64
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.backends.backend_pdf import PdfPages

root = Path(__file__).parent
data = json.loads((root/"data.js").read_text()[len("const records="):].strip()[:-1])
ink, sub = "#29302D","#555F5B"
cmap = LinearSegmentedColormap.from_list("signed",["#164d87","#91bad5","#fcfcfa","#f5b67a","#ad3826"],1025)
cmap.set_bad("#ced8dd")


def read(d, key):
    return np.frombuffer(base64.b64decode(d[key]),"<f4").reshape(9,9,d["side"],d["side"])


def tiles(x):
    m,n = x.shape[0],x.shape[-1]
    i = [0,4,8] if m==9 else [m//4,m//2,3*m//4]
    v = x[np.ix_(i,i)]
    a = np.pad(v,((0,0),(0,0),(0,1),(0,1)),constant_values=np.nan)
    out = a.transpose(0,2,1,3).reshape(3*(n+1),-1)[:-1,:-1]
    np.testing.assert_array_equal(out[:n,:n],x[i[0],i[0]])
    return out


def plot(rows, label):
    fig=plt.figure(figsize=(8,8.65),facecolor="white")
    fig.text(.028,.96,label,fontsize=15,weight="bold",color=ink)
    fig.text(.028,.93,"Each row uses one scale. Blue is negative, white is zero and orange is positive.",fontsize=9,color=sub)
    for col,name in enumerate(["Response  /  raw","Response  /  4D","Tuning  /  raw","Tuning  /  4D"]):
        fig.text(.211+.195*col,.883,name,fontsize=9.5,weight="bold",color=ink)
    for j,d in enumerate(rows):
        y=.68-j*.20
        raw,fit = [read(d,k) for k in ("raw","fit")]
        lim = np.quantile(abs(raw),.995)
        fig.text(.028,y+.131,d["model"],fontsize=10,weight="bold",color=ink)
        fig.text(.028,y+.108,d["name"],fontsize=8,color=sub)
        fig.text(.028,y+.061,f"{d['coverage']:.1%}",fontsize=13,weight="bold",color="#155e73")
        fig.text(.028,y+.039,f"Scale  ±{lim:.3f}",fontsize=8,color=sub)
        for col,x in enumerate([raw,fit,raw.transpose(2,3,0,1),fit.transpose(2,3,0,1)]):
            ax=fig.add_axes([.211+.195*col,y,.181,.181*8/8.65])
            ax.imshow(tiles(x),cmap=cmap,vmin=-lim,vmax=lim,interpolation="nearest")
            ax.axis("off")
    fig.text(.028,.046,"Response samples targets at −4, 0, +4 on both axes. Tuning samples patches at ¼, ½, ¾ of the grid.",fontsize=8,color=sub)
    fig.text(.028,.023,"Percentages show full-grid score energy captured by the four axial terms. Color clips at the 99.5th percentile.",fontsize=8,color=sub)
    return fig


if __name__=="__main__":
    with PdfPages(root/"atlas.pdf") as pdf:
        for offset,tag,title in [(0,"overview","Mean of 16 held-out motion trajectories"),(1,"single","One held-out motion trajectory  /  scene 600")]:
            fig=plot([data[i+offset] for i in [0,14,4,18]],title)
            fig.savefig(root/f"{tag}.png",dpi=480)
            pdf.savefig(fig,dpi=360)
            plt.close(fig)
        for key in ["synthetic","330500","383209","cross"]:
            for model in ["qwen","llava"]:
                im=plt.imread(root/f"plots/{model}-{key}.png")
                fig=plt.figure(figsize=(12,9.8))
                ax=fig.add_axes([0,0,1,1])
                ax.imshow(im,interpolation="none")
                ax.axis("off")
                pdf.savefig(fig)
                plt.close(fig)
