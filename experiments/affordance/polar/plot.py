"""Regenerate both Q4 distance and bearing figures from the published roster and tables."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

from .verify import RESULT, d, roster

INK = "#172C40"
MUTED = "#435D73"
LIGHT = "#D7E2EA"
RADIAL = "#075DAB"
ANGLE = "#BB4E18"
JOINT = "#08735E"
PAPER = "#F5F8FA"


def points(g):
    s = d.positions(g,g["phi"])
    d.validate(g,s)
    return {k:np.subtract(v["button"],v["pin"])*[1,-1] for k,v in s.items()}


def arrow(ax,u,v,c,style="-",weight=2.2):
    ax.annotate("", xy=v,xytext=u,arrowprops=dict(arrowstyle="-|>",color=c,lw=weight,
                mutation_scale=13,shrinkA=6,shrinkB=6,linestyle=style),zorder=3)


def dot(ax,x,c=INK):
    ax.scatter(*x,s=66,c=c,edgecolor="white",lw=1,zorder=4)


def label(ax,x,offset,text,c=INK,align="center"):
    ax.annotate(text, xy=x, xytext=offset, textcoords="offset points", color=c,
                ha=align,va="center",fontsize=10.6,weight="bold",zorder=5)


def geometry(dest):
    groups = roster()
    d.require(d.digest(groups)==d.ROSTER,"Roster")
    gs = {g["gid"]:g for g in groups}
    a, b = points(gs["A07_2_0"]), points(gs["B04_2_2"])
    mpl.rcParams.update({"font.family":"DejaVu Sans","axes.labelsize":10.5,"axes.linewidth":.6})
    fig = plt.figure(figsize=(14,6.45), facecolor="white")
    fig.text(.048,.94,"Q4    /    EXPERIMENT DESIGN",color=JOINT,weight="bold",fontsize=10.2)
    fig.text(.048,.863,"How much does the readout change when the button turns?",color=INK,
             fontsize=20.5,weight="bold")
    fig.text(.048,.803,"The true reach margin is arm length minus radius. Only radial motion changes it when the arm is fixed.",
             color=MUTED,fontsize=12.4)
    axes=[]
    entries=[("A1    Cross two rays", "Three radii on each ray"),
             ("A2    Match the move", "Four displacements of 16 px"),
             ("B    Separate the two paths", "One inward edit at fixed horizontal offset")]
    for i,(title,subtitle) in enumerate(entries):
        left=.062+.323*i
        fig.text(left,.712,title,fontsize=13.8,color=INK,weight="bold")
        fig.text(left,.67,subtitle,fontsize=10.8,color=MUTED)
        ax=fig.add_axes([left,.194,.242,.438],facecolor=PAPER)
        ax.set_aspect("equal",adjustable="box")
        for sp in ax.spines.values():
            sp.set_color(LIGHT)
        ax.tick_params(axis="both",colors=MUTED,labelsize=9.4,length=0,pad=5)
        ax.grid(color="#E2EAF0",lw=.7,zorder=0)
        axes.append(ax)
    u,v,w=axes
    u.set(xlim=(-10,148),ylim=(-10,148),xticks=[0,40,80,120],yticks=[0,40,80,120])
    th=np.radians(np.linspace(0,70,120))
    for rad in (104,120,136):
        u.plot(rad*np.sin(th),rad*np.cos(th),lw=1.1,c="#BED0DA",zorder=1)
    for base,inner,outer,beta in (("reference","in","out",24),("wide","wide_in","wide_out",48)):
        u.plot(*np.array([[0,0],a[outer]]).T,color=MUTED,ls="--",lw=1.2,zorder=2)
        u.plot(*np.array([a[inner],a[outer]]).T,color=RADIAL,lw=3,zorder=2)
        for k in (inner,base,outer):
            dot(u,a[k],INK if k==base else RADIAL)
        label(u,a[base],(-20,4) if beta==24 else (10,-15),str(beta)+"°",INK)
    u.plot(*np.array([a["reference"],a["wide"]]).T,color=ANGLE,ls=":",lw=2.1)
    label(u,(a["reference"]+a["wide"])/2,(25,15),"49.9 px",ANGLE)
    dot(u,(0,0))
    label(u,(0,0),(12,12),"Pin",align="left")
    u.set_xlabel("Right of pin (px)",color=MUTED,labelpad=5)
    u.set_ylabel("Above pin (px)",color=MUTED,labelpad=5)
    v.set(xlim=(-25,25),ylim=(-25,25),xticks=[-16,0,16],yticks=[-16,0,16])
    theta=np.linspace(0,2*np.pi,180)
    v.plot(16*np.cos(theta),16*np.sin(theta),lw=1.15,c="#A8BDCC",ls="--")
    for name,txt,c,ofs in [("in","In",RADIAL,(0,-13)),("out","Out",RADIAL,(0,13)),
                            ("chord_plus","+7.65°",ANGLE,(0,-14)),("chord_minus","−7.65°",ANGLE,(0,13))]:
        delta=a[name]-a["reference"]
        assert abs(np.linalg.norm(delta)-16)<1e-8
        arrow(v,(0,0),delta,c)
        dot(v,delta,c)
        label(v,delta,ofs,txt,c)
    dot(v,(0,0))
    label(v,(0,0),(-12,-12),"Start",align="right")
    v.set_xlabel("Horizontal change (px)",color=MUTED,labelpad=5)
    v.set_ylabel("Upward change (px)",color=MUTED,labelpad=5)
    w.set(xlim=(12,44),ylim=(41,73),xticks=[20,28,36],yticks=[48,56,64])
    s=b["reference"]
    end=b["joint_in"]
    assert abs(s[0]-end[0])<1e-8
    for first,last,c in [("reference","in",RADIAL),("in","joint_in",ANGLE),
                         ("reference","beta_in",ANGLE),("beta_in","joint_in",RADIAL)]:
        arrow(w,b[first],b[last],c)
    arrow(w,s,end,JOINT,"--",1.8)
    for name,txt,offset in [("reference","Start",(0,12)), ("joint_in","End",(0,-13)),
                             ("in","Radius\nfirst",(-9,0)), ("beta_in","Angle\nfirst",(9,0))]:
        pos=b[name]
        color={"in":RADIAL,"beta_in":ANGLE}.get(name,JOINT)
        dot(w,pos,color)
        label(w,pos,offset,txt,color,{"in":"right","beta_in":"left"}.get(name,"center"))
    w.set_xlabel("Right of pin (px)",color=MUTED,labelpad=5)
    w.set_ylabel("Above pin (px)",color=MUTED,labelpad=5)
    for l,txt,c in [(.052,"Radial change",RADIAL),(.237,"Bearing change",ANGLE),(.435,"Coupled change",JOINT)]:
        fig.lines.append(mpl.lines.Line2D([l,l+.02],[.063,.063],transform=fig.transFigure,c=c,lw=2.7))
        fig.text(l+.027,.055,txt,fontsize=10.2,weight="bold",color=c)
    fig.text(.948,.055,"Planned geometry only   •   A07_2_0 and B04_2_2",ha="right",fontsize=9.5,color=MUTED)
    fig.savefig(dest,dpi=150)
    plt.close(fig)


def data(folder):
    def read_table(n):
        with (folder/(n+".csv")).open(encoding="utf8",newline="") as f:
            return [r for r in csv.DictReader(f) if r["mode"]=="clipped" and r["readout"]=="n120_arm_to_radial"]
    pool=read_table("all")
    lookup={(r["panel"],r["metric"]):r for r in pool}
    scenes=[r for r in read_table("groups") if r["panel"]=="A"]
    assert len(lookup)==len(pool) and len(scenes)==240
    return lookup,scenes


def chart(lookup,scenes,dest):
    def get(panel,metric,stat="mean"):
        row=lookup[panel,metric]
        v=float(row[stat])
        lo=float(row.get(stat+"_lo") or v)
        hi=float(row.get(stat+"_hi") or v)
        assert lo<=v<=hi
        return v,lo,hi

    def guide(ax):
        ax.grid(axis="both",color="#E1E9EF",lw=.7)
        for side in ax.spines.values():
            side.set_color(LIGHT)
            side.set_linewidth(.65)
        ax.tick_params(length=0,labelsize=10.2,colors=MUTED,pad=6)
        ax.set_axisbelow(True)

    mpl.rcParams.update({"font.family":"DejaVu Sans","axes.labelsize":11})
    fig=plt.figure(figsize=(13.1,7.3),facecolor="white")
    fig.text(.062,.937,"Q4    /    DISTANCE AND BEARING",weight="bold",fontsize=10.8,color=JOINT)
    fig.text(.062,.87,"How the reach readout responds to a moving button",weight="bold",fontsize=21,color=INK)
    fig.text(.062,.82,"Frozen arm-trained predictor   •   120 training scenes   •   Two new panels of 240 scenes each",color=MUTED,fontsize=12.1)
    fig.text(.062,.744,"A    Equal button displacement",color=INK,weight="bold",fontsize=14.1)
    fig.text(.062,.7,"Each dot is a scene with four 16 px moves.",color=MUTED,fontsize=11.3)
    ax=fig.add_axes([.106,.202,.307,.447],facecolor=PAPER)
    guide(ax)
    x,y=[np.sqrt([float(row[k]) for row in scenes]) for k in ("radial_ms","chord_ms")]
    mx,lo,hi=get("A","radial","rms")
    my,vl,vh=get("A","chord","rms")
    np.testing.assert_allclose([np.sqrt(np.mean(x*x)),np.sqrt(np.mean(y*y))],[mx,my])
    lim=max(20.,np.ceil(max(max(x),max(y),hi,vh)/5)*5)
    top=1.05*lim
    ax.set(xlim=(-.8,top),ylim=(-.8,top),xlabel="Radial response RMS (px)",ylabel="Bearing response RMS (px)")
    ax.set_aspect("equal",adjustable="box")
    ax.xaxis.set_major_locator(MultipleLocator(5 if lim<=35 else 10))
    ax.yaxis.set_major_locator(MultipleLocator(5 if lim<=35 else 10))
    ax.plot([0,lim],[0,lim],ls="--",color="#899DB0",lw=1.1)
    ax.scatter(x,y,facecolor=RADIAL,edgecolor="white",lw=.35,s=23,alpha=.58,zorder=3)
    ax.errorbar(mx,my,xerr=np.array([[mx-lo],[hi-mx]]),yerr=np.array([[my-vl],[vh-my]]),color=ANGLE,elinewidth=1.7,
                marker="D",markersize=7,mec="white",mew=1,capthick=1.2,capsize=2.7,zorder=5)
    ax.scatter([16],[0],marker="*",color=JOINT,s=126,zorder=6,clip_on=False)
    ax.text(.04,.953,"Equal response on dashed line",ha="left",va="top",color=MUTED,fontsize=9.5,
            transform=ax.transAxes,bbox=dict(boxstyle="round,pad=.23",facecolor=PAPER,edgecolor="none",alpha=.82))
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    fig.text(.5,.744,"B    Change at fixed horizontal offset",color=INK,weight="bold",fontsize=14.1)
    fig.text(.5,.7,"Two path orders are averaged within each scene.",color=MUTED,fontsize=11.3)
    bx=fig.add_axes([.61,.219,.333,.4],facecolor=PAPER)
    guide(bx)
    titles=["Radius","Bearing","Total"]
    marks=[("radial_component",RADIAL),("bearing_component",ANGLE),("coupled",JOINT)]
    limits=[-16.,16.]
    for j,(metric,color) in enumerate(marks):
        for k,step in enumerate(("in","out")):
            v,a,b=get("B",metric+"_"+step)
            limits.extend([a,b])
            ypos=(6 if k==0 else 2)-j
            bx.plot([a,b],[ypos,ypos],lw=2.6,c=color,solid_capstyle="round",zorder=2)
            bx.scatter([v],[ypos],s=48,c=color,edgecolors="white",lw=.7,zorder=3)
            right=(v>=0) if abs(v)<7 else (v<0)
            bx.annotate(f"{v:+.2f}",xy=(b if right else a,ypos),xytext=(5 if right else -5,0),textcoords="offset points",
                        ha="left" if right else "right",va="center",color=color,weight="bold",fontsize=10.2)
    scale=max(20.,np.ceil(max(abs(min(limits)),max(limits))*1.29/5)*5)
    bx.set(xlim=(-scale,scale),ylim=(-.6,6.65),yticks=[6,5,4,2,1,0],yticklabels=titles*2,
           xlabel="Mean predicted margin change (px)")
    bx.xaxis.label.set_color(MUTED)
    bx.xaxis.set_major_locator(MultipleLocator(10))
    bx.grid(axis="y",visible=False)
    bx.axvline(0,color="#748A9A",lw=1.1)
    bx.axhline(3,c=LIGHT,lw=1.1)
    for v,yy in [(16,4),(-16,0)]:
        bx.scatter([v],[yy],marker="*",color=INK,s=104,zorder=4)
    for v,ypos in [("In",5),("Out",1)]:
        bx.text(-.298,ypos,v,transform=bx.get_yaxis_transform(),fontweight="bold",color=INK,fontsize=11.2,
                va="center",ha="center",rotation=90)
    fig.text(.063,.083,f"Diamond   •   Radius {mx:.2f} px   /   Bearing {my:.2f} px",fontsize=11.1,weight="bold",color=ANGLE)
    fig.text(.5,.083,"Stars show the true responses. Whiskers show pointwise 95% intervals.",fontsize=10.2,color=MUTED)
    fig.text(.063,.032,"A uses the 24° reference ray. B uses smaller, variable angular steps. The panels answer different questions.",color=MUTED,fontsize=10.2)
    fig.savefig(dest,dpi=155,facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Output folder for geometry.png and results.png")
    dest = parser.parse_args().directory
    dest.mkdir(parents=True, exist_ok=True)
    if any((dest / name).exists() for name in ("geometry.png", "results.png")):
        parser.error("Choose a directory without existing figures")
    manifest = d.read_json(RESULT / "metrics.json")
    source = RESULT / "tables"
    for name in ("all", "groups"):
        expected = manifest["analysis"]["tables"][name]["sha"]
        d.require(d.file_hash(source / (name + ".csv")) == expected, "Changed figure inputs")
    geometry(dest / "geometry.png")
    chart(*data(source), dest / "results.png")


if __name__ == "__main__":
    main()
