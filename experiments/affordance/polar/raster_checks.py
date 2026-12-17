"""Quantify finite-resolution geometry from prescore masks. No model features or scores."""
from __future__ import annotations

import numpy as np

import polar_design as d
import polar_capture as c


def describe(values):
    a = np.array(values,dtype=float)
    return dict(n=len(a),mean=float(np.mean(a)),rms=float(np.sqrt(np.mean(a*a))),
                minimum=float(a.min()),median=float(np.median(a)),maximum=float(a.max()))


def individual(g,rec):
    """Measure center displacements and cross-contamination using the independent mask centroids."""
    require=d.require
    geo=d.positions(g,g["phi"])
    mask_centers={r[0]:np.asarray(r[-2:]) for r in rec["hashes"][:-2]}
    tests=[("reference",k,"fixed_ray") for k in ("in","out")]
    if g["panel"]=="A":
        tests += [("reference",k,"matched_turn") for k in ("chord_minus","chord_plus")]
        tests += [("wide",k,"wide_ray") for k in ("wide_in","wide_out")]
        tests += [(k,"wide" if k=="reference" else "wide_"+k,"large_turn") for k in ("in","reference","out")]
    else:
        for k in ("in","out"):
            b,j="beta_"+k,"joint_"+k
            tests += [("reference",b,"turn_first"),(k,j,"turn_second"),(b,j,"radial_second"),("reference",j,"fixed_dx")]
    lookup={(u,v):(pixels,patches) for u,v,_,pixels,patches in rec["edges"]}
    for src,dst,kind in tests:
        s,t=geo[src],geo[dst]
        pin=np.array(s["pin"])
        require(t["pin"]==s["pin"] and s["phi"]==t["phi"] and s["L"]==t["L"],"Scene constants")
        a=mask_centers[src]-pin
        b=mask_centers[dst]-pin
        expected=np.subtract(t["button"],s["button"])
        physical=float(np.linalg.norm(expected))
        actual=float(np.linalg.norm(b-a))
        radius_error=float(np.linalg.norm(b)-np.linalg.norm(a)-(t["d"]-s["d"]))
        # Resolve any transverse displacement in units of pixels relative to the original geometric ray.
        ray=(np.array(s["button"])-pin)/s["d"]
        perp=np.array([-ray[1],ray[0]])
        lateral_error=float(((b-a)-expected)@perp)
        pixels,patches=lookup[src,dst]
        yield dict(panel=g["panel"],gid=g["gid"],condition=kind,src=src,dst=dst,
                   nominal_distance=physical,measured_distance=actual,step_error=actual-physical,
                   degrees=t["beta"]-s["beta"],radial_error=radius_error,lateral_error=lateral_error,
                   pixels=pixels,patches=patches)


def inspect(audit):
    d.require(d.digest(audit["groups"])==d.ROSTER and audit["summary"]["pixels"]==c.LOCAL_PIXELS,"Prescore identity")
    rows=[r for g,rec in zip(audit["groups"],audit["records"],strict=True) for r in individual(g,rec)]
    summary={}
    for panel,k in sorted(set((r["panel"],r["condition"]) for r in rows)):
        scope=[r for r in rows if r["panel"]==panel and r["condition"]==k]
        summary[panel+"_"+k]={f:describe([r[f] for r in scope]) for f in
                             ("nominal_distance","measured_distance","step_error","degrees","radial_error",
                              "lateral_error","pixels","patches")}
    for name in ("A_fixed_ray","A_matched_turn","A_wide_ray","B_fixed_ray","B_radial_second"):
        q=summary[name]["nominal_distance"]
        d.require(max(abs(q["minimum"]-16),abs(q["maximum"]-16))<1e-8,"Matched displacement check")
    return rows,summary
