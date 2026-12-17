"""Paired polar contrasts with a fixed-stratum design. Inputs are scene by level."""
from __future__ import annotations

import numpy as np
from scipy.stats import t as student

from polar_design import NAMES, require


def matrix(x):
    a = np.asarray(x, dtype=float)
    require(a.ndim in (1,2) and np.isfinite(a).all(), "Expected finite scene statistics")
    return a[:,None] if a.ndim==1 else a


def close(a,b):
    np.testing.assert_allclose(a,b,atol=2e-10,rtol=0)


def contrasts(panel, values, margin):
    """Return matrices with one row per scene. Step pairs are inward/outward or long/short."""
    x = matrix(values)
    require(x.shape[1]==len(NAMES[panel]), "Unexpected level order")
    v = dict(zip(NAMES[panel], x.T, strict=True))
    ref = v["reference"]
    table = {}
    delta = np.array([16.,-16.])

    def one(name, z):
        require(name not in table, "Duplicate contrast")
        table[name] = matrix(z)

    def pair(name, z, labels=("in","out")):
        require(np.shape(z)==(len(x),2), "Two paired edits required")
        one(name, z)
        for i,label in enumerate(labels):
            one(name+"_"+label,z[:,i])

    def active(name, z, labels=("in","out")):
        pair(name,z,labels)
        one(name+"_halfspan",(z[:,0]-z[:,1])/2)
        one(name+"_midpoint",(z[:,0]+z[:,1])/2)
        if margin:
            pair(name+"_error",z-delta,labels)
            pair(name+"_gain",z/delta,labels)
            close(np.mean((z-delta)**2,axis=1),
                  ((z[:,0]-z[:,1])/2-16)**2 + ((z[:,0]+z[:,1])/2)**2)

    def legs(l,r,base="reference"):
        return np.column_stack((v[l]-v[base],v[r]-v[base]))

    one("reference_level",ref)
    one("blank_level",v["blank"])
    for name in ("arc","rotation","mirror","translation"):
        one(name,v[name]-ref)
    radial = legs("in","out")
    arm = legs("long","short")
    active("radial",radial)
    active("arm",arm,("long","short"))
    pair("arm_minus_radial",arm-radial)
    if panel=="A":
        wide = legs("wide_in","wide_out","wide")
        wide_arm = legs("wide_long","wide_short","wide")
        active("wide_radial",wide)
        active("wide_arm",wide_arm,("long","short"))
        pair("wide_arm_minus_radial",wide_arm-wide)
        for key in ("reference","in","out","long","short"):
            dest = "wide" if key=="reference" else "wide_"+key
            one("bearing_"+key,v[dest]-v[key])
        interaction = wide-radial
        close(interaction,np.hstack((table["bearing_in"],table["bearing_out"]))-table["bearing_reference"])
        pair("radial_interaction",interaction)
        one("halfspan_interaction",(interaction[:,0]-interaction[:,1])/2)
        pair("arm_interaction",wide_arm-arm,("long","short"))
        chord = legs("chord_minus","chord_plus")
        pair("chord", chord, ("minus","plus"))
        one("chord_halfspan",(chord[:,1]-chord[:,0])/2)
        one("chord_midpoint",chord.mean(axis=1))
        one("matched_ms_difference",np.mean(chord**2-radial**2,axis=1))
        one("arm_turn_24",v["turn_arm"]-ref)
        one("arm_turn_48",v["turn_both"]-v["wide"])
        one("co_rotation",v["turn_both"]-ref)
        one("bearing_rotated",v["turn_both"]-v["turn_arm"])
        one("rotation_interaction",table["bearing_rotated"]-table["bearing_reference"])
        close(table["rotation_interaction"],table["arm_turn_48"]-table["arm_turn_24"])
        close(table["co_rotation"],table["bearing_reference"]+table["arm_turn_48"])
        close(table["co_rotation"],table["arm_turn_24"]+table["bearing_rotated"])
    else:
        total = legs("joint_in","joint_out")
        a0 = legs("beta_in","beta_out")
        a1 = np.column_stack((v["joint_in"]-v["in"],v["joint_out"]-v["out"]))
        r1 = np.column_stack((v["joint_in"]-v["beta_in"],v["joint_out"]-v["beta_out"]))
        radial_component, angle_component = (radial+r1)/2, (a0+a1)/2
        close(total,radial+a1)
        close(total,a0+r1)
        close(r1-radial,a1-a0)
        close(total,radial_component+angle_component)
        active("coupled",total)
        pair("radial_after_bearing",r1)
        pair("bearing_first",a0)
        pair("bearing_after_radial",a1)
        pair("polar_interaction",r1-radial)
        pair("radial_component",radial_component)
        pair("bearing_component",angle_component)
        pair("arm_minus_coupled",arm-total)
        if margin:
            diff = (total-delta)**2 - (radial-delta)**2
            cross = 2*(radial-delta)*a1
            close(diff,cross+a1**2)
            pair("coupled_mse_difference",diff)
            pair("coupled_cross_term",cross)
            pair("coupled_added_square",a1**2)
    return table


def interval(y, strata):
    """Welch approximation for a balanced 60-stratum mean. No interval at zero variance."""
    y = np.asarray(y,dtype=float)
    strata = np.asarray(strata)
    require(y.shape==strata.shape==(240,) and np.isfinite(y).all(), "Full grid required")
    require(np.array_equal(np.sort(strata),np.repeat(np.arange(60),4)), "Nonuniform sampling")
    grouped = y[np.argsort(strata,kind="stable")].reshape(60,4)
    # Each variance term is for a stratum mean with weight 1/60.
    parts = grouped.var(axis=1,ddof=1)/(4*60**2)
    var = float(parts.sum())
    if var==0:
        return None, None, None, None
    df = var**2 / float(np.sum(parts**2/3))
    se = var**0.5
    half = float(student.ppf(.975,df))*se
    return float(y.mean()-half),float(y.mean()+half),se,df


def describe(z, strata=None, selected=None):
    a = matrix(z)
    mask = np.ones_like(a,dtype=bool) if selected is None else np.asarray(selected,dtype=bool)
    require(mask.shape==a.shape,"Eligibility array")
    counts = mask.sum(axis=1)
    valid = counts>0
    if not valid.any():
        return dict(scenes=0,observations=0)
    def within(b):
        return np.where(mask,b,0).sum(axis=1)[valid]/counts[valid]
    mean, absolute, square = within(a), within(np.abs(a)), within(a**2)
    result = dict(scenes=int(valid.sum()), observations=int(mask.sum()), mean=float(mean.mean()),
                  mean_abs=float(absolute.mean()), rms=float(np.sqrt(square.mean())),
                  q95_abs=float(np.quantile(np.abs(a[mask]),.95,method="linear")))
    if strata is not None:
        require(mask.all(), "No intervals for restricted rows")
        for field,y in [("mean",mean), ("rms",square)]:
            lo,hi,se,df = interval(y,strata)
            if lo is not None:
                if field=="rms":
                    lo, hi = max(0,lo)**.5,max(0,hi)**.5
                else:
                    result.update(mean_se=se, mean_df=df)
                result[field+"_lo"] = lo
                result[field+"_hi"] = hi
    return result


def units(name, margin):
    unit = "px" if margin else "logit"
    if "_gain" in name:
        return "ratio"
    if name.startswith(("matched_ms_difference","coupled_mse_difference","coupled_cross_term","coupled_added_square")):
        return unit+"^2"
    return unit


def order_accuracy(z):
    z = matrix(z)
    require(z.shape[1]==2, "Ordering pair")
    signed = z * np.array([1,-1])
    return (signed>0).astype(float) + .5*(signed==0)
