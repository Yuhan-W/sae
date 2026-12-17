"""Aggregate matched answer controls without pooling templates or answer orders."""
from collections import defaultdict
import numpy as np
import phase1_inputs as q
from phase1_capture import folder
from phase1_data import require,read_json,atomic_json,numeric

def run(data,root):
    bygroup=defaultdict(lambda:defaultdict(list))
    paired=defaultdict(lambda:defaultdict(list))
    n=0
    for g in data.gs:
        gid=g["group_id"]
        rows=[read_json(folder(g,v)/"rows.json") for v in q.VIEWS]
        local=defaultdict(dict)
        for original,mirror,blank in zip(*rows,strict=True):
            j,t,o=original["judgment"],original["template"],original["order"]
            for record in (mirror,blank):
                require(all(record[k]==original[k] for k in ("group","name","prompt","judgment","template","order","token_ids")),
                        "Control row mismatch")
            unchanged=j in ("reach_pos","reach_neg","probe_vertical")
            require(blank["answer"]==original["answer"] and (mirror["answer"]==original["answer"])==unchanged,"Wrong control truth")
            first=original["first_listed"]
            key=(g["split"],j,t,original["answer"])
            trial=[]
            for row in (original,mirror,blank):
                first_win=(row["prediction"]==first)
                trial.extend((float(row["margin"]),float(row["candidate_mass"]),float(row["correct"]),
                        float(first_win),float(row["tie"]),.5 if row["tie"] else float(first_win)))
            bygroup[key+(o,)][gid].append(trial)
            local[key+(original["name"],)][o]=[z["margin"] for z in (original,mirror,blank)]
            n+=3
        for k,by_order in local.items():
            require(set(by_order)==set(q.ORDERS),"Missing prompt order")
            z=np.asarray([by_order[o] for o in q.ORDERS])
            bar=z.mean(0)
            polarity=-1 if k[1]=="reach_neg" else 1
            sign=1 if k[1] in ("reach_pos","reach_neg","probe_vertical") else -1
            paired[k[:4]][gid].append([*bar,*((z[0]-z[1])/2),polarity*(bar[1]-bar[0]),
                                      polarity*(sign*bar[1]-bar[0]),polarity*(bar[2]-bar[0])])
    require(n==31842,"Row count")
    def table(bucket,names):
        result=[]
        for key,units in sorted(bucket.items()):
            xs=np.array([np.mean(r,axis=0) for r in units.values()])
            result.append(dict(stratum=key,n_groups=len(units),n_trials=sum(map(len,units.values())),
                               group_mean=dict(zip(names,xs.mean(0)))))
        return result
    stats=table(bygroup,[v+"_"+m for v in q.VIEWS for m in ("margin","mass","correct","first","tie","half_credit_first")])
    shifts=table(paired,[v+"_bar" for v in q.VIEWS]+[v+"_order_bias" for v in q.VIEWS]+
                 ["mirror_shift","truth_corrected_mirror_shift","blank_shift"])
    require(sum(v["n_trials"] for v in shifts)*6==n and sum(v["n_trials"] for v in stats)*3==n,"Pair groups")
    atomic_json(root/"behavior_controls.json",numeric(dict(capture=data.run_id,score_rows=n,
        index=["split","judgment","template","original_truth","order (raw table only)"],
        orientation="First canonical candidate minus second. For shifts only, invert negative reach margins.",
        raw=stats,order_pairs=shifts)))
