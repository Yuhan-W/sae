"""Recompute primary metrics from saved checkpoints without training."""
from pathlib import Path
import argparse,numpy as np
from experiment import evaluate,writecsv
p=argparse.ArgumentParser();p.add_argument('roots',type=Path,nargs='+');args=p.parse_args()
for root in args.roots:
    data=dict(np.load(root/'data/dataset.npz'));rows=[];groups=[];edits=[]
    for path in sorted((root/'checkpoints').glob('N*_s*.npz')):
        if '_analysis' in path.stem:continue
        s=dict(np.load(path))
        for key in ['n','k','seed','best_step']:s[key]=int(s[key])
        r,g,e=evaluate(s,data,root,path.stem);rows.append(r);groups+=g;edits+=e
    writecsv(root/'data/runs.csv',rows);writecsv(root/'data/by_density.csv',groups);writecsv(root/'data/edits.csv',edits)
    print('Re-evaluated',len(rows),'saved checkpoints in',root)
