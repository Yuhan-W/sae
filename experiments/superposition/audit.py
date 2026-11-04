"""Continue prespecified endpoint and central phase runs without resetting AdamW."""
import json, time
from pathlib import Path
import torch
from run import ROOT, forward, sample, evaluate_models

def main():
 cfg=json.loads((ROOT/'config.json').read_text());torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 records=[]
 for name,spec in cfg['experiments'].items():
  for seed in spec['seeds']:
   source=ROOT/'results'/f'{name}_seed{seed}'
   original=json.loads(source.with_suffix('.json').read_text())['rows']
   selected=[i for i,r in enumerate(original) if (name!='phase' and i in [0,len(original)-1]) or (name=='phase' and abs(r['importance'][1]-1)<1e-8 and any(abs(r['p']-p)<1e-8 for p in [1,.1,.01]))]
   state=torch.load(str(source)+'_state.pt',weights_only=True)
   w=torch.nn.Parameter(state['w'][selected].clone());b=torch.nn.Parameter(state['b'][selected].clone())
   opt=torch.optim.AdamW([w,b],lr=cfg['lr'],weight_decay=cfg['weight_decay'])
   sd=state['optimizer']
   for v in sd['state'].values():
    for key in ['exp_avg','exp_avg_sq']:v[key]=v[key][selected].clone()
   opt.load_state_dict(sd)
   g=torch.Generator();g.set_state(state['generator'])
   p=torch.tensor([original[i]['p'] for i in selected]);imp=torch.tensor([original[i]['importance'] for i in selected])
   with torch.no_grad(): before_metrics=evaluate_models(w,b,p,imp,spec['model']=='relu',cfg['test_samples'],seed+1900000)
   for _ in range(cfg['steps']):
    x=sample(g,cfg['batch'],spec['n'],p)
    loss=((forward(x,w,b,spec['model']=='relu')-x).square()*imp[:,None]).mean((1,2)).sum()
    opt.zero_grad();loss.backward();opt.step()
   with torch.no_grad(): after=evaluate_models(w,b,p,imp,spec['model']=='relu',cfg['test_samples'],seed+1900000)
   for k,i in enumerate(selected):
    before=original[i]
    records.append({'experiment':name,'seed':seed,'p':before['p'],'importance':before['importance'],'before':before_metrics[k]['normalized_loss'],'before_metrics':before_metrics[k],'primary_before':before['normalized_loss'],'after':after[k]['normalized_loss'],'count_before':before['represented'],'count_after':after[k]['represented'],'regime_before':before.get('regime'),'regime_after':after[k].get('regime'),'after_metrics':after[k],'w_after':w[k].detach().tolist(),'b_after':b[k].detach().tolist()})
   print(f'audit {name} seed={seed} selected={len(selected)}',flush=True)
 (ROOT/'results'/'continuation.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
