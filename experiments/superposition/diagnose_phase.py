"""Post-hoc initialization diagnostic; never substitutes primary random-start runs."""
import json
import torch
from run import ROOT,forward,sample,evaluate_models

def main():
 cfg=json.loads((ROOT/'config.json').read_text());torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 records=[]
 for seed in range(10):
  p=torch.tensor([.01]);imp=torch.ones(1,2)
  w=torch.nn.Parameter(torch.tensor([[[1.,-1.]]]))
  b=torch.nn.Parameter(torch.zeros(1,2));g=torch.Generator().manual_seed(seed+2000000)
  opt=torch.optim.AdamW([w,b],lr=cfg['lr'],weight_decay=cfg['weight_decay'])
  for _ in range(10000):
   x=sample(g,cfg['batch'],2,p);loss=(forward(x,w,b)-x).square().mean()
   opt.zero_grad();loss.backward();opt.step()
  with torch.no_grad(): metrics=evaluate_models(w,b,p,imp,True,cfg['test_samples'],seed+2900000)[0]
  records.append({'seed':seed,'p':.01,'importance':[1.,1.],'w':w.detach().tolist()[0],'b':b.detach().tolist()[0],**metrics})
 (ROOT/'results'/'phase_initialization_diagnostic.json').write_text(json.dumps(records,indent=2)+'\n')
 print('Warm start regimes:',[r['regime'] for r in records],flush=True)
if __name__=='__main__':main()
