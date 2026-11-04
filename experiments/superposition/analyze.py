"""Validate stored evidence and derive an auditable comparison summary."""
import json,hashlib
from collections import Counter
import numpy as np
from run import ROOT

def quadrature(row, order=64):
    z,v=np.polynomial.legendre.leggauss(order);z=(z+1)/2;v=v/2
    w=np.asarray(row['w']);b=np.asarray(row['b']);imp=np.asarray(row['importance']);p=row['p']
    def err(x):return (((np.maximum(x@w.T@w+b,0)-x)**2)*imp).mean(-1)
    solo1=np.column_stack([z,z*0]);solo2=solo1[:,::-1]
    both=np.stack(np.meshgrid(z,z,indexing='ij'),-1).reshape(-1,2)
    return float((1-p)**2*err(np.zeros((1,2)))[0]+p*(1-p)*np.sum(v*(err(solo1)+err(solo2)))+p*p*np.sum(np.outer(v,v).ravel()*err(both)))

def main():
 rows=json.loads((ROOT/'results/all_runs.json').read_text());cfg=json.loads((ROOT/'config.json').read_text())
 assert len(rows)==940 and len({(r['experiment'],r['seed'],r['index']) for r in rows})==940
 errors=[]
 for r in rows:
  w=np.array(r['w']);gram=w.T@w
  assert np.allclose(gram,r['gram'],atol=2e-6)
  assert np.allclose(np.sqrt(np.diag(gram)),r['norms'],atol=2e-6)
  assert abs(np.mean(np.array(r['mse'])*r['importance'])-r['loss'])<1e-7
  assert abs(r['loss']/r['constant_baseline']-r['normalized_loss'])<1e-7
  assert r['represented']==sum(np.array(r['norms'])>.5)
  assert all(c>0 for c in r['active_count'])
 phase=[]
 for r in rows:
  if r['experiment']=='phase':
   a=quadrature(r,64);b=quadrature(r,128)
   phase.append({'seed':r['seed'],'index':r['index'],'p':r['p'],'importance':r['importance'][1],'quadrature_loss':b,'quadrature_relative':b/r['constant_baseline'],'order_difference':abs(a-b),'mc_loss':r['loss'],'mc_se':r['test_se'],'regime':r['regime']})
 audit=json.loads((ROOT/'results/continuation.json').read_text())
 warm=json.loads((ROOT/'results/phase_initialization_diagnostic.json').read_text())
 p=.01;candidate=p*p/6;baseline=p/3-p*p/4
 summary={'primary_models':940,'audit_models':60,'diagnostic_models':10,'main_sparse_counts':[r['represented'] for r in rows if r['experiment']=='main_relu' and r['p']==.01], 'main_sparse_relu_relative':float(np.mean([r['normalized_loss'] for r in rows if r['experiment']=='main_relu' and r['p']==.01])), 'main_sparse_linear_relative':float(np.mean([r['normalized_loss'] for r in rows if r['experiment']=='main_linear' and r['p']==.01])), 'phase_sparse_balanced_regimes':dict(Counter(r['regime'] for r in rows if r['experiment']=='phase' and r['p']==.01 and r['importance'][1]==1)), 'warm_start_regimes':dict(Counter(r['regime'] for r in warm)), 'audit_flags':[{'experiment':r['experiment'],'seed':r['seed'],'p':r['p']} for r in audit if (r['before']-r['after'])/r['before']>.05 or r['count_before']!=r['count_after'] or r['regime_before']!=r['regime_after']], 'candidate_antipodal_loss':candidate,'candidate_antipodal_relative':candidate/baseline,'candidate_one_feature_loss':baseline/2,'max_quadrature_64_128_difference':max(r['order_difference'] for r in phase),'derived_metrics_consistent':True}
 (ROOT/'results/phase_quadrature.json').write_text(json.dumps(phase,indent=2)+'\n')
 (ROOT/'results/analysis_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
