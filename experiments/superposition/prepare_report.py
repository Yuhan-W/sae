"""Build a reviewed snapshot from saved runs, without fitting or selecting models."""
import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
from run import ROOT

report=ROOT.parents[1]/'reports'/'superposition'/'src'/'data.json'
snapshot=json.loads(report.read_text())
rows=[]
for name in json.loads((ROOT/'config.json').read_text())['experiments']:
 for path in sorted((ROOT/'results').glob(f'{name}_seed*.json')):
  rows+=json.loads(path.read_text())['rows']
for r in rows:
 r['inactive_mse']=[v if c<65536 else None for v,c in zip(r['inactive_mse'],r['active_count'])]
queries={}
for group,names in [('main',['main_linear','main_relu']),('geometry',['geometry']),('phase',['phase'])]:
 selected=[r for r in rows if r['experiment'] in names]
 queries[group]={'rows':selected,'source':{'label':'New synthetic-data experiment: '+group,'files':['experiments/superposition/config.json','experiments/superposition/run.py','experiments/superposition/results/'], 'evidenceFlow':[{'title':'Generate and train','detail':'Independent Bernoulli(p) masks times Uniform(0,1) magnitudes. Fixed config and independent seeds; 10,000 AdamW steps.'},{'title':'Evaluate','detail':'65,536 fresh samples per condition/seed, disjoint training RNG; all seeds retained.'}], 'metricDefinitions':[{'label':'Normalized loss','definition':'Held-out importance-weighted MSE / optimal constant-predictor MSE. Baseline = mean(importance) * (p/3-p^2/4). Lower is better; 1 is constant prediction.'},{'label':'Represented features','definition':'Number of weight-column norms > 0.5. Sensitivity counts at 0.25 and 0.75 are retained. This is an operational threshold.'},{'label':'Interference','definition':'Sum of squared projections of other columns on the selected unit feature direction.'}]}}
audit=ROOT/'results'/'continuation.json'
queries['audit']={'rows':json.loads(audit.read_text()) if audit.exists() else [],'source':{'label':'Prespecified 10,000-step continuation audit','files':['experiments/superposition/audit.py','experiments/superposition/results/continuation.json'],'evidenceFlow':[{'title':'Continue training','detail':'Saved AdamW moments, selected endpoint/central runs, fresh test samples. Original runs remain the primary evidence.'}]}}
for key,file,label in [('diagnostic','phase_initialization_diagnostic.json','Post-hoc antipodal initialization diagnostic'),('quadrature','phase_quadrature.json','Post-hoc two-feature population-loss quadrature')]:
 path=ROOT/'results'/file
 queries[key]={'rows':json.loads(path.read_text()) if path.exists() else [],'source':{'label':label,'files':['experiments/superposition/results/'+file],'evidenceFlow':[{'title':label,'detail':'Supplementary diagnostic; primary random-start runs remain unchanged.'}]}}
snapshot.update(title='Toy Models of Superposition — question, mechanism, evidence',surface='dashboard',status='observed',buildStatus='creating',generatedAt=datetime.now(timezone.utc).isoformat(),queries=queries,report={'asOf':'2026-10-23'})
report.write_text(json.dumps(snapshot)+'\n')
print({k:len(v['rows']) for k,v in queries.items()})
