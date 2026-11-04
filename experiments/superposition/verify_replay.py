"""Replay one complete training group and compare saved numerical outputs."""
import json
import numpy as np
import torch
from run import ROOT,train

cfg=json.loads((ROOT/'config.json').read_text())
torch.set_num_threads(cfg['threads']);torch.use_deterministic_algorithms(True)
w,b,logs,metrics,seconds=train(cfg['experiments']['main_relu'],0,cfg['steps'],cfg['batch'],cfg['lr'],cfg['weight_decay'],cfg['test_samples'])
saved=np.load(ROOT/'results/main_relu_seed0.npz')
assert np.array_equal(w,saved['w']) and np.array_equal(b,saved['b'])
old=json.loads((ROOT/'results/main_relu_seed0.json').read_text())
assert logs==old['training']
assert all(r['loss']==m['loss'] for r,m in zip(old['rows'],metrics))
(ROOT/'results/replay_check.json').write_text(json.dumps({'experiment':'main_relu','seed':0,'models':8,'steps':10000,'weights_bitwise_equal':True,'biases_bitwise_equal':True,'training_trace_equal':True,'test_losses_equal':True,'seconds':seconds,'scope':'Same CPU, environment and code; not a cross-device determinism claim.'},indent=2)+'\n')
print('Full replay passed: 8 models, 10,000 steps, weights, biases, traces and test losses match.')
