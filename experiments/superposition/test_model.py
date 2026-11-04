"""Numerical checks for the scientific implementation, not training outcomes."""
import json
import torch
from run import forward, sample, ROOT

def main():
 torch.set_num_threads(1);torch.manual_seed(314)
 x=torch.rand(3,17,5,dtype=torch.float64)
 w=torch.randn(3,2,5,dtype=torch.float64,requires_grad=True)
 b=torch.randn(3,5,dtype=torch.float64,requires_grad=True)
 y=forward(x,w,b)
 # Author layout: [batch, instance, feature] and [instance, feature, hidden].
 z=torch.einsum('bif,ifh->bih',x.transpose(0,1),w.transpose(1,2))
 z=(torch.einsum('bih,ifh->bif',z,w.transpose(1,2))+b).relu().transpose(0,1)
 torch.testing.assert_close(y,z)
 g1=torch.autograd.grad(y.square().sum(),(w,b),retain_graph=True)
 g2=torch.autograd.grad(z.square().sum(),(w,b))
 for a,c in zip(g1,g2):torch.testing.assert_close(a,c)
 identity=torch.eye(5,dtype=torch.float64)[None].expand(3,-1,-1)
 torch.testing.assert_close(forward(x,identity,torch.zeros_like(b)),x)
 a=torch.tensor([[[.7,0.],[0.,.4],[.7,.4]]])
 pred=forward(a,torch.tensor([[[1.,-1.]]]),torch.zeros(1,2))
 torch.testing.assert_close(pred,torch.tensor([[[.7,0.],[0.,.4],[.3,0.]]]))
 p=torch.tensor([.1,.5,1.]);v=sample(torch.Generator().manual_seed(20),200000,2,p)
 assert ((v>0).float().mean((1,2))-p).abs().max()<.003
 assert (v.mean((1,2))-p/2).abs().max()<.003
 assert (v.var((1,2),unbiased=False)-(p/3-p*p/4)).abs().max()<.003
 imp=torch.tensor([1.,.7,.49,.343,.2401],dtype=torch.float64)
 error=(y-x).square()*imp
 torch.testing.assert_close(error.mean((1,2)).sum(),error.transpose(0,1).mean((0,2)).sum())
 out={'forward_matches_author':True,'gradients_match_author':True,'loss_normalization_matches':True,'identity_reconstruction':True,'antipodal_interference':True,'sampler_moments':True,'note':'Implementation checks only; not evidence of learned superposition.'}
 (ROOT/'results'/'implementation_checks.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
