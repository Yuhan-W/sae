"""Offline checks of training and dev-only numerical logic. No model calls."""
import sys
from types import SimpleNamespace
import unittest
import numpy as np
from phase1_inputs import LEVELS, VIEWS, transformed
from experiments.affordance.dataset import plan_groups
from phase1_data import labels_from_geometry
import phase1_fit as f

def toy(t=4,o=2,h=12):
    # Generate synthetic labels without the archived manifest or model dependency.
    g = plan_groups("train") + plan_groups("dev")
    records={(v,z["group_id"],n):dict(labels=transformed(z["images"][n],v))
             for z in g for n in LEVELS for v in VIEWS}
    y,c,desc=labels_from_geometry(g,records)
    rng=np.random.default_rng(12312)
    a=rng.normal(size=(3,90,7,t,o,h))
    a[...,0]=y[...,0,None,None]+.1*a[...,0]
    a[...,1]=y[...,1,None,None]+.1*a[...,1]
    a[...,2]=y[...,2,None,None]+.1*a[...,2]
    a[2]=2.
    a[...,3]=3.
    # An order-only artifact should disappear in a paired average.
    if o==2:
        a[...,4]=[-1.,1.]
    return SimpleNamespace(Y=y,design=desc,features=lambda s,b:a,values=a,cues=c,
                           area=rng.random((3,90,7,3)),behavior=rng.normal(size=(3,90,7,6,2)))
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=toy()
        cls.bank=f.bank()
        cls.res,cls.wp,cls.dv=f.fit_one(cls.data,"final_reach",14,cls.bank)
    def test_bank(self):
        np.testing.assert_array_equal(f.bank(),self.bank)
        for r in self.bank:
            np.testing.assert_array_equal(np.sort(r),np.arange(180))
            t=r.reshape(60,3)
            self.assertEqual((t[:,0]%3).sum(),0)
            self.assertTrue(np.all(t[:,1:]//3==t[:,:1]//3))
    def test_wide_primal_dual(self):
        rng=np.random.default_rng(4213)
        x=rng.standard_normal((180,3584),dtype=np.float32)
        x[:,2]=1
        dev=rng.normal(size=(90,x.shape[1]))
        dev[:,2]=1000
        y=rng.normal(size=(180,3))
        r=f.Ridge(x)
        xx=x[:,r.keep].astype(float)
        z=(xx-xx.mean(0))/xx.std(0)
        z0=(dev[:,r.keep]-xx.mean(0))/xx.std(0)
        lam=np.array([.01,100,1e6])
        ans=[]
        for j,q in enumerate(lam):
            u=y[:,j]
            beta=np.linalg.solve(z@z.T+len(x)*q*np.eye(180),u-u.mean())
            ans.append(u.mean()+z0@z.T@beta)
        b,w=r.original(y,lam)
        self.assertTrue((w[2]==0).all())
        np.testing.assert_allclose(dev@w+b,np.stack(ans,axis=1),atol=1.e-9)
        np.testing.assert_allclose(r.predict(r.project(dev),y,lam),dev@w+b,atol=1.e-9)
    def test_paired_fits_and_null(self):
        for name,(a,b) in f.DIRECTIONS.items():
            prefix=name+"_"
            result=self.res[name]
            self.assertGreater(result["dev"]["change"],.98)
            self.assertEqual(result["dev"]["order"],1)
            self.assertAlmostEqual(result["dev"]["half"],1)
            self.assertAlmostEqual(result["dev"]["relative"],1)
            self.assertEqual(result["controls"]["blank_and_sign"]["half"]["blank"]["method"],"unavailable")
            self.assertAlmostEqual(result["controls"]["blank_and_sign"]["half"]["mirror_both"]["mean"],1)
            self.assertTrue(np.all(self.wp[prefix+"w"][:,3:5]==0))
            np.testing.assert_allclose(self.dv[prefix+"raw_orders"].mean(4),self.dv[prefix+"raw_levels"])
            src,other=f.FAMILIES[a],f.FAMILIES[b]
            true=self.data.Y[0,:60][:,src].reshape(180,3)
            goal=self.data.Y[0,60:][:,other]
            baseline=((goal[:,1:]-true.mean(0))**2).mean((0,1))
            null=self.dv[prefix+"null_draws"]
            self.assertEqual(null.shape,(200,6))
            for k in [0,87,199]:
                pred=[]
                for t in range(4):
                    X=self.data.values[0,:60][:,src,t].mean(2).reshape(180,-1)
                    V=self.data.values[0,60:][:,other,t].mean(2).reshape(90,-1)
                    keep=np.std(X,axis=0)>0
                    Z=(X[:,keep]-X[:,keep].mean(0))/X[:,keep].std(0)
                    D=(V[:,keep]-X[:,keep].mean(0))/X[:,keep].std(0)
                    fit=[]
                    for j,lam in enumerate(result["lambda_level"][t]):
                        y=true[self.bank[k],j]
                        w=np.linalg.solve(Z.T@Z+180*lam*np.eye(Z.shape[1]),Z.T@(y-y.mean()))
                        fit.append(D@w+y.mean())
                    pred.append(np.stack(fit,axis=1).reshape(30,3,3))
                m=f.metrics(f.bound(np.stack(pred)),goal,baseline)
                np.testing.assert_allclose([m[n].mean() for n in f.NULL],null[k],atol=1.e-10)
            for j,n in enumerate(f.NULL):
                q95=sorted(null[:,j])
                v=.95*q95[189]+.05*q95[190]
                self.assertAlmostEqual(result["null_q95"][n],v,places=10)
                self.assertEqual(result["floors"][n],.5 if n=="order" else max(result["null_q95"][n],0 if j in (0,1,3) else .5))
    def test_metrics(self):
        y=self.data.Y[0,60:][:,[0,3,4]]
        denom=((y[:,1:]-self.data.Y[0,:60][:,[0,1,2]].mean((0,1)))**2).mean((0,1))
        exact=f.metrics(y[None],y,denom)
        for k in f.NULL:
            self.assertAlmostEqual(exact[k].mean(),1)
        flat=f.metrics(y[None]*0,y,denom)
        for k in ["order","half","relative"]:
            self.assertAlmostEqual(flat[k].mean(),.5)
        switched=f.metrics(np.stack([y,-y]),y,denom)
        self.assertAlmostEqual(switched["endpoint"].mean(),-1)
        self.assertAlmostEqual(switched["change"].mean(),-1)
        high=y.copy()
        high[:,:,0]=[-128,128,128]
        self.assertEqual(f.metrics(f.bound(high[None]),y,denom)["change"].mean(),-64)
        self.assertEqual(len(exact["relative"]),15)
        self.assertEqual(len(exact["half"]),29)
    def test_no_control_features_in_fit(self):
        duplicate=toy()
        duplicate.values[1:]+=1e4
        r,w,d=f.fit_one(duplicate,"final_reach",14,self.bank)
        for k in self.wp:
            np.testing.assert_array_equal(self.wp[k],w[k])
        for name in r:
            self.assertEqual(r[name]["floors"],self.res[name]["floors"])
            self.assertEqual(r[name]["dev"],self.res[name]["dev"])
    def test_constant_site_and_tie_breaks(self):
        flat=toy(1,1)
        flat.values[:]=0
        results,wp,d=f.fit_one(flat,"image_mean",6,self.bank)
        for name in results:
            self.assertEqual(results[name]["lambda_level"],[[1e6]*3])
            self.assertEqual(results[name]["dev"]["order"],.5)
            self.assertEqual(results[name]["interval_preview"]["endpoint"]["method"],"bounded")
        r={(s,b):{n:dict(change_rmse=2.,rmse=1.) for n in f.DIRECTIONS} for s in f.PRIMARY for b in f.LAYERS}
        r["arm",6]={n:dict(change_rmse=0.,rmse=0.) for n in f.DIRECTIONS}
        self.assertEqual(f.select(r),("image_mean",6))
        r["final_reach",14]["radial_to_arm"]["change_rmse"]=.5
        self.assertEqual(f.select(r),("image_mean",6))
        r["final_reach",14]["arm_to_radial"]["change_rmse"]=.8
        self.assertEqual(f.select(r),("final_reach",14))
if __name__=="__main__":
    unittest.main(verbosity=2)
