"""Training sensitivity tests with synthetic features. No pretrained model or test split."""
import os
from unittest.mock import patch
import numpy as np
# These archived CPU entry points set process variables at import time.
with patch.dict(os.environ):
    import phase1_training as tr
import unittest
def synthetic():
    rng=np.random.default_rng(4831)
    design=np.c_[np.repeat(np.arange(15),4),np.tile([0,1],30)]
    labels=np.repeat(np.tile([-24,-8,0,8,24],3),4)[:,None]+[0,-16,16,-16,16,0,0]
    val=rng.normal(size=(60,7,4,7))
    val[:,:,:,0]=labels[:,:,None]+val[:,:,:,0]*.1
    val[:,:,:,1]=1
    inputs={s:(val[:,:,:1,:] if s.startswith("image") else val).copy() for s in tr.CANDIDATES}
    return inputs,labels,design
class TrainingTest(unittest.TestCase):
    def test_read_by_name(self):
        a=np.random.default_rng(421)
        F=a.normal(size=(7,12,3,9))
        v=a.normal(size=(7,3,4,9))
        p=dict(final=F,visual=v)
        sites=("arm","button","image_mean","base")
        text,pool=tr.read_training_site(p,1,sites)
        np.testing.assert_array_equal(pool[:,0],v[:,:,2])
        np.testing.assert_allclose(text[:,3],F[:,6:8].mean(1))
        p["order_visual_3"]=a.normal(size=(12,3,4,9))
        text,pool=tr.read_training_site(p,4,sites)
        np.testing.assert_allclose(pool[3,2],p["order_visual_3"][4:6,:,2].mean(0))
        np.testing.assert_allclose(pool[4,2],v[4,:,2])
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            tr.read_training_site(p,4,("arm","base","button","other"))
    def test_partition(self):
        a,y,d=synthetic()
        splits=tr.partitions(d)
        self.assertEqual(len(splits),32)
        for v in range(8):
            group=splits[v*4:(v+1)*4]
            for idx in (0,1,2):
                np.testing.assert_array_equal(np.sort(np.concatenate([z[idx] for z in group])),
                                              np.repeat(np.arange(60),2 if idx==0 else 1))
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            tr.partitions(np.zeros_like(d))
    def test_dual(self):
        rng=np.random.default_rng(548)
        a=rng.normal(size=(90,145))
        a[:,0]=4
        b=rng.normal(size=(45,145))
        y=rng.normal(size=90)+.4
        out=tr.estimates(a,y,b,tr.GRID)
        z=(a[:,1:]-a[:,1:].mean(0))/a[:,1:].std(0)
        v=(b[:,1:]-a[:,1:].mean(0))/a[:,1:].std(0)
        for ix,w in enumerate(tr.GRID):
            beta=np.linalg.solve(z.T@z+90*w*np.eye(144),z.T@(y-y.mean()))
            np.testing.assert_allclose(out[ix].ravel(),v@beta+y.mean(),atol=1.e-10)
        np.testing.assert_allclose(tr.estimates(a*0,y,b,tr.GRID),np.full_like(out,y.mean()))
    def test_metrics_and_leakage(self):
        a,y,d=synthetic()
        split=tr.partitions(d)[0]
        k,x,o,p=tr.fold(a,y,split)
        self.assertTrue(o[:,:,:,:, :,1].min()>.95)
        for z in a.values():
            z[split[2]]=-2*z[split[2]]
        m,w,z,u=tr.fold(a,y,split)
        self.assertEqual(k,m)
        np.testing.assert_array_equal(p,u)
        np.testing.assert_array_equal(x,w)
        self.assertTrue((z[...,1]<0).all())
    def test_complete(self):
        a,y,d=synthetic()
        r,arrays=tr.crossfit(a,y,d,2,repeats=2)
        self.assertEqual(sum(r["frequencies"].values()),8)
        self.assertTrue(r["selected"]["radial_to_arm"]["transfer"]["n30"]["change"]>.95)
        self.assertEqual(arrays["held_scores"].shape,(8,6,2,2,2,15,7))
        for v in r["selected"].values():
            for tag in ("transfer","within"):
                s=v[tag]
                self.assertAlmostEqual(s["n45"]["change"]-s["n30"]["change"],np.mean(s["per_repeat_change"]))
if __name__=="__main__":
    unittest.main(verbosity=2)
