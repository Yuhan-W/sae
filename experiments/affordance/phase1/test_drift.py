"""CPU tests of the follow-up with small synthetic arrays."""
import os
from unittest.mock import patch
import numpy as np
import unittest
# These archived CPU entry points set process variables at import time.
with patch.dict(os.environ):
    import phase1_drift as d

def fixture():
    rng=np.random.default_rng(872)
    y=np.repeat(np.tile([-24,-8,0,8,24],3),6)[:,None]+[0,-16,16,-16,16,0,0]
    x=rng.standard_normal((3,90,7,26))
    x[0,:,:,0]+=y*.1
    x[1,:,:,0]-=y*.1
    x[:,:,:,-1]=4
    return x,y
class Checks(unittest.TestCase):
    def test_joint_objective(self):
        x,y=fixture()
        for tr in d.FAMILIES.values():
            ids=np.arange(60)
            rows=x[0,:60][:,tr,:-1].reshape(180,-1)
            mu=rows.mean(0)
            sd=rows.std(0)
            a=(rows-mu)/sd
            M=(x[1,:60][:,tr,:-1].reshape(180,-1)-rows)/sd
            C=(x[0,:60,5,:-1]-x[0,:60,0,:-1])/sd
            R=(x[0,:60,6,:-1]-x[0,:60,0,:-1])/sd
            for mode in d.VARIANTS:
                gram=a.T@a/180+.01*np.eye(len(mu))
                for name,b in zip(d.KINDS,(C,R,M)):
                    if mode in (name,"joint"):
                        gram+=b.T@b/len(b)
                target=y[:60][:,tr].ravel()
                w=np.linalg.solve(gram,a.T@target/180)/sd
                intercept,estimate,residual=d.train(x,y,ids,tr,.01,mode)
                np.testing.assert_allclose(estimate,np.r_[w,0],atol=1.e-8)
                self.assertAlmostEqual(intercept,-mu@w,places=8)
                self.assertLess(residual,1.e-8)
    def test_isolation(self):
        x,y=fixture()
        for cols in d.FAMILIES.values():
            z=x.copy()
            z[:,60:]+=500
            z[2]*=-1
            other=[i for i in (1,2,3,4) if i not in cols]
            z[:,:,other]+=100
            z[1,:,[5,6]]*=3
            for mode in d.VARIANTS:
                a=d.train(x,y,np.arange(60),cols,.1,mode)
                b=d.train(z,y,np.arange(60),cols,.1,mode)
                np.testing.assert_array_equal(a[1],b[1])
                self.assertEqual(a[0],b[0])
    def test_drift(self):
        _,y=fixture()
        a=np.repeat(y[None,60:].astype(float),3,axis=0)
        a[0,:,5]+=2
        a[0,:,6]+=5
        a[1,:,1]+=8
        a[1,:,2]-=8
        v=d.evaluate(a,y[60:],[0,1,2])
        self.assertEqual(v["change"],1.)
        self.assertEqual(v["anchor"],16)
        self.assertEqual(v["mirror"]["q95"],8)
        self.assertEqual(v["rotation"]["mae"],5)
        a[1,0,1]+=30
        a[1,0,2]-=30
        z=d.deletion(a,[0,1,2],np.c_[np.repeat(np.arange(15),2)])
        self.assertEqual(z["mirror"]["groups"].tolist(),[0])
        self.assertEqual(z["mirror"]["below"],30)
    def test_illegal(self):
        x,y=fixture()
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            d.train(x,y,np.arange(61),[0,1,2],.01,"joint")
if __name__=="__main__":
    unittest.main(verbosity=2)
