"""Compare the vectorized dev power grid with direct group-level calculations."""
import unittest
import numpy as np
from scipy.stats import t
import phase1_planning as p

class Conditional(unittest.TestCase):
    def test_counts(self):
        rng=np.random.default_rng(24)
        x=rng.uniform(size=(15,2,6))
        W=np.array([15,65,1,15,65,1])
        z=rng.binomial(4,.5,size=(10,15)).astype(float)
        z[0]=0
        out=p.limit(x,z,60,W)
        product=p.product_bound(x,z,60,.9)
        for i,row in enumerate(z.astype(int)):
            raw=np.stack([np.vstack([np.tile(r[0],(k,1)),np.tile(r[1],(4-k,1))]) for r,k in zip(x,row)])
            mean=raw.mean((0,1))
            np.testing.assert_allclose(mean,out["point"][i])
            if i>0:
                v=raw.var(axis=1,ddof=1)/4/15**2
                df=v.sum(0)**2/(v**2/3).sum(0)
                hw=t.ppf(.975,df)*np.sqrt(v.sum(0))
                np.testing.assert_allclose(mean-hw,out["student_unscreened"][i])
            else:
                np.testing.assert_allclose(out["all_H"][i],out["student_unscreened"][i])
            lam=np.tile([.9,.9,.5],2)
            factors=1-lam*(1-raw)/p.MAXIMA
            bound=1-p.MAXIMA*np.minimum(1,(1-(.025*np.prod(factors,axis=(0,1)))**(1/60))/lam)
            np.testing.assert_allclose(bound,product[i],rtol=1e-10,atol=1e-12)
    def test_all_perfect(self):
        values=np.ones((15,2,6))
        cut=np.tile([0.,0.,.5],2)
        widths=np.tile([13.87,65.,1.],2)
        for n,want in [(60,False),(180,False),(240,True)]:
            x=p.summary_for_n(values,cut,widths,n,100)
            self.assertEqual(x["product_1"]["joint"],int(want)*100)
            self.assertEqual(x["all_H"]["joint"],0)
        self.assertEqual(p.first_n(1,65),7800)
        self.assertIsNone(p.first_n(0,65))
    def test_extremes(self):
        scores=np.ones((15,2,6))
        scores[0,1]=1-p.MAXIMA
        counts=np.full((2,15),4.)
        counts[1,0]=3.
        p1=p.product_bound(scores,counts,60,1.)
        p9=p.product_bound(scores,counts,60,.9)
        self.assertTrue(np.isfinite(p1).all())
        np.testing.assert_array_equal(p1[1,:2],1-p.MAXIMA[:2])
        self.assertTrue(np.all(p9[1,:2]>p1[1,:2]))
if __name__=="__main__":
    unittest.main(verbosity=2)
