"""Data-independent fixtures. No model, no remote access, no inferential gate."""
import math
import unittest
from collections import Counter

import numpy as np

from experiments.affordance.polar.verify import roster
import polar_design as d
import polar_raster as r
import polar_metrics as m
import polar_capture as c
import polar_export as e


def analytic(panel, fn):
    g = d.sample(panel,0,0,0)
    s = d.positions(g, g["phi"])
    return m.contrasts(panel, [[fn(s[z]) if z in s else 0.0 for z in d.NAMES[panel]]], True)


class Algebra(unittest.TestCase):
    def test_ideal(self):
        for panel in d.SEEDS:
            t = analytic(panel,lambda z:z["m"])
            for k in ("radial","arm"):
                m.close(t[k],[[16,-16]])
                m.close(t[k+"_gain"],[[1,1]])
            if panel=="A":
                m.close(t["matched_ms_difference"],[[-256]])
                m.close(t["radial_interaction"],[[0,0]])
                m.close(t["bearing_reference"],[[0]])
            else:
                m.close(t["coupled_mse_difference"],[[0,0]])
                m.close(t["bearing_component"],[[0,0]])
                m.close(t["radial_component"],[[16,-16]])

    def test_offset_can_survive_zero_interaction(self):
        t = analytic("A",lambda s:s["m"] + .5*s["beta"])
        for level in ("reference","in","out","long","short"):
            m.close(t["bearing_"+level], [[12]])
        m.close(t["radial_interaction"],[[0,0]])
        m.close(t["chord_midpoint"],[[0]])
        self.assertGreater(float(t["chord_halfspan"][0,0]),0)

    def test_interaction_both_steps(self):
        t = analytic("A",lambda s:s["m"]*s["beta"]/24)
        m.close(t["radial_interaction"],[[16,-16]])
        m.close(t["arm_interaction"],[[16,-16]])
        m.close(t["halfspan_interaction"],[[16]])

    def test_cancellation_and_nonunique_split(self):
        t = analytic("B",lambda s:abs(s["button"][0]-s["pin"][0]))
        m.close(t["coupled"],[[0,0]])
        m.close(t["radial_component"],-t["bearing_component"])
        self.assertTrue((np.abs(t["radial_component"])>1).all())
        self.assertTrue((np.abs(t["polar_interaction"])>.1).all())
        self.assertTrue((np.abs(t["bearing_after_radial"]-t["bearing_first"])>.1).all())

    def test_mixed_signal(self):
        a = np.zeros((1,len(d.NAMES["B"])))
        for key,value in {"in":12,"out":-10,"beta_in":1,"beta_out":2,"joint_in":15,"joint_out":-14}.items():
            a[0,d.NAMES["B"].index(key)] = value
        t = m.contrasts("B",a,True)
        m.close(t["coupled_mse_difference"],[[-15,-32]])
        m.close(t["bearing_component"],[[2,-1]])
        m.close(t["radial_component"],[[13,-13]])
        m.close(t["polar_interaction"],[[2,-6]])

    def test_clipping_before_contrasts(self):
        a = np.full((1,len(d.NAMES["A"])),63.)
        a[0,d.NAMES["A"].index("in")] += 16
        t = m.contrasts("A",np.clip(a,-64,64),True)
        m.close(t["radial"],[[1,0]])
        self.assertNotIn("radial_error", m.contrasts("A",a,False))

    def test_interval_stratification(self):
        s = np.repeat(np.arange(60),4)
        y = np.arange(240)
        lo,hi,se,df = m.interval(y,s)
        self.assertAlmostEqual(se,1/12)
        self.assertAlmostEqual(df,180)
        self.assertAlmostEqual((lo+hi)/2,119.5)
        k = np.random.default_rng(123).permutation(240)
        np.testing.assert_allclose(m.interval(y[k],s[k]),(lo,hi,se,df))
        self.assertEqual(m.interval(s,s),(None,)*4)
        with self.assertRaises(ValueError):
            m.interval(y,s*0)

    def test_weight_groups_not_steps(self):
        stats=m.describe([[10,200],[2,4]],selected=[[1,0],[1,1]])
        self.assertEqual(stats["scenes"],2)
        self.assertEqual(stats["observations"],3)
        self.assertAlmostEqual(stats["mean"],6.5)
        self.assertAlmostEqual(stats["rms"],math.sqrt(55))
        self.assertEqual(m.describe([[1,2]],selected=[[0,0]])["scenes"],0)


class Acquisition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gs = roster()

    def test_roster(self):
        self.assertEqual(d.digest(self.gs),d.ROSTER)
        for p in d.SEEDS:
            gs = [g for g in self.gs if g["panel"]==p]
            self.assertEqual(len(gs),240)
            for g in gs:
                s=d.positions(g,g["phi"])
                d.validate(g,s)
                if p=="B":
                    self.assertGreaterEqual(min(abs(z["button"][0]-224) for z in s.values()),12-1e-8)
        self.assertEqual(sum(len(r.edges(g["panel"])) for g in self.gs),8160)

    def test_negative_checks(self):
        for g in (self.gs[0], self.gs[-1]):
            s=d.positions(g,g["phi"])
            s["in"]["beta"]+=2
            with self.assertRaises(ValueError):
                d.validate(g,s)
            s["in"]["button"][0]=224.1
            self.assertFalse(d.pin_ok(s))

    def test_schedule(self):
        seen, texts = Counter(), set()
        run, logical = 0,0
        fake = {}
        for g in e.capture_order(self.gs):
            levels = len(d.NAMES[g["panel"]])
            cache = np.zeros((levels,2),bool)
            for index, prompt in enumerate(r.prompts(g)):
                texts.add(prompt)
                logical += levels
                key=g["background"],prompt
                cache[-1,index]=seen[key]>=2
                run += levels-int(cache[-1,index])
                seen[key]+=1
            fake[g["gid"]]=np.zeros((levels,4,3)),np.zeros((levels,2,6)),cache
        e.check_blanks(self.gs,fake)
        self.assertEqual((len(seen),len(texts),logical,run),(16,8,15840,14912))
        self.assertEqual(run+2*len(texts)+2*len(c.REPEAT)+45,c.TOTAL)
        self.assertLess(c.TOTAL,15000)
        fake[self.gs[-1]["gid"]][2][-1,0]=False
        with self.assertRaises(ValueError):
            e.check_blanks(self.gs,fake)

    def test_affine_replay_and_shape(self):
        rng=np.random.default_rng(10)
        w=[(rng.normal(size=(3584,3)),rng.normal(size=3)) for _ in c.KEYS]
        x=rng.standard_normal((5,3584),dtype=np.float32)
        y=np.stack([x@a+b for a,b in w],axis=1)
        self.assertLess(e.independent(x,w,y),1.e-9)
        y[2,1,0]+=.02
        with self.assertRaises(ValueError):
            e.independent(x,w,y)

    def test_uniform_and_score(self):
        visual=np.broadcast_to(np.arange(256,dtype=np.float32)[None,:,None],(3,256,3584))
        np.testing.assert_array_equal(c.feature(visual), np.full(3584,127.5))
        tokens={"candidates":{key:[k] for k,key in enumerate(c.SURFACES)}}
        row=dict(surface_log_probs=dict(zip(c.SURFACES,np.log([.125,.25,.125,.0625]))),
                 token_ids=tokens["candidates"],n_tokens={key:1 for key in c.SURFACES},
                 margin=np.log(2),candidate_mass=.5625)
        values=c.score_record(row,tokens)
        scores=np.tile(np.array(values),(2,2,1))
        e.coherent(np.zeros((2,4,3)),scores,np.zeros((2,2),bool),2)
        row["margin"]+=.01
        with self.assertRaises(ValueError):
            c.score_record(row,tokens)

    def test_smoke_projection(self):
        self.assertLess(c.budget(210,40,280)["projected_s"],3360)
        self.assertGreater(c.budget(210,70,280)["projected_s"],3360)
        self.assertLessEqual(9880 + 4543 + 57*60, 18000)


if __name__=="__main__":
    unittest.main()
