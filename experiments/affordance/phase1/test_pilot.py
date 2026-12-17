"""CPU tests using planned geometry and synthetic arrays only. No model or real outcomes."""
from __future__ import annotations
import json
import unittest
import zipfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
import os
import numpy as np
import pilot_inputs as p
import pilot_data as data
# These archived CPU entry points set process variables at import time.
with patch.dict(os.environ):
    import pilot_fit as fit
    import pilot_panel as panel
import phase1_diagnostics as diag
from test_integration import fixture
from phase1_data import numeric,atomic_json,digest,file_hash,read_json
from experiments.visual_binding.common import atomic_npz

def make_fake(groups,seed):
    rows={(v,g["group_id"],n):dict(labels=p.q.transformed(g["images"][n],v))
          for v in p.VIEWS for g in groups for n in p.LEVELS}
    y,c,design=data.level_targets(groups,rows)
    rng=np.random.default_rng(seed)
    values=rng.normal(size=(3,60,7,12))
    values[0,:,:,:3]+=y*[.9,.92,1.]
    values[1,:,:,:3]+=y*[.9,-.92,-1.]
    values[2]=2.
    values[...,3:5]=[3.,0.]
    return SimpleNamespace(x=values,y=y,cues=c,design=design,area=rng.uniform(size=(60,7,3)),
           ids=[g["group_id"] for g in groups],behavior=rng.normal(size=(3,60,7,6,2)),
           mass=rng.uniform(size=(3,60,7,6,2)),rows=21000+seed)

class Pilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Planned geometry only. The original capture separately checks all image hashes.
        with p.generated_blocks():
            groups = [group for name in p.BLOCKS for group in p.ds.plan_groups(name)]
        roster = [
            [g["group_id"], g["L0"], g["m0"], g["offset"], g["sx"], g["sy"], g["phi"],
             g["rot_sign"], g["inner_width"], g["button_fill"], g["arm_fill"], g["background"],
             g.get("ordinary_bearing"), g.get("disagree_dx")] for g in groups
        ]
        assert p.digest(roster) == p.ROSTER
        cls.planned_groups = groups
        cls.blocks={block:make_fake(groups[i*60:i*60+60],i+1) for i,block in enumerate(p.BLOCKS)}

    def test_complementary_subsets(self):
        # Isolate only the two geometry readers inside the archived synthetic check.
        # Its full fit, dual verification, 32 partitions and scoring run unmodified.
        with patch.dict(os.environ):
            import pilot_readout
        primary = p.ds.plan_groups("train") + p.ds.plan_groups("dev")
        with patch.object(data.q, "groups", return_value=(None, primary)), \
                patch.object(p, "planned", return_value=(self.planned_groups, p.ROSTER)):
            pilot_readout.synthetic()

    def test_layout_and_control_geometry(self):
        for block,eligible in zip(p.BLOCKS,[110,108,112]):
            t=self.blocks[block]
            self.assertEqual(t.design.shape,(60,5))
            self.assertEqual(len(set(t.ids)),60)
            for src,other in data.DIRECTIONS.values():
                tr,cols=data.FAMILY[src],data.FAMILY[other]
                y=t.y
                pred=np.stack([y,y*[1,-1,-1],y*0])
                settings=dict(train_center=[0,0,0],q95={k:0 for k in ["mirror","arc","rotation"]})
                settings["calibrated"]={k:True for k in settings["q95"]}
                z,e=panel.score(pred,y,t.design,t.behavior,cols,tr,settings,{})
                self.assertEqual(z["margin"]["same"]["n_edits"],84)
                self.assertEqual(z["margin"]["crossing"]["n_edits"],36)
                self.assertEqual(z["reversal"]["half"]["n"],eligible)
                self.assertEqual(z["reversal"]["relative"]["n"],60)
                self.assertEqual(z["subgroups"]["reference_margin"]["24"]["n"],12)
                for k in ["half","relative"]:
                    self.assertEqual(z["reversal"][k]["both"],1)
                    self.assertEqual(z["control"][k],1)
                    self.assertEqual(z["blank"][k],.5)
                self.assertEqual(z["x_as_relative"],0)
                self.assertEqual(z["margin"]["gain"],1)
                self.assertEqual(z["margin"]["change_mae"],0)
                self.assertEqual(z["margin"]["endpoint"],1)
                self.assertEqual(z["margin"]["order"],1)
                self.assertTrue(np.all(e==[0,0,1]))
                self.assertEqual(max(k["q95"] for k in z["drift"].values()),0)
        with self.assertRaises(ValueError):
            data.combine(t,t)

    def test_triplet_bank(self):
        expected=["45865767f057fe024b339b62a7cd438146c96f4eb5355c9228bbfb9a3c1acc7b",
                  "7cf8011899c5e48aa21fc6c0c6f7c3a1334014db785ba396821e3d35a2f87330"]
        for n,h in zip([60,120],expected):
            maps=fit.bank(n)
            self.assertEqual(digest(maps.tolist()),h)
            if n==60:
                np.testing.assert_array_equal(maps,fit.f.bank())
            else:
                self.assertTrue(np.all((maps[:,:180]>=180).any(axis=1)))
            for m in maps.reshape(200,n,3):
                self.assertTrue(np.all(m//3==m[:,:1]//3))
                np.testing.assert_array_equal(np.sort(m[:,0]),np.arange(0,n*3,3))
                self.assertTrue(np.all((m[:,1:3]%3).sum(1)==3))

    def test_wide_true_and_shuffles(self):
        rng=np.random.default_rng(501)
        x=rng.normal(size=(360,3584))
        x[:,1]=5.
        y=rng.normal(size=(360,3))
        z=rng.normal(size=(90,3584))
        z[:,1]=1000.
        maps=fit.bank(120)[[0,19,189,199]]
        lam=np.array([.1,.01,1.])
        b,w,pred,gap=fit.train(x,y,z,lam,maps)
        self.assertTrue(np.all(w[1]==0))
        self.assertLess(gap,1.e-8)
        np.testing.assert_allclose(pred[:,0],z@w+b,atol=1.e-9)
        for i,m in enumerate(maps):
            intercept,coef=fit.f.Ridge(x).original(y[m],lam)
            np.testing.assert_allclose(pred[:,i+1],z@coef+intercept,atol=1.e-8)

    def test_order_clipping_and_weighting(self):
        y=self.blocks["panela"].y[:,[0,1,2]]
        flat=panel.margin_metrics(0*y,y)[0]
        self.assertEqual(flat["order"],.5)
        self.assertEqual(flat["change"],0)
        self.assertEqual(flat["endpoint"],0)
        a=y.copy()
        a[:,:,0]=[-128,128,128]
        self.assertEqual(panel.margin_metrics(panel.bounded(a),y)[0]["change"],-64)
        pred=y.copy()
        pred[y[:,0,0]==0,1:,0]=0
        result=panel.margin_metrics(pred,y)[0]
        self.assertAlmostEqual(result["order"],.9)
        self.assertAlmostEqual(result["change"],.8)
        self.assertAlmostEqual(result["change_rmse"]**2,result["amplitude_mse"]+result["center_mse"])
        self.assertEqual(len(np.unique(self.blocks["panela"].design[:,0])),15)
        self.assertEqual(np.count_nonzero(self.blocks["panela"].design[:,4]),30)
        small=np.array([[512.,256.,0],[0,0,1],[0,0,.5]])
        large=np.array([[0.,0.,1],[0,512.,0],[0,0,.5]])
        comparison=panel.paired(small,large)
        self.assertAlmostEqual(comparison["average"]["endpoint"],1/3)
        self.assertAlmostEqual(comparison["average"]["change"],-1/3)
        self.assertAlmostEqual(comparison["average"]["order"],0)

    def test_held_scale_uses_training_predictions(self):
        tr=self.blocks["addtrain"]
        test=self.blocks["panela"]
        for src,dst in data.DIRECTIONS.values():
            source,dest=data.FAMILY[src],data.FAMILY[dst]
            for column in [0,1]:
                def fake(t):
                    value=t.y.copy()
                    if column==0:
                        value[:,:,0]=1.2*t.y[:,:,0]+3
                    else:
                        value[:,:,0]=50*(t.cues[:,:,1]/t.cues[:,:,0]-1)
                    return value
                out=fake(tr)
                coeff=fit.scale_coefficients(tr,source,out)
                loss=fit.scale_errors(coeff,test.cues,test.design,dest,fake(test))
                self.assertLess(loss[:,column].max(),1e-20)
                self.assertGreater(loss[:,1-column].mean(),.1)
                out[tr.design[:,2]==96,:,0]=40
                other=fit.scale_coefficients(tr,source,out)
                self.assertEqual(other["96"],coeff["96"])
                self.assertNotEqual(other["120"],coeff["120"])

    def test_freeze_before_access(self):
        toy=fixture()
        values,params,raw=fit.f.fit_one(toy,"image_mean",6,fit.f.bank())
        current={d:params[d+"_lambda_level"][0] for d in data.DIRECTIONS}
        baselines=diag.cue_models(toy)[0]
        scales={d:dict(scale=diag.scale_check(toy,d,raw[d+"_raw_train"][:,:,:,0],
                                      raw[d+"_raw_levels"][:,0,:,:,0])[0]) for d in data.DIRECTIONS}
        rows=sum(t.rows for t in self.blocks.values())
        archive=SimpleNamespace(run="simulation",meta=dict(rows=rows),pre=dict(config=dict(roster=p.ROSTER)))
        log=[]
        def subset(capture,block):
            self.assertIs(capture,archive)
            log.append(block)
            return self.blocks[block]
        with TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp)
            pilot=root/"pilot180"
            orig=root/"fit_v1"
            site=orig/data.SITE
            for file in ["run","summary","smoke","index"]:
                atomic_json(pilot/"captures"/(file+".json"),dict(synthetic=True))
            atomic_json(pilot/"preflight.json",dict(fixture=True))
            atomic_json(orig/"results.json",dict(id="main",candidates={data.SITE:values}))
            atomic_json(orig/"diagnostics.json",dict(fit="main",cue_baselines=numeric(baselines),
                                                    sites={data.SITE:numeric(scales)}))
            atomic_npz(site/"fit.npz",**params)
            atomic_npz(site/"dev.npz",**raw)
            stack.enter_context(patch.dict(data.PRIORS,current))
            stack.enter_context(patch.object(fit,"BASE",root))
            for obj in [data,fit,panel]:
                stack.enter_context(patch.object(obj,"PILOT",pilot))
            stack.enter_context(patch.object(data,"CAPTURE",pilot/"captures"))
            stack.enter_context(patch.object(data.old,"Archive",return_value=toy))
            stack.enter_context(patch.object(data,"inputs",return_value=archive))
            stack.enter_context(patch.object(data,"scripts",return_value={"fixture.py":"fixture"}))
            stack.enter_context(patch.object(data,"subset",side_effect=subset))
            fit.run("s")
            self.assertEqual(log,["addtrain"])
            frozen=pilot/"freeze_s"
            marker=file_hash(frozen/"complete.json")
            with self.assertRaises(ValueError):
                panel.run("s","0"*64,"bad")
            (pilot/"freeze_s.code").write_text("0\n")
            with patch.object(data,"scripts",return_value={"fixture.py":"changed"}):
                with self.assertRaises(ValueError):
                    panel.run("s",marker,"bad")
            self.assertEqual(log,["addtrain"])
            self.assertFalse((pilot/"panel_bad").exists())
            panel.run("s",marker,"t")
            self.assertEqual(log,["addtrain","panela","panelb"])
            summary=read_json(pilot/"panel_t/panel.json")
            self.assertEqual(summary["freeze"],marker)
            self.assertEqual(summary["ids"],self.blocks["panela"].ids+self.blocks["panelb"].ids)
            record=read_json(frozen/"parameters.json")
            self.assertEqual(record["panels_scored"],0)
            with np.load(frozen/"weights.npz") as w,np.load(pilot/"panel_t/panel.npz") as scores:
                for d in data.DIRECTIONS:
                    np.testing.assert_array_equal(w["n60_"+d+"_weight"],params[d+"_w"][0])
                    table=summary["results"][d]
                    for n in fit.CHOICES:
                        key=n+"_"+d
                        z=scores[key+"_raw"]
                        self.assertEqual(z.shape,(3,120,7,3))
                        self.assertEqual(w[key+"_null"].shape,(200,6))
                        b=self.blocks["panelb"]
                        expected=b.x@w[key+"_weight"]+w[key+"_offset"]
                        np.testing.assert_allclose(z[:,60:],expected,atol=1.e-10)
                        losses=scores[key+"_scale_mse"]
                        self.assertEqual(losses.shape,(120,2))
                        np.testing.assert_allclose(table["panelb"][n]["probe_scale"]["overall"][:2],
                                                   losses[60:].mean(0))
                        self.assertEqual(record["settings"][n][d]["floors"]["order"],.5)
                        for k in ("endpoint","change","order"):
                            left,right=[table[block][n]["margin"][k] for block in ["panela","panelb"]]
                            self.assertAlmostEqual(.5*(left+right),table["combined"][n]["margin"][k])
                            self.assertAlmostEqual(table["combined"]["paired"]["average"][k],
                                table["combined"]["n120"]["margin"][k]-table["combined"]["n60"]["margin"][k])
            with zipfile.ZipFile(pilot/"q4_p1_extension_20261217_t.zip") as z:
                hashes=json.loads(z.read("hashes.json"))
                self.assertEqual(len(hashes),10)
                self.assertEqual(hashes["complete.json"],marker)
                for name,sha in hashes.items():
                    self.assertEqual(data.q.sha(z.read(name)),sha)
            with self.assertRaises(FileExistsError):
                panel.run("s",marker,"t")
            self.assertEqual(log,["addtrain","panela","panelb"])

if __name__=="__main__":
    unittest.main(verbosity=2)
