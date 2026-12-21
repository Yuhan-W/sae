"""Offline unit and end-to-end tests for Phase 6 Bundle 1 (C1 + C2 + B2)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import (
    Idefics3Config, Idefics3ForConditionalGeneration,
    Qwen2VLConfig, Qwen2VLForConditionalGeneration,
    Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration,
)

from experiments.stroop import attention_hooks as hooks, circuit as c, counterfactual as cf
from experiments.stroop import path_data as data, phase6_bundle1 as p6, phase6_conditions as grid
from experiments.stroop import phase6_summary as p6s, plot_phase6
from experiments.stroop.behavior import surface_forms
from experiments.visual_binding.common import atomic_json, digest
from experiments.visual_binding.model import Backend


def test_real_frozen_digests_and_partitions():
    """Authenticate real archived Phase 3/4/5 JSON digests, nested L19-27 rankings and B2 partitions."""
    for model in ("qwen2", "qwen25"):
        sets, meta = grid.qwen_frozen_sets(model, verify_digests=True)
        assert len(sets["word_8"]) == 8
        assert len(sets["word_16"]) == 16
        assert len(sets["word_32"]) == 32
        assert len(sets["all_19_27"]) == 9 * 28
        assert sets["word_16"][:8] == sets["word_8"]
        assert sets["word_32"][:16] == sets["word_16"]
        # Every late head and every random control lies strictly inside L19-L27.
        for k in (8, 16, 32):
            for l, _ in sets[f"word_{k}"]:
                assert 19 <= l <= 27
            for i in range(5):
                for l, _ in sets[f"word_random{i}_{k}"]:
                    assert 19 <= l <= 27
        # Every word_8 head and clamp random control lies strictly downstream of L19-L21.
        for l, _ in sets["word_8"]:
            assert l >= 22
        for i in range(5):
            for l, _ in sets[f"word_random{i}_8"]:
                assert l >= 22
        # B2 partition: shared_6 + spec_2 == full_8.
        s6 = set(map(tuple, sets["shared_6"]))
        sp2 = set(map(tuple, sets["spec_2"]))
        osp2 = set(map(tuple, sets["other_spec_2"]))
        f8 = set(map(tuple, sets["full_8"]))
        assert len(s6) == 6 and len(sp2) == 2 and len(osp2) == 2 and len(f8) == 8
        assert s6 | sp2 == f8 and not (s6 & sp2)
        assert not (sp2 & osp2)
        if model == "qwen2":
            assert meta["qwen2_suppress8_overlap_shared6"] == 3
            assert meta["qwen2_suppress8_overlap_t1full8"] == 4
    id_sets, id_meta = grid.idefics_frozen_sets(verify_digests=True)
    assert len(id_sets["word_8"]) == 8
    assert len(id_meta["layers"]) == 16


def test_suffix_width_and_clamp_overwrite_guard():
    """Verify exact token-ID suffix_width cap and programmatic clamp-overwrite guard."""
    torch.manual_seed(7)
    cfg = Qwen2VLConfig(
        vision_config=dict(depth=1, num_heads=4, hidden_size=64, intermediate_size=96,
                           embed_dim=64, out_hidden_size=64, fullatt_block_indexes=[0]),
        image_token_id=3, video_token_id=4, vision_start_token_id=5, vision_end_token_id=6,
        attn_implementation="sdpa",
        text_config=dict(hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=80,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]}),
    )
    backend = Backend(Qwen2VLForConditionalGeneration(cfg).eval(), SimpleNamespace(tokenizer=None))
    # Receiver post-image tokens: [10, 11, 12, 13]; Donor post-image tokens: [20, 21, 22, 12, 13] -> shared suffix = 2.
    rec_x = dict(input_ids=torch.tensor([[5, 3, 3, 6, 10, 11, 12, 13]]),
                 attention_mask=torch.ones((1, 8), dtype=torch.long))
    don_x = dict(input_ids=torch.tensor([[5, 3, 3, 6, 20, 21, 22, 12, 13]]),
                 attention_mask=torch.ones((1, 9), dtype=torch.long))
    info = grid.shared_suffix_width(backend, rec_x, don_x)
    assert info["width"] == 2 and info["shared_ids"] == [12, 13]

    with hooks.attention_session(backend, [0, 1], None, capture=True, capture_post=True) as tr_rec:
        backend.forward(rec_x)
    with hooks.attention_session(backend, [0, 1], None, capture=True, capture_post=True) as tr_don:
        backend.forward(don_x)

    # Visual raw K, rotated K, and V are bitwise identical because visual tokens precede text!
    inv = p6._visual_invariance(backend, rec_x, don_x, tr_rec, tr_don, [0, 1])
    assert inv["identical_visual_span"] and inv["identical_prefix_ids"]
    for f in ("k_vis_raw", "k_vis", "v_vis"):
        assert inv[f]["max_abs"] == 0.0 and inv[f]["exact_eq_frac"] == 1.0

    # suffix_width=2 writes ONLY the last 2 tokens and preserves earlier post-image tokens [6, 10, 11].
    seen = []
    attn1 = hooks.decoder(backend).layers[1].self_attn
    ed = hooks.Intervention("all_attn", tr_don[1], scope="post", suffix_width=2)
    with hooks.attention_session(backend, [1], None, interventions={1: ed}):
        h = attn1.o_proj.register_forward_pre_hook(lambda m, a: seen.append(a[0].clone()))
        try:
            backend.forward(rec_x)
        finally:
            h.remove()
    native_post = tr_rec[1]["native_post"][0]  # (5, 4, 16) for tokens [6, 10, 11, 12, 13]
    edited_post = seen[0][0, 3:].view(5, 4, 16)
    torch.testing.assert_close(edited_post[:3], native_post[:3], rtol=0, atol=1e-5)
    torch.testing.assert_close(edited_post[3:], tr_don[1]["native_post"][0, -2:], rtol=0, atol=1e-5)

    # Overlapping post all_attn + live clamp on the same layer/head MUST raise ValueError.
    pair_x = dict(input_ids=rec_x["input_ids"].repeat(2, 1), attention_mask=rec_x["attention_mask"].repeat(2, 1))
    bad_edits = [
        hooks.Intervention("all_attn", tr_don[1], heads=[0], row=1, scope="post", suffix_width=2),
        hooks.Intervention("vis_ov", tr_rec[1], heads=[0], row=1, scope="last", reference_row=0),
    ]
    with pytest.raises(ValueError, match="Overlapping post all_attn and live clamp"):
        with hooks.attention_session(backend, [1], None, interventions={1: bad_edits}):
            backend.forward(pair_x)


def test_target_margin_and_iut_holm_math():
    score = {"log_probs": {"red": -0.2, "blue": -1.5, "green": -3.0}}
    assert pytest.approx(p6s.target_margin(score, "red")) == 1.3
    assert pytest.approx(p6s.target_margin(score, "blue")) == -1.3
    assert pytest.approx(p6s.pair_margin(score, "red", "blue")) == 1.3

    # Verify IUT takes max(p_qwen2, p_qwen25) and requires both positive signs and gates.
    fake_models = {}
    for m, p_h1, est_h1, p_h2 in (("qwen2", 0.001, 1.2, 0.002), ("qwen25", 0.004, 0.8, 0.03)):
        t_ok = lambda p, e: dict(estimate=e, ci95=[e - 0.1, e + 0.1], n=48, p=p, wilcoxon_p=p, left=e, right=0.0)
        fake_models[m] = dict(
            C1=dict(
                natural=dict(defense_gain_G=dict(estimate=2.0)),
                conditions={
                    "C1/rollback/last/word_8/vis_ov": dict(vs_rnd5=t_ok(p_h1, est_h1)),
                    "C1/forward/last/word_8/vis_ov": dict(vs_rnd5=t_ok(p_h2, 0.5)),
                },
                clamping={"forward/last/19-21": dict(rnd_minus_clamp=t_ok(0.01, 0.4), unclamped=dict(estimate=1.0))},
            ),
            C2=dict(derived={"D1/U_hard/post_minus_last_k252": t_ok(0.0005, 2.5)}),
            B2=dict(partitions={"neutral/P_def": dict(shared_6_vs_rnd=t_ok(0.02, 0.6))}),
        )
    prim = p6s._iut_holm(fake_models)
    assert pytest.approx(prim["H1"]["p_iut"]) == 0.004
    assert pytest.approx(prim["H2"]["p_iut"]) == 0.03
    assert prim["H4"]["holm_p"] == pytest.approx(0.0005 * 5)
    assert prim["H1"]["pass"] and prim["H4"]["pass"]
    # H5 has p=0.02 -> Holm step 4 gives 0.02*2=0.04; step-down monotonicity sets H2 (0.03*1) to max(0.04, 0.03)=0.04.
    assert prim["H2"]["holm_p"] == pytest.approx(0.04) and prim["H2"]["pass"]


@torch.inference_mode()
def test_end_to_end_tiny_qwen_and_idefics_pipeline(tmp_path, monkeypatch):
    """End-to-end smoke of C1 + C2 + B2 runner, summary, CSV/gz export, and plot_phase6."""
    colors = data.COLORS[data.OOD]
    forms = [s for w in colors for s in surface_forms(w)]
    forms_id = [s for w in colors for s in surface_forms(w, leading_space=True)]

    class Tok:
        def __init__(self, f_list):
            self.pad_token_id = 0
            self.f_list = f_list

        def encode(self, text, add_special_tokens=False):
            return [30 + self.f_list.index(text)]

    def make_qwen(new=False):
        torch.manual_seed(42 if not new else 43)
        cls_cfg, cls_m = ((Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration) if new
                          else (Qwen2VLConfig, Qwen2VLForConditionalGeneration))
        cfg = cls_cfg(
            vision_config=dict(depth=1, num_heads=4, hidden_size=32, intermediate_size=48,
                               embed_dim=32, out_hidden_size=32, fullatt_block_indexes=[0]),
            image_token_id=3, video_token_id=4, vision_start_token_id=5, vision_end_token_id=6,
            attn_implementation="sdpa",
            text_config=dict(hidden_size=32, intermediate_size=48, num_hidden_layers=4,
                             num_attention_heads=4, num_key_value_heads=2, vocab_size=80,
                             rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]}),
        )
        b = Backend(cls_m(cfg).eval(), SimpleNamespace(tokenizer=Tok(forms)))
        b.stroop_spec = dict(model=hooks.QWEN25_MODEL if new else hooks.QWEN2_MODEL,
                             revision=hooks.QWEN25_REVISION if new else hooks.QWEN2_REVISION,
                             dtype="float32", attention="sdpa")

        def prepare(image, questions):
            q, = questions
            pix = int(image.getpixel((0, 0))[0]) % 3
            # Distinct question tokens with shared terminal suffix [18, 19].
            qmap = {
                grid.PROMPTS["U_hard"]: [10, 11, 18, 19],
                grid.PROMPTS["P_def"]: [12, 13, 14, 15, 18, 19],
                grid.PROMPTS["P_len"]: [16, 17, 14, 15, 18, 19],
                grid.PROMPTS["T0"]: [20, 21, 18, 19],
                grid.PROMPTS["T1"]: [22, 23, 24, 18, 19],
            }
            ids = torch.tensor([[5, 3, 3, 3, 3, 6] + [7 + pix] + qmap[q]], dtype=torch.long)
            return dict(input_ids=ids, attention_mask=torch.ones_like(ids))

        b.prepare = prepare
        return b

    def make_idefics():
        torch.manual_seed(44)
        cfg = Idefics3Config(
            image_token_id=3,
            vision_config=dict(hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                               num_attention_heads=4, image_size=32, patch_size=16),
            text_config=dict(hidden_size=32, intermediate_size=48, num_hidden_layers=4,
                             num_attention_heads=4, num_key_value_heads=2, vocab_size=80,
                             attn_implementation="sdpa"),
            scale_factor=2,
        )
        m_id = Idefics3ForConditionalGeneration(cfg).eval()
        proc = SimpleNamespace(tokenizer=Tok(forms_id), image_seq_len=4)
        b = hooks.Idefics3Backend(m_id, proc, image_splitting=False)
        b.stroop_spec = dict(model=hooks.IDEFICS3_MODEL, revision=hooks.IDEFICS3_REVISION,
                             dtype="float32", attention="sdpa", image_splitting=False)

        def prepare(image, questions):
            q, = questions
            pix = int(image.getpixel((0, 0))[0]) % 3
            qmap = {
                grid.PROMPTS["U_hard"]: [10, 11, 18, 19],
                grid.PROMPTS["P_def"]: [12, 13, 14, 15, 18, 19],
                grid.PROMPTS["P_len"]: [16, 17, 14, 15, 18, 19],
            }
            ids = torch.tensor([[5, 3, 3, 3, 3, 6] + [7 + pix] + qmap[q]], dtype=torch.long)
            return dict(input_ids=ids, attention_mask=torch.ones_like(ids))

        b.prepare = prepare
        return b

    # Create tiny synthetic 2-group held-out dataset directory.
    ds_dir = tmp_path / "data" / data.PHASE5_DATA[data.OOD].name
    (ds_dir / "images").mkdir(parents=True)
    (ds_dir / "masks").mkdir(parents=True)
    groups = []
    for gi in range(2):
        variants = {}
        for vi, role in enumerate((cf.REC, cf.ALIGNED, cf.DON)):
            img_p = f"images/g{gi}_{role}.png"
            msk_p = f"masks/g{gi}_{role}.png"
            Image.new("RGB", (32, 32), (10 * gi + vi, 20, 30)).save(ds_dir / img_p)
            Image.new("L", (32, 32), 255).save(ds_dir / msk_p)
            variants[role] = dict(image=img_p, mask=msk_p)
        groups.append(dict(group_id=f"ood_unseen-{gi:04d}", split=data.OOD,
                           A=colors[gi], B=colors[gi + 1], C=colors[gi + 2], N="table", variants=variants))
    manifest = dict(dataset_id="fake_ood_id", config=dict(design=data.OOD, candidates=dict(word=list(colors), ink=list(colors))),
                    groups=groups)
    atomic_json(ds_dir / "manifest.json", manifest)

    # Tiny 4-layer head sets: midlayer = (0, 1), late word_8 (size 2) = (2, 3) -> strictly disjoint!
    def fake_qwen_sets(model, *_a, **_kw):
        sets = dict(
            word_8=[[2, 0], [3, 1]], word_16=[[2, 0], [3, 1], [2, 1]], word_32=[[2, 0], [3, 1], [2, 1], [3, 0]],
            all_19_27=[[l, h] for l in (0, 1, 2, 3) for h in range(4)],
            full_8=[[0, 0], [1, 1]], shared_6=[[0, 0]], spec_2=[[1, 1]], other_spec_2=[[0, 1]],
            hist_suppress_8=[[0, 0], [0, 1]],
        )
        for i in range(5):
            sets[f"word_random{i}_8"] = [[2, (i + 1) % 4], [3, (i + 2) % 4]]
            sets[f"word_random{i}_16"] = [[2, 0], [3, 1], [2, (i + 1) % 4]]
            sets[f"word_random{i}_32"] = [[2, 0], [3, 1], [2, 1], [3, i % 4]]
            sets[f"full_random{i}_8"] = [[0, (i + 1) % 4], [1, (i + 2) % 4]]
            sets[f"shared_random{i}_6"] = [[0, (i + 1) % 4]]
            sets[f"spec_random{i}_2"] = [[1, (i + 2) % 4]]
            sets[f"other_spec_random{i}_2"] = [[0, (i + 2) % 4]]
        return sets, dict(fake=True)

    def fake_idefics_sets(*_a, **_kw):
        sets = {"word_8": [[2, 0], [3, 1]]}
        for i in range(5):
            sets[f"word_random{i}_8"] = [[2, (i + 1) % 4], [3, (i + 2) % 4]]
        return sets, dict(fake=True, layers=[0, 1, 2, 3], n_heads=4)

    monkeypatch.setattr(p6, "_load_heldout", lambda *_a, **_kw: (ds_dir, manifest, groups))
    monkeypatch.setattr(grid, "qwen_frozen_sets", fake_qwen_sets)
    monkeypatch.setattr(grid, "idefics_frozen_sets", fake_idefics_sets)
    monkeypatch.setattr(grid, "LATE_LAYERS", (0, 1, 2, 3))
    monkeypatch.setattr(grid, "IDEFICS_LAYERS", (0, 1, 2, 3))
    # Map '19-21' window string in compile_plan to layers 0-1 for tiny 4-layer model.
    orig_compile = grid.compile_plan
    def tiny_compile(cell, sets, donors):
        patched = dict(cell, edits=[dict(e, heads="0-1" if e["heads"] == "19-21" else e["heads"]) for e in cell["edits"]])
        return orig_compile(patched, sets, donors)
    monkeypatch.setattr(grid, "compile_plan", tiny_compile)

    out_dir = tmp_path / "out"
    # Run idefics3 first and verify summarize/plot succeed when Qwen jobs haven't finished yet!
    p6.run_model("idefics3", tmp_path / "data", out_dir, make_idefics(), max_groups=2, batch_size=4, verify_digests=False)
    partial = p6s.summarize(out_dir, n_boot=20)
    assert not partial["complete_qwen"] and "idefics3" in partial["models"]
    plot_phase6.plot(out_dir / "summary.json", out_dir / "figures_partial")
    for m, is_new in (("qwen2", False), ("qwen25", True)):
        p6.run_model(m, tmp_path / "data", out_dir, make_qwen(is_new), max_groups=2, batch_size=4, verify_digests=False)
    summary = p6s.summarize(out_dir, n_boot=50)
    assert summary["complete_qwen"] and summary["complete_all"]
    assert set(summary["primary_holm"]) == {"H1", "H2", "H3", "H4", "H5"}
    # Check C1.0 visual invariance and clamp-only exact zero across all 3 models!
    for m in ("qwen2", "qwen25", "idefics3"):
        inv = summary["models"][m]["C1"]["natural"]["invariance"]["P_def_vs_U_hard"]
        assert inv["v_vis"]["max_abs"] < 1e-6 and inv["k_vis"]["max_abs"] < 1e-6
        assert abs(summary["models"][m]["C1"]["conditions"]["C1/rollback/last/word_8/vis_v_fixed_w"]["raw"]["estimate"]) < 1e-4
        assert abs(summary["models"][m]["C1"]["conditions"]["C1/rollback/last/word_8/v_vis"]["raw"]["estimate"]) < 1e-4
    for m in ("qwen2", "qwen25"):
        assert abs(summary["models"][m]["C1"]["conditions"]["C1/forward/last/clamp_only_word_8"]["raw"]["estimate"]) < 1e-4
    # Verify plotting succeeds cleanly with all 3 models.
    plot_phase6.plot(out_dir / "summary.json", out_dir / "figures")
    assert (out_dir / "figures/fig8_phase6_bundle1.pdf").exists()
    assert (out_dir / "headline_metrics.csv").exists()
    assert (out_dir / "per_trial.json.gz").exists()


@pytest.mark.parametrize("filename", ("phase6_common.sh", "phase6a_qwen2.sbatch",
                                      "phase6b_qwen25.sbatch", "phase6c_idefics3.sbatch"))
def test_phase6_burst_scripts(filename):
    import shutil, subprocess
    script = Path(p6.__file__).parent / filename
    raw = script.read_bytes()
    assert b"\r" not in raw
    txt = raw.decode("utf-8")
    assert "#SBATCH --export=NIL" in txt and "flock -x" in txt
    bash = shutil.which("bash")
    if bash and "system32" not in bash.lower():
        subprocess.run([bash, "-n", script.as_posix()], check=True)

