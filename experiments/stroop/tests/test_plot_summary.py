"""Exercise the three figures with complete, partial and missing inputs."""

import warnings

import numpy as np
from PIL import Image

from experiments.stroop import plot_summary as plot
from experiments.visual_binding.common import atomic_json


def cell(value):
    return dict(estimate=value, ci95=[value - .03, value + .03])


def behavior(splits):
    return {f"{split}/T{t}": dict(n_conflict=15, accuracy={"ink/incongruent": cell(.4 + .55*t)},
                                  interference=cell(-1.2 + t), interference_normalized=cell(-1.3 + t))
            for split in splits for t in (0, 1)}


def test_render(tmp_path):
    p, r, g = [tmp_path / f"{name}.json" for name in ("circuit", "replication", "geometry")]
    out = tmp_path / "figures"
    splits = ["test_iid", "test_font"]
    selection = dict(layers=list(range(15, 28)), n_errors=55,
                     dla=dict(total=np.random.default_rng(7).normal(size=(13, 28)).tolist()),
                     word_heads={"4": [], "8": [], "16": []})
    effects, causal, cells = {}, {}, {}
    geometry = {"runs": {k: {"A": []} for k in ("p2b", "p2c", "w", "t")}}
    for j, split in enumerate(splits):
        for i, mode in enumerate(("rescue/q_vis", "rescue/vis_ov", "rescue/text_ov",
                                  "rescue/all_attn", "v_vis", "v_vis_last", "k_vis", "k_vis_last")):
            effects[f"{split}/incongruent/{mode}"] = dict(delta_margin=cell(.2*i - .1*j))
        for k in (4, 8, 16):
            for i, name in enumerate(["word", *(f"random{i}" for i in range(5))]):
                for condition in ("neutral", "incongruent"):
                    value = (k/32 if not i else .03*i) + .01*j
                    effects[f"{split}/{condition}/zero/{name}_{k}/total"] = dict(
                        rescue=cell(value), delta_margin=cell(.02*j if condition == "neutral" else value*2))
        for s in range(3):
            projections = {}
            for i, kind in enumerate(["word", "ink", *(f"random{i}" for i in range(5)),
                                      *(f"random_ink{i}" for i in range(5))]):
                value = .3/(i+1) + s*.02 + j*.01
                projections[f"site_{kind}_8"] = dict(cosine=cell(value), fractional_projection=cell(value**2))
            cells[f"{split}/s{s}"] = dict(projections=projections)
            for i, mode in enumerate(("word_intrusion", "random_sae")):
                causal[f"{split}/incongruent/{mode}/s{s}"] = dict(delta_margin=cell(.3-.25*i+.05*s))
            for name, group in geometry["runs"].items():
                for t in range(2):
                    value = {"p2b": .86, "p2c": .9, "w": .94, "t": .82}[name] + .01*s + .005*t
                    group["A"].append(dict(split=split, seed=s, template=t, word_type="neutral",
                                           comparison="sae4_pca1", primary=dict(ordered=dict(cos_pca=value))))
    bridge = dict(k=8, site=24, site_bounded=True, cells=cells, causal=causal)
    atomic_json(p, dict(selection=selection, effects=effects, behavior=behavior(splits), bridge=bridge))
    atomic_json(r, {"qwen25": dict(behavior=behavior(splits)),
                    "ood-transfer": dict(behavior=behavior(["ood_clean", "ood_stylized"]))})
    atomic_json(g, geometry)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        names = plot.render(out, p, r, g)
        fig = plot._bridge(dict(bridge=bridge), geometry)
        assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == [
            "TopK", "Matryoshka\n0.8", "Matryoshka\nW", "TopK\n500 steps"]
        assert len(fig.axes[1].collections) == 8
        plot.plt.close(fig)
        fig = plot._circuit(dict(effects=effects))
        assert [t.get_text() for t in fig.axes[0].get_xticklabels()][-4:] == [
            "V\npost", "V\nlast", "K\npost", "K\nlast"]
        plot.plt.close(fig)
    assert names == ["fig1_behavior_crossmodel", "fig2_attention_circuit", "fig3_sae_head_bridge"]
    for name in names:
        pdf = (out / f"{name}.pdf").read_bytes()
        assert pdf.startswith(b"%PDF") and len(pdf) > 5000
        with Image.open(out / f"{name}.png") as img:
            assert round(img.info["dpi"][0]) == 300 and min(img.size) > 800
            assert np.array(img.convert("L")).std() > 5
    assert plot.render(tmp_path / "empty", tmp_path / "absent.json") == []
    assert plot.render(tmp_path / "partial", geometry=g) == names[-1:]


def test_legacy_bridge_projections():
    projections = {key: dict(cosine=cell(.3), fractional_projection=cell(.09))
                   for key in ("word_4", "ink_4", "random0_4", "random_ink0_4")}
    fig, ax = plot.plt.subplots()
    plot._projections(ax, dict(k=4, cells={"test_iid/s0": dict(projections=projections)}))
    assert len(ax.collections) == 8
    plot.plt.close(fig)
