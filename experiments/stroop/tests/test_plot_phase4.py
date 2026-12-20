"""Synthetic layout, data routing and export checks for Figure 5."""

import warnings

from matplotlib import font_manager
import numpy as np
from PIL import Image
import pytest

from experiments.stroop import path_conditions, plot_phase4 as plot
from experiments.visual_binding.common import atomic_json


def example():
    """Deterministic plotting fixture only. No experimental values are inferred."""
    rng = np.random.default_rng(42)
    models = {}
    for j, model in enumerate(plot.MODELS):
        effects = {}
        for key, c in path_conditions.conditions(model).items():
            if "random" in key:
                continue

            def point(value, size=.65):
                return dict(estimate=value, ci95=[value - size, value + size], denominator=12 + j)

            effects[key] = {}
            for cohort, count in (("all", 48), ("donor_C_error", 15 - j), ("t0_B_t1_A", 14)):
                rate = rng.uniform(.15, .8)
                effects[key][cohort] = dict(
                    n=count, rescue=point(rate, .12), dB=point(rng.normal()),
                    c_top1=point(rate, .12), delta_margin_ca=point(rate * 10 - .5),
                    delta_margin_iw=point(rng.normal()), delta_word8_dla=point(rng.normal()),
                    random_mean=dict(c_top1=point(.09, .07), delta_margin_ca=point(.1)))
        models[model] = dict(n_groups=48, effects=effects)
    return dict(models=models)


def test_paths_and_outputs(tmp_path):
    summary = example()
    path = tmp_path / "summary.json"
    atomic_json(path, summary)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plot.main(["--summary", str(path), "--output", str(tmp_path)])
    pdf = (tmp_path / (plot.NAME + ".pdf")).read_bytes()
    assert pdf.startswith(b"%PDF") and b"DejaVuSans" in pdf
    with Image.open(tmp_path / (plot.NAME + ".png")) as image:
        assert round(image.info["dpi"][0]) == 300 and min(image.size) > 3500
        assert np.asarray(image.convert("L")).std() > 5
    with plot.plt.rc_context(plot.theme.THEME):
        fig = plot.figure(summary)
        try:
            fig.canvas.draw()
            assert len(fig.axes) == 16
            assert font_manager.findfont(fig.axes[0].title.get_fontproperties()).endswith("DejaVuSans-Bold.ttf")
            for ax in fig.axes:
                labels = [t.get_window_extent() for t in ax.get_xticklabels() if t.get_visible()]
                assert all(not a.overlaps(b) for a, b in zip(labels, labels[1:]))
            boxes = [text.get_window_extent() for text in fig.texts]
            assert not any(a.overlaps(fig.legends[0].get_window_extent()) for a in boxes)
            points = [line.get_ydata()[0] for line in fig.axes[6].lines if line.get_marker() == "o"]
            stats = summary["models"]["qwen2"]["effects"]["D1/T0/word_8/vis_ov"]["donor_C_error"]
            assert points[0] == stats["random_mean"]["c_top1"]["estimate"]
            assert points[1] == stats["c_top1"]["estimate"]
            actual = [line.get_ydata()[0] for line in fig.axes[-1].lines if line.get_marker() == "^"]
            assert actual == [summary["models"]["idefics3"]["effects"][f"H3/T0/{window}/k_vis"]
                              ["all"]["dB"]["estimate"] for window in path_conditions.IDEFICS_WINDOWS]
        finally:
            plot.plt.close(fig)


@pytest.mark.parametrize("key", plot.MODELS)
def test_partial_and_empty_cohort(key):
    model = example()["models"][key]
    for values in model["effects"].values():
        values["donor_C_error"] = dict(n=0, c_top1=dict(estimate=None))
        values["all"]["rescue"] = dict(estimate=None, denominator=0)
    fig = plot.figure(dict(models={key: model}))
    try:
        fig.canvas.draw()
        assert "No eligible scenes" in [t.get_text() for t in fig.axes[6].texts]
        assert "No baseline B errors" in [t.get_text() for t in fig.axes[12].texts]
    finally:
        plot.plt.close(fig)
