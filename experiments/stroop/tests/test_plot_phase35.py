"""Check the Phase 3.5 panels and exports with one or two model summaries."""

import warnings

from matplotlib import font_manager
import numpy as np
from PIL import Image
import pytest

from experiments.stroop import counterfactual as cf, plot_phase35 as plot
from experiments.visual_binding.common import atomic_json


def example_models():
    """Synthetic estimates for layout tests only."""
    rng = np.random.default_rng(35)
    models = {}
    for i, model in enumerate(plot.MODELS):
        effects = {}
        for name, cell in cf.conditions().items():
            def estimate(value, error=.4):
                return dict(estimate=value, ci95=[value - error, value + error])

            if name.startswith("H"):
                sign = -1 if i else 1
                effects[name] = dict(delta_logp_ink=estimate(sign * rng.normal(1, 1)),
                                     delta_logp_word=estimate(-sign * rng.normal(1, 1)))
            else:
                strength = .07 if cell["heads"].startswith("random") else .96
                rate = float(strength * rng.random())
                data = dict(delta_accuracy=estimate(rate - .32), delta_margin=estimate(9 * rate - 2))
                for _, _, key, _, metric, _, _ in plot.DIRECTIONS:
                    data[key] = estimate(rate, min(rate, 1 - rate, .12))
                    data[metric] = estimate(8 * rate - .25)
                effects[name] = data
        models[model] = dict(effects=effects, n_groups=36)
    return models


def test_fig4_export_and_scopes(tmp_path):
    models = example_models()
    path = tmp_path / "summary.json"
    atomic_json(path, dict(models=models))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plot.main(["--summary", str(path), "--output", str(tmp_path)])
    pdf = (tmp_path / (plot.NAME + ".pdf")).read_bytes()
    assert pdf.startswith(b"%PDF") and b"DejaVuSans" in pdf
    with Image.open(tmp_path / (plot.NAME + ".png")) as image:
        assert round(image.info["dpi"][0]) == 300
        assert min(image.size) > 3000 and np.asarray(image.convert("L")).std() > 5
    with plot.plt.rc_context(plot.theme.THEME):
        fig = plot.figure(dict(models=models))
        try:
            fig.canvas.draw()
            assert len(fig.axes) == 12
            assert font_manager.findfont(fig.axes[0].title.get_fontproperties()).endswith("DejaVuSans-Bold.ttf")
            assert sum(t.get_text() == "—" for t in fig.axes[6].texts) == 12
            for index, (model, mode) in enumerate((("qwen2", "v_vis"), ("qwen2", "k_vis"),
                                                   ("qwen25", "v_vis"), ("qwen25", "k_vis"))):
                ax = fig.axes[8 + index]
                actual = [line.get_xdata()[0] for line in ax.lines if line.get_marker() in ("o", "D")]
                expected = [models[model]["effects"][f"{prefix}/{mode}"][metric]["estimate"]
                            for prefix, _ in plot.SWAPS for metric, *_ in plot.READOUTS]
                assert actual == expected and len(actual) == 24
        finally:
            plot.plt.close(fig)


@pytest.mark.parametrize("key", ["qwen2", "qwen25"])
def test_single_model_and_no_eligible_errors(key):
    model = example_models()[key]
    for name, stats in model["effects"].items():
        if name.startswith("D3/"):
            stats["rescue"] = dict(estimate=None, ci95=[None, None])
    fig = plot.figure(dict(models={key: model}))
    try:
        fig.canvas.draw()
        assert len(fig.axes) == 9
        assert "No eligible baseline trials" in [t.get_text() for t in fig.axes[4].texts]
        assert plot.MODELS[key][0] in fig.axes[-1].get_title()
    finally:
        plot.plt.close(fig)
