"""Verify warning-free raster and vector output from illustrative fixture data."""

import hashlib
import json
import warnings

from PIL import Image
import pytest

from experiments.affordance_v2 import plot_litmus as p


def example_summary(count):
    names = list(p.LABELS)[:count]
    models = {}
    for i, name in enumerate(names):
        metrics = {p.DUAL: {}, p.SINGLE: {}, p.CONTROL: {}}
        for j, (task, key, *_rest) in enumerate(p.CONDITIONS + p.DISCRIMINATION + p.SLOPES + p.DIAGNOSTICS):
            if "slope" in key:
                point, half = (i - 1) * 0.03 + (j - 5) * 0.02, 0.011
            else:
                point, half = 0.42 + i * 0.09 + j % 4 * 0.08, 0.075
            metrics[task][key] = dict(estimate=point, bootstrap_ci=[point - half, min(1, point + half)])
        models[name] = dict(metrics=metrics)
    return dict(models=models, model_order=names, decision=dict(n_groups=4, verdict="SMOKE"),
                bootstrap=dict(draws=1000))


@pytest.mark.parametrize("count", [1, 3, 4])
def test_png_pdf_and_receipts_without_warnings(tmp_path, count):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(example_summary(count)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p.main(["--summary", str(path), "--output", str(tmp_path)])
    pdf = tmp_path / "fig1_p0_litmus.pdf"
    png = tmp_path / "fig1_p0_litmus.png"
    assert pdf.stat().st_size > 10_000 and pdf.read_bytes().startswith(b"%PDF")
    assert png.stat().st_size > 30_000
    with Image.open(png) as im:
        assert im.width > 3000 and im.height > 1700
        assert im.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        assert im.convert("L").getextrema()[0] < 100
    lines = (tmp_path / "fig1_p0_litmus.sha256").read_text().splitlines()
    assert len(lines) == 2
    for line in lines:
        sha, name = line.split("  ")
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == sha
