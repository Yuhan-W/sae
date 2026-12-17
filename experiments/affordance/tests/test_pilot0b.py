"""Verify Phase 0b against the frozen train geometry and rasters."""

from collections import Counter
from hashlib import sha256

import numpy as np
from PIL import Image
import pytest

from experiments.affordance import behavior, dataset


def test_v1_pixels(v1_dir, v1_manifest):
    group = behavior._train_groups(v1_manifest)[0]
    # Independent decoded RGB digests from the historical v1 training capture.
    expected = {
        "reference": "876f9348eda8b102ac2618385aa97f5b7495586e7e84552cba06361f655cb264",
        "arc": "578fdb70df1dc945f4ce9600722fa6b9ddcbd78cfe568b4fc5a12a1f0f8862f4",
        "hybrid_short_out": "ff9d300213767451733adab29c5b32fc207ea4431174381e2714433a60cb25b3",
    }
    assert group["group_id"] == "train_c00_r0"
    for name, digest in expected.items():
        spec = group["images"][name]
        image, _ = dataset.render_image(spec)
        assert sha256(image.tobytes()).hexdigest() == digest
        with Image.open(v1_dir / spec["image"]) as archived:
            np.testing.assert_array_equal(np.asarray(image), np.asarray(archived))


def test_derived_train(v1_dir, tmp_path, v1_manifest):
    original = behavior._train_groups(v1_manifest)
    results = []
    for index in range(2):
        output = tmp_path / str(index)
        derived = dataset.derive_rendering(v1_dir, output, "S1", ["train"])
        assert derived == dataset.load_dataset(output)
        assert len(list((output / "images").glob("*.png"))) == 660
        assert (derived["config"]["button_radius"], derived["config"]["base_radius"]) == (12, 15)
        assert derived["split_hashes"]["train"] == dataset.digest(derived["groups"])
        for old, new in zip(original, derived["groups"], strict=True):
            assert dataset._frozen_group(old) == dataset._frozen_group(new)
        results.append((derived["config"]["variant_id"], derived["dataset_id"], derived["split_hashes"]))
    assert results[0] == results[1]


def test_derive_rejects_derived_source(tmp_path, v1_manifest):
    source = tmp_path / "source"
    source.mkdir()
    output = tmp_path / "output"
    payload = dict(v1_manifest, config=dict(v1_manifest["config"], rendering="S1"))
    del payload["dataset_id"]
    dataset.atomic_json(source / "manifest.json", dict(payload, dataset_id=dataset.digest(payload)))

    with pytest.raises(ValueError, match="derive_rendering requires the frozen v1 source"):
        dataset.derive_rendering(source, output, "S1", ["train"])
    assert not output.exists()


def test_train_prompts_and_order(v1_manifest):
    groups = behavior._train_groups(v1_manifest)
    assignment = behavior.order_schedule(groups)
    assert assignment == behavior.order_schedule(reversed(groups))
    counts = Counter()
    ranks = Counter()
    for group in groups:
        key = group["cell"], group["disagree"]
        a_order = assignment[group["group_id"]]
        assert a_order == behavior.ORDERS[(group["cell"] + ranks[key]) % 2]
        ranks[key] += 1
        rows = behavior.plan_rows(group, v1_manifest["config"], wording="P1", schedule="counterbalanced", a_order=a_order)
        assert len(rows) == 42
        for a, b in zip(rows[::2], rows[1::2]):
            assert a["order"] == a_order and b["order"] != a_order
        for r in rows:
            spec = group["images"][r["image_name"]]
            j, t = r["judgment"], r["template"]
            assert behavior.build_prompt("P0", j, t, "forward", spec) == (
                dataset.PROMPTS["preamble"] + " " + dataset.PROMPTS[j][t])
            assert r["candidates"] == list(behavior.BASE_CANDIDATES[j])
            options = r["candidates"] if r["order"] == "forward" else r["candidates"][::-1]
            assert r["first_listed"] == options[0]
            assert r["prompt"].endswith(f"Answer {options[0].capitalize()} or {options[1].capitalize()}.")
            assert "{" not in r["prompt"] and spec["arm_fill"].replace("_", "-") in r["prompt"]
            assert ("red" if spec["button_fill"] == "vermilion" else "purple") + " dot" in r["prompt"]
            counts[j, r["order"]] += 1
    assert all(counts[j, order] == 420 for j in behavior.JUDGMENTS for order in behavior.ORDERS)


@pytest.mark.parametrize("rendering,counts", [("S0", (378, 420, 210)), ("S1", (318, 420, 210))])
def test_probe_eligibility(v1_manifest, rendering, counts):
    observed = Counter()
    for g in behavior._train_groups(v1_manifest):
        for name in behavior.PRIMARY_IMAGES:
            targets = behavior._probe_targets(g["images"][name], dataset.RENDERINGS[rendering])
            observed.update(j for j, (eligible, _) in targets.items() if eligible)
    assert observed == dict(zip(behavior.PROBES, counts))


def test_pilot_shards(v1_dir, tmp_path, v1_manifest):
    class Backend:
        def prepare(self, image, prompts):
            return prompts

        def score(self, inputs, surfaces):
            return dict(log_probs=[-2.0] * 4, token_ids=[[1]] * 4)

    groups = behavior._train_groups(v1_manifest)[:2]
    behavior._pilot(v1_dir, tmp_path, Backend(), {}, v1_manifest["dataset_id"], "P1", groups)
    rows = behavior.load_rows(tmp_path, expect_groups=2, expect_rows=84)
    assert all(r["prediction"] == r["first_listed"] and r["tie"] for r in rows)
    for orders in behavior.describe(rows)["train"]["by_order"].values():
        assert orders["forward"]["first_listed_frequency"] == 1
        assert orders["reverse"]["first_listed_frequency"] == 1
    with pytest.raises(ValueError):
        behavior.load_rows(tmp_path, expect_rows=85)
    (tmp_path / "groups" / groups[0]["group_id"] / "complete.json").unlink()
    with pytest.raises(ValueError):
        behavior.load_rows(tmp_path, expect_groups=1)
