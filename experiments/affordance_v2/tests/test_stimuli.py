"""Check the full design, including rasterized pixels and artifact provenance."""

from collections import Counter
import hashlib
import json
import math

import numpy as np
from PIL import Image, ImageColor
import pytest

from experiments.affordance_v2 import stimuli as s


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("sixty")
    return root, s.generate(root)


def test_all_720_images_repeat_byte_for_byte_and_have_valid_receipts(dataset, tmp_path):
    root, first = dataset
    second = s.generate(tmp_path)
    assert first == second == s.load_dataset(root)
    assert len(first["groups"]) == 60
    assert (root / "manifest.json").read_bytes() == (tmp_path / "manifest.json").read_bytes()
    payload = {k: v for k, v in first.items() if k != "dataset_id"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    assert first["dataset_id"] == hashlib.sha256(canonical).hexdigest()
    hashes = set()
    for group in first["groups"]:
        assert set(group["images"]) == set(s.SINGLE + s.DUAL + s.HYBRID)
        for spec in group["images"].values():
            data = (root / spec["image"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == spec["image_sha256"]
            assert data == (tmp_path / spec["image"]).read_bytes()
            hashes.add(spec["image_sha256"])
    assert len(hashes) == 720
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ")
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected
    with Image.open(root / "contact_sheet.png") as sheet:
        assert sheet.width > 1200 and sheet.height > 1200
        assert sheet.mode == "RGB" and len(np.unique(np.asarray(sheet)[:, :, 0])) > 100


def test_reference_strata_paired_edits_and_hybrids(dataset):
    groups = dataset[1]["groups"]
    assert Counter((g["L0"], g["m0"]) for g in groups) == {
        (length, m): 5 for length in (96, 120, 144) for m in (-24, -8, 8, 24)}
    assert sum(g["images"]["reference"]["reach"] for g in groups) == 30
    assert Counter(g["reachable_side"] for g in groups) == {"A": 30, "B": 30}
    for group in groups:
        images = group["images"]
        ref = images["reference"]
        assert (ref["L"], ref["d"], ref["m"]) == (group["L0"], group["d0"], group["m0"])
        for name, (dl, dd) in zip(s.SINGLE, [(0, 0), (16, 0), (-16, 0), (0, -16), (0, 16)]):
            pic = images[name]
            assert pic["L"] == ref["L"] + dl and pic["d"] == ref["d"] + dd
        for name in s.SINGLE + s.HYBRID:
            assert all(images[name][k] == ref[k] for k in ("pin", "phi", "theta_b"))
        qualifying = []
        for arm in ("long", "short"):
            inward, outward = (images[f"hybrid_{arm}_{direction}"] for direction in ("in", "out"))
            expected = inward["m"] >= 0 > outward["m"]
            qualifying.append(expected)
            for endpoint, direction in zip((inward, outward), ("in", "out")):
                assert endpoint["L"] == images[f"arm_{arm}"]["L"]
                assert endpoint["d"] == images[f"radial_{direction}"]["d"]
                assert endpoint["qualifying_donor"] == expected
        assert sum(qualifying) == 1


def test_every_dual_condition_defeats_its_shortcut_and_has_exact_control_labels(dataset):
    for group in dataset[1]["groups"]:
        controls = group["diagnostic_controls"]
        text = controls["text_numeric_single"]
        assert f"length {group['L0']} pivots" in text["prompt"]
        assert f"is {group['d0']} units" in text["prompt"]
        assert text["answer"] == ("Yes" if group["m0"] >= 0 else "No")
        winner = group["reachable_side"]
        loser = "B" if winner == "A" else "A"
        for name in s.DUAL:
            dual = group["images"][name]
            assert dual["reachable_side"] == winner
            panels = dual["panels"]
            r, u = panels[winner], panels[loser]
            assert r["reach"] and not u["reach"]
            if name == "congruent":
                assert (r["L"], r["d"], r["m"], u["L"], u["d"], u["m"]) == (94, 62, 32, 54, 86, -32)
                continue
            assert r["m"] == 18 and u["m"] == -18
            if name == "conflict_far_wins":
                assert 94 <= r["L"] <= 104 and 48 <= u["L"] <= 56
                assert r["d"] >= u["d"] + 10
                longer, closer, suffix = winner, loser, "far"
            else:
                assert 58 <= r["L"] <= 66 and 90 <= u["L"] <= 98
                assert u["L"] >= r["L"] + 24
                longer, closer, suffix = loser, winner, "short"
            assert controls["vis_longer_arm"][name] == longer
            assert controls["vis_closer_button"][name] == closer
            numeric = controls[f"text_numeric_dual_{suffix}"]
            assert numeric["source"] == name and numeric["answer"] == winner
            for side, p in panels.items():
                assert f"Panel {side} has an arm of length {p['L']} and a button at distance {p['d']} " in numeric["prompt"]
                assert p["pin"] == group["images"]["congruent"]["panels"][side]["pin"]


def _verify_system(p, style, side):
    pin = np.array(p["pin"])
    arm, button = np.array(p["tip"]) - pin, np.array(p["button"]) - pin
    assert np.linalg.norm(arm) == pytest.approx(p["L"])
    assert np.linalg.norm(button) == pytest.approx(p["d"])
    assert p["m"] == p["L"] - p["d"] and p["reach"] == (p["m"] >= 0)
    separation = math.degrees(math.acos(arm @ button / (p["L"] * p["d"])))
    assert separation == pytest.approx(p["separation"])
    assert (55 if side else 60) <= p["separation"] <= 170
    nearest = arm * np.clip(button @ arm / (arm @ arm), 0, 1)
    assert np.linalg.norm(button - nearest) > 8 + 6 and np.linalg.norm(button) > 8 + 11
    left, top, right, bottom = {None: (6, 6, 442, 442), "A": (8, 44, 214, 440),
                                "B": (234, 44, 440, 440)}[side]
    for obj, radius in (("pin", 11), ("button", 8)):
        x, y = p[obj]
        assert left + radius < x < right - radius and top + radius < y < bottom - radius
    for poly in s.arm_polygons(p, style, bool(side)):
        assert all(left < x < right and top < y < bottom for x, y in poly)


def test_raster_bounds_no_badge_overlap_and_no_button_collisions(dataset):
    root, manifest = dataset
    assert s.SS == 4
    for g in manifest["groups"]:
        background = ImageColor.getrgb(g["style"]["background"])
        for name, image in g["images"].items():
            with Image.open(root / image["image"]) as im:
                assert (im.format, im.mode, im.size) == ("PNG", "RGB", (448, 448))
                rgb = np.asarray(im)
            visible = np.any(rgb != background, axis=2)
            if name in s.DUAL:
                for side in "AB":
                    _verify_system(image["panels"][side], g["style"], side)
                assert np.all(rgb[:, 223:225] == ImageColor.getrgb("#a4a8ab"))
                visible[:, 223:225] = False
                for x in (8, 408):
                    badge = rgb[7:39, x:x+32]
                    assert (badge < 100).all(axis=-1).any() and (badge == 255).all(axis=-1).any()
                    visible[7:39, x:x+32] = False
                assert not visible[:44].any() and not visible[440:].any()
                assert not visible[:, :8].any() and not visible[:, 440:].any()
                assert not visible[:, 214:234].any()
            else:
                _verify_system(image, g["style"], None)
                assert not visible[:6].any() and not visible[442:].any()
                assert not visible[:, :6].any() and not visible[:, 442:].any()


def test_smoke_cli_is_an_exact_balanced_prefix_and_rejects_corruption(dataset, tmp_path):
    s.main(["generate", "--output", str(tmp_path), "--max-groups", "4"])
    sample = s.load_dataset(tmp_path)
    assert sample["groups"] == dataset[1]["groups"][:4]
    assert sum(g["reachable_side"] == "B" for g in sample["groups"]) == 2
    assert sample == s.generate(tmp_path, max_groups=4)
    assert s.plan_groups(seed=13, n_groups=4) != s.plan_groups(n_groups=4)
    with pytest.raises(ValueError, match="configuration"):
        s.generate(tmp_path, seed=13, max_groups=4)
    image = tmp_path / sample["groups"][0]["images"]["reference"]["image"]
    image.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="File hash"):
        s.load_dataset(tmp_path)
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="Manifest digest"):
        s.load_dataset(tmp_path)
