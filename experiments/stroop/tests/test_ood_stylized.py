from collections import Counter

import numpy as np
import pytest
from PIL import Image, ImageColor

from experiments.stroop import dataset, ood_stylized as ood
from experiments.visual_binding.common import file_hash


def test_smoke_requires_a_matched_neutral(tmp_path):
    with pytest.raises(ValueError, match="max_groups >= 2.*neutral"):
        ood.generate(tmp_path, max_groups=1)
    assert not (tmp_path / "manifest.json").exists()
    manifest = ood.generate(tmp_path, max_groups=2)
    assert manifest == dataset.load_dataset(tmp_path)
    for split in ood.SPLITS:
        color, neutral = [g for g in manifest["groups"] if g["split"] == split]
        assert (color["word_type"], neutral["word_type"]) == ("color", "neutral")
        assert color["font"] == neutral["font"]


def test_full_paired_dataset(tmp_path):
    data, repeat = tmp_path / "first", tmp_path / "second"
    manifest = ood.generate(data)
    assert manifest == dataset.load_dataset(data) == ood.generate(repeat)
    assert file_hash(data / "contact_sheet.png") == file_hash(repeat / "contact_sheet.png")
    with Image.open(data / "contact_sheet.png") as sheet:
        assert sheet.width > 1000 and sheet.height > 1000
        sheet.verify()
    groups = manifest["groups"]
    assert len(groups) == 48
    flat, styled = groups[::2], groups[1::2]
    assert Counter(g["word_type"] for g in styled) == {"color": 12, "neutral": 6, "letters": 6}
    assert Counter(g["background"] for g in styled) == dict.fromkeys(ood.STYLES, 8)
    assert {g["word"] for g in flat if g["word_type"] == "neutral"} == set(
        dataset.NEUTRAL_DEV + dataset.NEUTRAL_TEST)
    for a, b in zip(flat, styled):
        assert (a["split"], b["split"]) == ood.SPLITS
        assert all(a[k] == b[k] for k in ("text", "word", "font", "font_size", "pair_id", "seed"))
        assert 12 <= abs(b["tilt_degrees"]) <= 18
        assert a["mask_sha256"] != b["mask_sha256"]
        for g in (a, b):
            assert [v["ink"] for v in g["variants"]] == list(dataset.VARIANTS)
            with Image.open(data / g["mask"]) as m:
                assert m.size == (448, 448)
                assert set(np.unique(m)) == {0, 255}
                x, y, r, s = m.getbbox()
                assert 28 <= x < r <= 420 and 28 <= y < s <= 420
                mask = np.asarray(m) > 0
            for v in g["variants"]:
                with Image.open(data / v["image"]) as image:
                    pixels = np.asarray(image)
                assert (pixels[mask] == ImageColor.getrgb(v["ink_hex"])).all()
                assert pixels[~mask].std() > 1 if g is b else pixels[~mask].std() == 0
