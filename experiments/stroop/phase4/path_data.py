"""Deterministic six-variant discovery and held-out scenes for Phase 4."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import PIL

from experiments.stroop import counterfactual as cf, dataset as ds
from experiments.visual_binding.common import atomic_json, digest, file_hash

DEV, OOD = "dev_path", "ood_unseen"
SEEDS = {DEV: 20261220, OOD: 20261222}
COUNTS = {DEV: 30, OOD: 48}
DATA = {split: Path(f"data/stroop/{split}_seed{seed}") for split, seed in SEEDS.items()}
UNSEEN_FONTS = (
    "DejaVuSans-Oblique.ttf", "DejaVuSans-BoldOblique.ttf",
    "DejaVuSerif-Italic.ttf", "DejaVuSerif-BoldItalic.ttf",
    "STIXGeneralBol.ttf", "STIXGeneralItalic.ttf", "cmr10.ttf", "cmb10.ttf",
)
UNSEEN_WORDS = ("river", "bridge", "stone", "cloud", "forest", "table")
NEW_INKS = {"pink": "#e63e8e", "brown": "#8c4a1c"}
INKS = {**ds.INKS, **NEW_INKS}
QUESTIONS = {
    "T0": ds.QUESTIONS["ink"][0],
    "T1": ds.QUESTIONS["ink"][1],
    "U0": "Look at the colored word in the image. What color is the ink? Reply with one word.",
    "U1": "The image shows a word printed in colored ink. Name the ink color only, in one word.",
    "U_hard": "What color is the word shown in the image? Answer with one word.",
    "word": ds.QUESTIONS["word"][0],
}
FONTS = {DEV: ds.TRAIN_FONTS, OOD: UNSEEN_FONTS}
NEUTRALS = {DEV: ds.NEUTRAL_DEV, OOD: UNSEEN_WORDS}
COLORS = {DEV: ds.COLOR_WORDS, OOD: tuple(INKS)}


def limit(max_groups, count):
    if max_groups is not None and max_groups < 2:
        raise ValueError("Use at least 2 independent groups.")
    return count if max_groups is None else min(count, max_groups)


def _assignments(split):
    """Balance classic triples in rounds and interleave one new color in alternating scenes."""
    rng = np.random.default_rng(SEEDS[split])
    classic = rng.permutation(ds.COLOR_WORDS).tolist()
    offsets = rng.permutation(np.arange(1, 6)).tolist()
    triples = []
    for i, offset in enumerate(offsets):
        for a in rng.permutation(6):
            triples.append([classic[a], classic[(a + offset) % 6],
                            classic[(a + offsets[(i + 1) % 5]) % 6]])
    if split == OOD:
        # Each new color appears four times in each role. Do not confound
        # color stratum with font or neutral word, including in short prefixes.
        new = [(i, c) for i in range(3) for c in NEW_INKS] * 4
        rng.shuffle(new)
        pairs = [(classic[a], classic[(a + d) % 6]) for d in offsets[:4] for a in range(6)]
        rng.shuffle(pairs)
        mixed = []
        for base, pair, (position, color) in zip(triples[:24], pairs, new, strict=True):
            row = list(pair)
            row.insert(position, color)
            mixed.extend([base, row])
        triples = mixed

    def balanced(pool):
        if split == DEV:
            return [item for _ in range(8) for item in rng.permutation(pool).tolist()]
        strata = [[item for _ in range(24 // len(pool)) for item in rng.permutation(pool).tolist()]
                  for _ in range(2)]
        return [item for pair in zip(*strata) for item in pair]

    for (a, b, c), font, neutral in zip(triples, balanced(FONTS[split]), balanced(NEUTRALS[split])):
        yield dict(A=a, B=b, C=c, N=neutral, font=font, split=split,
                   unseen_color_involved=bool(set((a, b, c)).intersection(NEW_INKS)))


def _config(split, count):
    assert set(UNSEEN_FONTS).isdisjoint(ds.TRAIN_FONTS + ds.HELDOUT_FONTS)
    assert set(UNSEEN_WORDS).isdisjoint(ds.NEUTRAL_DEV + ds.NEUTRAL_TEST)
    directory = ds.font_dir()
    colors = COLORS[split]
    config = dict(
        design=split, n_groups=count, seed=SEEDS[split], size=cf.SIZE, token_px=ds.TOKEN_PX,
        margin_px=cf.MARGIN, width_range=ds.WIDTH_RANGE, excluded_seed=20261202,
        excluded_splits=ds.DEFAULT_SPLITS, min_aligned_iou=.5, shifted_iou=0.,
        questions=QUESTIONS, palette={k: INKS[k] for k in colors}, neutral_words=NEUTRALS[split],
        candidates=dict(ink=colors, word=colors + NEUTRALS[split]),
        font_sha256={name: file_hash(directory / name) for name in FONTS[split]},
        matplotlib_version=matplotlib.__version__, pillow_version=PIL.__version__,
        source_sha256={Path(f).name: file_hash(f) for f in (__file__, ds.__file__, cf.__file__)})
    return json.loads(json.dumps(config))


def load_dataset(data, split=None):
    data = Path(data)
    manifest = ds.load_dataset(data, verify_images=False)
    cfg, groups = manifest["config"], manifest["groups"]
    design = cfg["design"]
    if design not in SEEDS or (split is not None and design != split):
        raise ValueError(f"Expected {split or 'Phase 4'} dataset, received {design}.")
    if len(groups) > COUNTS[design] or cfg != _config(design, len(groups)):
        raise ValueError("Unexpected Phase 4 dataset configuration.")
    cf._validate_groups(groups)
    for i, (g, expected) in enumerate(zip(groups, _assignments(design))):
        if (any(g[k] != v for k, v in expected.items()) or g["group_id"] != f"{design}-{i:04d}"
                or not .5 <= g["glyph_token_iou_aligned"] <= 1 or g["glyph_token_iou_shifted"] != 0):
            raise ValueError("Invalid split assignment or glyph alignment.")
        for variant in g["variants"].values():
            for key in ("image", "mask"):
                path = data / variant[key]
                if not path.is_file() or file_hash(path) != variant[key + "_sha256"]:
                    raise ValueError(f"Missing or corrupt Phase 4 file {path}")
    if file_hash(data / "contact_sheet.png") != manifest["contact_sheet_sha256"]:
        raise ValueError("Corrupt contact sheet.")
    return manifest


def generate(output=None, split=DEV, max_groups=None):
    """Publish files atomically with the manifest last, even if both jobs generate the same split."""
    output = Path(output or DATA[split])
    count = limit(max_groups, COUNTS[split])
    cfg = _config(split, count)
    if (output / "manifest.json").exists():
        existing = load_dataset(output, split)
        if existing["config"] != cfg:
            raise ValueError("Existing dataset has a different configuration.")
        return existing
    directory = ds.font_dir()
    blocked = set(cf._legacy_centers(directory))
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        for name in ("images", "masks"):
            (stage / name).mkdir()
            (output / name).mkdir(exist_ok=True)
        groups = [cf._render_group(stage, directory, i, assignment, blocked, seed=SEEDS[split],
                                   prefix=split, palette=INKS, min_iou=.5)
                  for i, assignment in enumerate(list(_assignments(split))[:count])]
        cf._validate_groups(groups)
        cf._contact_sheet(stage, groups, directory)
        manifest = dict(config=cfg, groups=groups, contact_sheet_sha256=file_hash(stage / "contact_sheet.png"))
        manifest["dataset_id"] = digest(manifest)
        for path in stage.rglob("*.png"):
            path.replace(output / path.relative_to(stage))
        atomic_json(output / "manifest.json", manifest)
    return load_dataset(output, split)


def check_disjoint(dev, held):
    for manifest, split in ((dev, DEV), (held, OOD)):
        if manifest["config"]["design"] != split:
            raise ValueError(f"Expected {split} dataset.")
    if dev["dataset_id"] == held["dataset_id"]:
        raise ValueError("Identical discovery and held-out datasets.")

    def identifiers(manifest):
        for group in manifest["groups"]:
            yield from (group["group_id"], group["font"], group["N"])
            for variant in group["variants"].values():
                yield variant["image_sha256"]

    if not set(identifiers(dev)).isdisjoint(identifiers(held)):
        raise ValueError("Discovery and held-out scenes, fonts or neutrals overlap.")
