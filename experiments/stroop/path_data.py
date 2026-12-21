"""Stroop discovery and held-out splits, with the original Phase 4 generator isolated for provenance."""

from collections import Counter
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import zlib

import numpy as np

from experiments.stroop import counterfactual as cf, dataset as ds
from experiments.stroop.phase4 import path_data as original
from experiments.stroop.phase4.path_data import (
    DATA, DEV, OOD, INKS, NEW_INKS, QUESTIONS, UNSEEN_FONTS, UNSEEN_WORDS, limit,
)
from experiments.visual_binding.common import atomic_json, digest, file_hash

DEV_EXT, OOD_FRESH = "dev_path_ext", "ood_fresh"
SEEDS = dict(original.SEEDS, dev_path_ext=20261223, ood_fresh=20261223)
COUNTS = dict(original.COUNTS, dev_path_ext=120, ood_fresh=48)
# DATA remains the two-split iterable used by Phase 4.
PHASE5_DATA = {key: Path(f"data/stroop/{key}_seed{seed}") for key, seed in SEEDS.items()}
BASE = {DEV_EXT: DEV, OOD_FRESH: OOD}
RENDER_STREAM = {DEV_EXT: 0, OOD_FRESH: 3}
FONTS = dict(original.FONTS, dev_path_ext=ds.TRAIN_FONTS, ood_fresh=UNSEEN_FONTS)
NEUTRALS = dict(original.NEUTRALS, dev_path_ext=ds.NEUTRAL_DEV, ood_fresh=UNSEEN_WORDS)
COLORS = dict(original.COLORS, dev_path_ext=ds.COLOR_WORDS, ood_fresh=tuple(INKS))
ARCHIVES = {
    DEV: "bee05972dada7a921eebdea31b25de6b76e890f1142aa34e5d77daea15103908",
    "confirm_fresh": "fc074da04d570669940feba52cfe565360909e2eadacd9f01fd53bb7f11a0b51",
    OOD: "101071bfde840ddef36122bcf53197b3a2313671b663b6c67d3565e22788347e",
}


def archive(split):
    folder = "phase3.5-counterfactual" if split == "confirm_fresh" else "phase4-path-crossarch"
    root = Path(__file__).parent / "results" / ("2026-12-20-" + folder)
    record = json.loads((root / f"{split}_manifest.json").read_bytes())
    if record.pop("dataset_id") != ARCHIVES[split] or digest(record) != ARCHIVES[split]:
        raise ValueError(f"Invalid archived {split} manifest.")
    return record["groups"]


def centers(groups):
    return {(v["cx"], v["cy"]) for g in groups for v in g["variants"].values()}


def prior_centers():
    blocked = set(cf._legacy_centers(ds.font_dir()))
    for split in ARCHIVES:
        blocked.update(centers(archive(split)))
    return blocked


def _assignments(split):
    if split in DATA:
        yield from original._assignments(split)
        return
    rng = np.random.default_rng(SEEDS[split])
    colors = ds.COLOR_WORDS
    if split == DEV_EXT:
        prefix = list(original._assignments(DEV))
        yield from prefix
        counts = Counter(g["N"] for g in prefix)
        words = rng.permutation([w for w in ds.NEUTRAL_DEV for _ in range(30 - counts[w])]).tolist()
        fonts = [f for _ in range(15) for f in rng.permutation(ds.TRAIN_FONTS).tolist()]
        triples = []
        for _ in range(3):
            offsets = rng.permutation(np.arange(1, 6))
            for i, offset in enumerate(offsets):
                for a in rng.permutation(6):
                    triples.append((colors[a], colors[(a + offset) % 6], colors[(a + offsets[i-1]) % 6]))
    else:
        # In each role, 24 classic scenes contribute four of each color. The
        # other 24 contribute four pink, four brown and two or three per classic.
        classic = [g for g in original._assignments(OOD) if not g["unseen_color_involved"]]
        base = [tuple(g[k] for k in "ABC") for g in classic]
        mixed = []
        for pos in range(3):
            for j in range(8):
                pair = [colors[(j + 2 * pos) % 6], colors[(j + (1, 3, 2)[pos]) % 6]]
                pair.insert(pos, tuple(NEW_INKS)[j % 2])
                mixed.append(tuple(pair))
        rng.shuffle(base)
        rng.shuffle(mixed)
        triples = [t for pair in zip(base, mixed) for t in pair]

        def stratified(pool):
            rows = [rng.permutation(list(pool) * (24 // len(pool))).tolist() for _ in range(2)]
            return [item for pair in zip(*rows) for item in pair]

        fonts, words = stratified(UNSEEN_FONTS), stratified(UNSEEN_WORDS)
    for (a, b, c), font, word in zip(triples, fonts, words, strict=True):
        yield dict(A=a, B=b, C=c, N=word, font=font, split=split,
                   unseen_color_involved=bool(set((a, b, c)).intersection(NEW_INKS)))


def _config(split, count):
    if split in DATA:
        return original._config(split, count)
    cfg = original._config(BASE[split], count)
    cfg.update(design=split, seed=SEEDS[split], render_stream=RENDER_STREAM[split], excluded_manifests=ARCHIVES,
               phase5_source_sha256=file_hash(__file__), reused_dev_groups=min(30, count) if split == DEV_EXT else 0)
    return cfg


def _match_archive(root, group, reference):
    """Recompress a single IDAT from zlib-ng with the archived zlib settings if necessary."""
    for role, variant in group["variants"].items():
        for key in ("image", "mask"):
            expected = reference["variants"][role][key + "_sha256"]
            if variant[key + "_sha256"] == expected:
                continue
            path = root / variant[key]
            png = path.read_bytes()
            if png[37:41] != b"IDAT" or len(png) != 57 + int.from_bytes(png[33:37], "big"):
                raise ValueError(f"Unexpected PNG layout at {path}.")
            encoder = zlib.compressobj(6, zlib.DEFLATED, 15, 9, zlib.Z_FILTERED)
            chunk = b"IDAT" + encoder.compress(zlib.decompress(png[41:-16])) + encoder.flush()
            path.write_bytes(png[:33] + struct.pack(">I", len(chunk)-4) + chunk
                             + struct.pack(">I", zlib.crc32(chunk)) + png[-12:])
            variant[key + "_sha256"] = file_hash(path)
    if group != reference:
        raise ValueError(f"Renderer did not reproduce archived {group['group_id']}.")


def load_dataset(data, split=None):
    root = Path(data)
    manifest = ds.load_dataset(root, verify_images=False)
    design, groups = manifest["config"]["design"], manifest["groups"]
    if design in DATA:
        return original.load_dataset(root, split)
    if (design not in BASE or split not in (None, design) or len(groups) > COUNTS[design]
            or manifest["config"] != _config(design, len(groups))):
        raise ValueError("Unexpected Phase 5 dataset configuration.")
    cf._validate_groups(groups)
    reused = manifest["config"]["reused_dev_groups"]
    fresh = centers(groups[reused:])
    if (groups[:reused] != archive(DEV)[:reused] or len(fresh) != 2 * (len(groups) - reused)
            or fresh.intersection(prior_centers())):
        raise ValueError("Invalid archived prefix or repeated glyph centers.")
    for i, (g, expected) in enumerate(zip(groups, _assignments(design))):
        if (any(g[key] != val for key, val in expected.items())
                or g["group_id"] != f"{expected['split']}-{i:04d}"
                or not .5 <= g["glyph_token_iou_aligned"] <= 1 or g["glyph_token_iou_shifted"] != 0):
            raise ValueError("Invalid Phase 5 split assignment or alignment.")
        for v in g["variants"].values():
            for key in ("image", "mask"):
                if file_hash(root / v[key]) != v[key + "_sha256"]:
                    raise ValueError(f"Corrupt {key} for {g['group_id']}.")
    if file_hash(root / "contact_sheet.png") != manifest["contact_sheet_sha256"]:
        raise ValueError("Corrupt contact sheet.")
    return manifest


def generate(output=None, split=DEV, max_groups=None, *, archived=False):
    """Keep legacy generation unchanged. Phase 5 also supports byte-verified archived inputs."""
    if split in DATA and not archived:
        return original.generate(output, split, max_groups)
    output = Path(output or PHASE5_DATA[split])
    count = limit(max_groups, COUNTS[split])
    if (output / "manifest.json").exists():
        if split in DATA and count == COUNTS[split]:
            staged = ds.load_dataset(output, verify_images=False)
            if staged["dataset_id"] == ARCHIVES[split]:
                for group in staged["groups"]:
                    for variant in group["variants"].values():
                        for key in ("image", "mask"):
                            if file_hash(output / variant[key]) != variant[key + "_sha256"]:
                                raise ValueError(f"Corrupt archived {key}.")
                if file_hash(output / "contact_sheet.png") != staged["contact_sheet_sha256"]:
                    raise ValueError("Corrupt contact sheet.")
                return staged
        manifest = load_dataset(output, split)
        if len(manifest["groups"]) != count:
            raise ValueError("Dataset size differs from the requested configuration.")
        if split in DATA and manifest["groups"] != archive(split)[:count]:
            raise ValueError("Expected archived Phase 4 groups.")
        return manifest
    directory = ds.font_dir()
    legacy = set(cf._legacy_centers(directory))
    blocked = prior_centers()
    frozen = archive(BASE.get(split, split))
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        for name in ("images", "masks"):
            (stage / name).mkdir()
            (output / name).mkdir(exist_ok=True)
        groups = []
        for i, assignment in enumerate(list(_assignments(split))[:count]):
            source = assignment["split"]
            seed = (SEEDS[source], RENDER_STREAM[source]) if source in BASE else SEEDS[source]
            group = cf._render_group(stage, directory, i, assignment, legacy if source in DATA else blocked,
                                     seed=seed, prefix=source, palette=INKS, min_iou=.5)
            if source in DATA:
                _match_archive(stage, group, frozen[i])
            groups.append(group)
        cf._validate_groups(groups)
        cf._contact_sheet(stage, groups, directory)
        manifest = dict(config=_config(split, count), groups=groups,
                        contact_sheet_sha256=file_hash(stage / "contact_sheet.png"))
        manifest["dataset_id"] = digest(manifest)
        for path in stage.rglob("*.png"):
            path.replace(output / path.relative_to(stage))
        atomic_json(output / "manifest.json", manifest)
    return load_dataset(output, split)


def check_disjoint(dev, held):
    if (dev["config"]["design"], held["config"]["design"]) == (DEV_EXT, OOD_FRESH):
        if centers(dev["groups"]) & centers(held["groups"]):
            raise ValueError("Phase 5 discovery and held-out glyph centers overlap.")
        dev = dict(dev, config=dict(design=DEV))
        held = dict(held, config=dict(design=OOD))
    original.check_disjoint(dev, held)
