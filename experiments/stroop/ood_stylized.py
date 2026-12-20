"""Paired flat and oblique textured Stroop scenes. No external renderer is required."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from experiments.stroop import dataset as ds
from experiments.visual_binding.common import atomic_json, digest, file_hash

SIZE = 448
SPLITS = ("ood_clean", "ood_stylized")
STYLES = ("paper", "wood", "concrete")
OUTPUT = Path("data/stroop/ood_stylized_seed20261220")


def _background(style, rng):
    """Low-chroma materials, illuminated in linear spatial coordinates."""
    y, x = np.mgrid[:SIZE, :SIZE].astype(np.float32)
    u, v = x / SIZE - .5, y / SIZE - .5

    def grain(n, m):
        noise = rng.standard_normal((n, m), dtype=np.float32)
        return np.asarray(Image.fromarray(noise).resize((SIZE, SIZE), Image.Resampling.BICUBIC))

    fine = grain(SIZE, SIZE)
    if style == "paper":
        texture = 2.8 * fine + 1.6 * grain(80, 80) + 1.2 * grain(300, 25)
        base = [246, 244, 238]
    elif style == "wood":
        offset = rng.uniform(0, 110)
        board = (y + offset) // 111
        seam = (y + offset) % 111
        phase = y + 6 * grain(4, 6) + 9 * board + .015 * x
        texture = (2.3 * fine + 3.2 * grain(190, 7) + 2.5 * grain(35, 4)
                   + 2.8 * np.sin(.6 * phase) + 1.7 * np.sin(phase * 1.45)
                   + rng.normal(0, 2, 6)[board.astype(int)]
                   - 22 * np.exp(-seam) + 6 * np.exp(-(111 - seam)))
        base = [243, 235, 222]
    else:
        pits = np.maximum(grain(212, 212) - 1.4, 0)
        texture = 4.2 * fine + 3 * grain(15, 15) + 2.7 * grain(70, 70) - 23 * pits
        base = [232, 233, 231]
    theta = rng.uniform(0, 2 * np.pi)
    light = 13 * (u * np.cos(theta) + v * np.sin(theta)) - 18 * (u * u + v * v)
    rgb = np.asarray(base) + (texture + light)[..., None]
    return Image.fromarray(np.rint(rgb).clip(176, 255).astype(np.uint8))


def _inverse_camera(tilt, azimuth):
    """Invert the pinhole homography of a tilted plane for Pillow's output-to-input map."""
    x, y = np.cos(azimuth), np.sin(azimuth)
    c, s = np.cos(np.deg2rad(tilt)), np.sin(np.deg2rad(tilt))
    rotation = np.array([[c + x*x*(1-c), x*y*(1-c), y*s],
                         [x*y*(1-c), c + y*y*(1-c), -x*s],
                         [-y*s, x*s, c]])
    camera = np.eye(3)
    camera[:, :2] = rotation[:, :2]
    camera[2, :2] /= 1.35 * SIZE
    center = np.array([[1, 0, SIZE/2], [0, 1, SIZE/2], [0, 0, 1]])
    inverse = center @ np.linalg.inv(camera) @ np.linalg.inv(center)
    return (inverse / inverse[2, 2]).ravel()[:8].tolist()


def _bounds(mask):
    box = mask.getbbox()
    if not box or min(*box[:2], SIZE - box[2], SIZE - box[3]) < ds.TOKEN_PX:
        raise ValueError("Empty glyph or glyph outside the one-token border.")
    return list(box)


def _pair(index, word, seed, directory):
    rng = np.random.default_rng([seed, index])
    style = STYLES[(index + 2 * (index // 6)) % 3]
    font = ds.TRAIN_FONTS[(index + index // 6) % 6]
    text = word if word != ds.LETTERS else "x" * int(rng.integers(3, 7))
    width = float(rng.uniform(.44, .61))
    size, (l, t, r, b) = ds._fit_font(text, directory / font, SIZE, width * SIZE, .44 * SIZE)
    x, y = (SIZE - r + l) // 2 + int(rng.integers(-19, 20)), (SIZE - b + t) // 2 + int(rng.integers(-47, 48))
    origin = [x - l, y - t]
    flat = ds.glyph_mask(text, directory / font, size, origin, SIZE).point(lambda a: 255 if a >= 128 else 0)
    tilt = float(rng.uniform(12, 18)) * (-1 if (index + index // 6) % 2 else 1)
    coefficients = _inverse_camera(tilt, float(rng.uniform(0, np.pi)))
    # A constant-color foreground is completely specified by its binary alpha.
    # Warp that alpha once and reuse it verbatim as the saved mask and for every ink.
    warped = flat.transform(flat.size, Image.Transform.PERSPECTIVE, coefficients, Image.Resampling.NEAREST)
    surface = _background(style, rng)
    shadow = Image.new("L", flat.size)
    shadow.paste(warped, (3, 4))
    shadow = shadow.filter(ImageFilter.GaussianBlur(2.6)).point(lambda a: int(.23 * a))
    surface.paste("#3f3935", mask=shadow)
    shared = dict(pair_id=f"pair-{index:04d}", seed=seed, word=word, word_type=ds.word_type(word),
                  text=text, font=font, font_size=size, text_origin=origin, target_width_fraction=width,
                  text_box=[x, y, x + r - l, y + b - t])
    for split, mask, background in zip(SPLITS, (flat, warped), ("#f3f3f3", style)):
        gid = f"{split}-{index:04d}"
        group = dict(shared, group_id=gid, split=split, background=background, ink_bbox=_bounds(mask),
                     tilt_degrees=tilt if split == SPLITS[1] else 0,
                     perspective=coefficients if split == SPLITS[1] else None)
        yield group, mask, surface if split == SPLITS[1] else Image.new("RGB", flat.size, background)


def _contact(output, groups):
    thumb, pad, label = 150, 10, 24
    width, height = 2 * thumb + 3 * pad, thumb + label + pad
    sheet = Image.new("RGB", (4 * width, 6 * height), "#e1e6eb")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(str(ds.font_dir() / ds.TRAIN_FONTS[0]), 13)
    for i, (clean, styled) in enumerate(zip(groups[::2], groups[1::2])):
        x, y = (i % 4) * width + pad, (i // 4) * height
        ink = (i + 1 + i // 6) % 6
        draw.text((x, y + 4), f"Flat  /  {styled['background']}    {styled['tilt_degrees']:+.1f} deg"
                  f"    {ds.COLOR_WORDS[ink]}", fill="#243444", font=font)
        for col, group in enumerate((clean, styled)):
            with Image.open(output / group["variants"][ink]["image"]) as image:
                sheet.paste(image.resize((thumb, thumb), Image.Resampling.LANCZOS),
                            (x + col * (thumb + pad), y + label))
    sheet.save(output / "contact_sheet.png")


def generate(output=OUTPUT, seed=20261220, font_directory=None, max_groups=None):
    output = Path(output)
    directory = ds.font_dir(font_directory)
    words = ds.COLOR_WORDS * 2 + ds.NEUTRAL_TEST + ds.NEUTRAL_DEV + (ds.LETTERS,) * 6
    indices = list(range(24))
    if max_groups is not None:
        if max_groups < 2:
            raise ValueError("Paired OOD smoke datasets need max_groups >= 2 for one color-word "
                             "and one neutral group per arm.")
        # Invert the font rotation in _pair. The first color and neutral groups
        # must share a font for Phase 0's matched interference estimate.
        indices = [6 * block + (font - block) % 6
                   for font in range(6) for block in (0, 2, 3, 1)][:max_groups]
    config = dict(schema=1, seed=seed, size=SIZE, splits=SPLITS, inks=ds.INKS, black=ds.BLACK,
                  color_words=ds.COLOR_WORDS, neutral_dev=ds.NEUTRAL_DEV, neutral_test=ds.NEUTRAL_TEST,
                  train_fonts=ds.TRAIN_FONTS, heldout_fonts=ds.HELDOUT_FONTS,
                  font_sha256=ds.font_files(directory), matplotlib_version=matplotlib.__version__,
                  backgrounds=("#f3f3f3", *STYLES), width_range=(.44, .61), margin_px=ds.TOKEN_PX,
                  questions=ds.QUESTIONS, candidates=ds.CANDIDATES, variants=ds.VARIANTS,
                  split_specs={s: dict(fonts=ds.TRAIN_FONTS, words=[words[i] for i in indices],
                                       layouts=1) for s in SPLITS},
                  generator_sha256=file_hash(__file__))
    config = json.loads(json.dumps(config))
    if (output / "manifest.json").exists():
        manifest = ds.load_dataset(output)
        if manifest["config"] != config:
            raise ValueError("Existing OOD dataset has a different configuration.")
        if not (output / "contact_sheet.png").is_file():
            _contact(output, manifest["groups"])
        return manifest
    (output / "images").mkdir(parents=True, exist_ok=True)
    (output / "masks").mkdir(exist_ok=True)
    groups, counts = [], Counter()
    for index in indices:
        word = words[index]
        for group, mask, background in _pair(index, word, seed, directory):
            gid, kind = group["group_id"], group["word_type"]
            mask_path = f"masks/{gid}.png"
            mask.save(output / mask_path)
            group.update(mask=mask_path, mask_sha256=file_hash(output / mask_path), variants=[])
            for ink in ds.VARIANTS:
                color = ds.BLACK if ink == "black" else ds.INKS[ink]
                condition = ("black" if ink == "black" else kind if kind != "color" else
                             "congruent" if word == ink else "incongruent")
                image = background.copy()
                image.paste(color, mask=mask)
                path = f"images/{gid}_{ink}.png"
                image.save(output / path, compress_level=1)
                group["variants"].append(dict(variant=ink, ink=ink, ink_hex=color, image=path,
                                              image_sha256=file_hash(output / path), condition=condition,
                                              ink_answer=None if ink == "black" else ink,
                                              word_answer=None if kind == "letters" else word))
            counts[f"{group['split']}/{kind}/{group['font']}"] += 1
            groups.append(group)
    manifest = dict(config=config, groups=groups, balance_counts=dict(sorted(counts.items())))
    manifest["dataset_id"] = digest(manifest)
    _contact(output, groups)
    atomic_json(output / "manifest.json", manifest)
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--seed", type=int, default=20261220)
    p.add_argument("--font-dir", dest="font_directory")
    p.add_argument("--max-groups", type=int)
    manifest = generate(**vars(p.parse_args(argv)))
    print(f"Saved {len(manifest['groups']) // 2} paired groups ({manifest['dataset_id']})")


if __name__ == "__main__":
    main()
