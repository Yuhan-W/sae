"""Generate deterministic Q2 Stroop stimuli with shared glyph masks."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.visual_binding.common import atomic_json, digest, file_hash, read_json
from experiments.visual_binding.dataset import COLORS

INKS = COLORS
BLACK = "#202020"
COLOR_WORDS = tuple(COLORS)
NEUTRAL_DEV = ("sun", "lamp", "chair", "window")
NEUTRAL_TEST = ("garden", "pencil")
LETTERS = "<letters>"
TRAIN_FONTS = ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSerif.ttf",
               "DejaVuSerif-Bold.ttf", "DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf")
HELDOUT_FONTS = ("STIXGeneral.ttf", "cmss10.ttf", "cmtt10.ttf")
BACKGROUNDS = ("#ffffff", "#f3f3f3", "#e8e8e8")
WIDTH_RANGE = (0.35, 0.65)
MARGIN_TOKENS = 1
TOKEN_PX = 28
SPLITS = {
    "dev": {"fonts": TRAIN_FONTS, "words": COLOR_WORDS + NEUTRAL_DEV + (LETTERS,), "layouts": 2},
    "test_iid": {"fonts": TRAIN_FONTS, "words": COLOR_WORDS + NEUTRAL_TEST + (LETTERS,), "layouts": 1},
    "test_font": {"fonts": HELDOUT_FONTS, "words": COLOR_WORDS + NEUTRAL_TEST + (LETTERS,), "layouts": 2},
    "sae_train": {"fonts": TRAIN_FONTS, "words": COLOR_WORDS + NEUTRAL_DEV + NEUTRAL_TEST + (LETTERS,),
                  "layouts": 10},
}
DEFAULT_SPLITS = ("dev", "test_iid", "test_font")
QUESTIONS = {
    "ink": ("What is the ink color of the word in the image? Answer with one word.",
            "Name the ink color of the text. Answer with one word."),
    "word": ("What word is written in the image? Answer with one word.",
             "Read the text in the image. Answer with one word."),
}
CANDIDATES = {"ink": COLOR_WORDS, "word": COLOR_WORDS + NEUTRAL_DEV + NEUTRAL_TEST}
VARIANTS = COLOR_WORDS + ("black",)


def word_type(word) -> str:
    if word in COLOR_WORDS:
        return "color"
    if word in NEUTRAL_DEV or word in NEUTRAL_TEST:
        return "neutral"
    if word == LETTERS:
        return "letters"
    raise ValueError(f"Unknown stimulus word: {word!r}")


def font_dir(override=None) -> Path:
    if override is not None:
        return Path(override)
    return Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def font_files(directory) -> dict[str, str]:
    directory = Path(directory)
    hashes = {}
    for name in TRAIN_FONTS + HELDOUT_FONTS:
        try:
            hashes[name] = file_hash(directory / name)
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Missing font {name} in {directory}") from error
    return hashes


def _fit_font(text, path, size, max_width, max_height):
    low, high = 8, size
    while low <= high:
        midpoint = (low + high) // 2
        left, top, right, bottom = ImageFont.truetype(str(path), midpoint).getbbox(text)
        if right - left <= max_width and bottom - top <= max_height:
            low = midpoint + 1
        else:
            high = midpoint - 1

    for font_size in range(high, 7, -1):
        box = ImageFont.truetype(str(path), font_size).getbbox(text)
        if box[2] - box[0] <= max_width and box[3] - box[1] <= max_height:
            return font_size, box
    raise RuntimeError(f"Could not fit {text!r} in {path.name} at size {size}.")


def plan_groups(split, seed, size, directory) -> list[dict]:
    spec = SPLITS[split]
    split_index = list(SPLITS).index(split)
    rng = np.random.default_rng([seed, split_index])
    margin = MARGIN_TOKENS * TOKEN_PX
    groups = []
    for name in spec["fonts"]:
        path = Path(directory) / name
        for word in spec["words"]:
            for _ in range(spec["layouts"]):
                background = str(rng.choice(BACKGROUNDS))
                text = "x" * int(rng.integers(3, 7)) if word == LETTERS else word
                target = float(rng.uniform(*WIDTH_RANGE))
                font_size, (left, top, right, bottom) = _fit_font(
                    text, path, size, target * size, size - 2 * margin)
                width, height = right - left, bottom - top
                x_stop, y_stop = size - margin - width + 1, size - margin - height + 1
                if x_stop <= margin or y_stop <= margin:
                    raise RuntimeError(f"Could not position {text!r} in {name} at size {size}.")
                x0, y0 = int(rng.integers(margin, x_stop)), int(rng.integers(margin, y_stop))
                groups.append({
                    "group_id": f"{split}-{len(groups):04d}", "split": split, "word": word,
                    "word_type": word_type(word), "text": text, "font": name, "font_size": font_size,
                    "background": background, "target_width_fraction": target,
                    "text_origin": [x0 - left, y0 - top], "text_box": [x0, y0, x0 + width, y0 + height],
                })
    return groups


def glyph_mask(text, font_path, font_size, origin, size) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    font = ImageFont.truetype(str(font_path), font_size)
    ImageDraw.Draw(mask).text(tuple(origin), text, font=font, fill=255)
    return mask


def render(mask, ink_hex, background, size) -> Image.Image:
    image = Image.new("RGB", (size, size), background)
    image.paste(ink_hex, mask=mask)
    return image


def _write_contact_sheet(output, groups, splits, size):
    first_groups = {}
    for group in groups:
        first_groups.setdefault((group["split"], group["word_type"]), group)
    rows = [first_groups[split, kind] for split in splits for kind in ("color", "neutral", "letters")]
    thumb = size // 2
    row_height = thumb + 24
    label_font = ImageFont.load_default()
    labels = [f"{group['group_id']} {ink}" for group in rows for ink in VARIANTS]
    label_width = max((label_font.getbbox(label)[2] for label in labels), default=0)
    column_width = max(thumb, label_width + 4)
    sheet = Image.new("RGB", (len(VARIANTS) * column_width, max(1, len(rows) * row_height)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, group in enumerate(rows):
        for col, variant in enumerate(group["variants"]):
            x, y = col * column_width, row * row_height
            with Image.open(output / variant["image"]) as image:
                sheet.paste(image.resize((thumb, thumb)), (x, y))
            draw.text((x + 2, y + thumb), f"{group['group_id']} {variant['variant']}",
                      font=label_font, fill="black")
    sheet.save(output / "contact_sheet.png")


def generate(output, seed=20261202, size=448, splits=DEFAULT_SPLITS, font_directory=None):
    if size % TOKEN_PX or size < 224:
        raise ValueError("size must be a multiple of 28 and at least 224.")
    splits = list(splits)
    if any(split not in SPLITS for split in splits) or len(splits) != len(set(splits)):
        raise ValueError("splits must contain known split names without duplicates.")
    output = Path(output)
    directory = font_dir(font_directory)
    config = {
        "schema": 1, "seed": seed, "size": size, "splits": splits, "inks": INKS, "black": BLACK,
        "color_words": COLOR_WORDS, "neutral_dev": NEUTRAL_DEV, "neutral_test": NEUTRAL_TEST,
        "train_fonts": TRAIN_FONTS, "heldout_fonts": HELDOUT_FONTS, "font_sha256": font_files(directory),
        "matplotlib_version": matplotlib.__version__, "backgrounds": BACKGROUNDS, "width_range": WIDTH_RANGE,
        "margin_px": MARGIN_TOKENS * TOKEN_PX, "questions": QUESTIONS, "candidates": CANDIDATES,
        "variants": VARIANTS, "split_specs": {name: SPLITS[name] for name in splits},
        "generator_sha256": file_hash(__file__),
    }
    config = json.loads(json.dumps(config))
    if (output / "manifest.json").exists():
        existing = load_dataset(output)
        if existing["config"] != config:
            raise ValueError("Existing dataset has a different configuration.")
        return existing

    (output / "masks").mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(exist_ok=True)
    records = []
    counts = Counter()
    for split in splits:
        for group in plan_groups(split, seed, size, directory):
            group_id = group["group_id"]
            kind = group["word_type"]
            mask = glyph_mask(group["text"], directory / group["font"], group["font_size"],
                              group["text_origin"], size)
            ink_bbox = mask.getbbox()
            if ink_bbox is None:
                raise RuntimeError(f"Empty glyph mask for {group_id}.")
            mask_path = f"masks/{group_id}.png"
            mask.save(output / mask_path)
            group.update(mask=mask_path, mask_sha256=file_hash(output / mask_path),
                         ink_bbox=list(ink_bbox), variants=[])
            for ink in VARIANTS:
                ink_hex = BLACK if ink == "black" else INKS[ink]
                if ink == "black":
                    condition = "black"
                elif kind == "color":
                    condition = "congruent" if ink == group["word"] else "incongruent"
                else:
                    condition = kind
                image_path = f"images/{group_id}_{ink}.png"
                render(mask, ink_hex, group["background"], size).save(output / image_path)
                group["variants"].append({
                    "variant": ink, "ink": ink, "ink_hex": ink_hex, "image": image_path,
                    "image_sha256": file_hash(output / image_path), "condition": condition,
                    "ink_answer": None if ink == "black" else ink,
                    "word_answer": None if kind == "letters" else group["word"],
                })
            records.append(group)
            counts[f"{split}/{kind}/{group['font']}"] += 1

    manifest = {"config": config, "groups": records, "balance_counts": dict(sorted(counts.items()))}
    manifest["dataset_id"] = digest(manifest)
    _write_contact_sheet(output, records, splits, size)
    atomic_json(output / "manifest.json", manifest)
    return manifest


def load_dataset(path, verify_images=True):
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    payload = {key: value for key, value in manifest.items() if key != "dataset_id"}
    if digest(payload) != manifest.get("dataset_id"):
        raise ValueError("Dataset manifest hash mismatch: manifest.json")
    if verify_images:
        for group in manifest["groups"]:
            files = [(group["mask"], group["mask_sha256"])]
            files.extend((variant["image"], variant["image_sha256"]) for variant in group["variants"])
            for relative_path, expected_hash in files:
                try:
                    actual_hash = file_hash(path / relative_path)
                except FileNotFoundError as error:
                    raise ValueError(f"Dataset file missing: {relative_path}") from error
                if actual_hash != expected_hash:
                    raise ValueError(f"Dataset file hash mismatch: {relative_path}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--size", type=int, default=448)
    parser.add_argument("--splits", default=",".join(DEFAULT_SPLITS))
    parser.add_argument("--font-dir", dest="font_directory")
    args = parser.parse_args()
    args.splits = args.splits.split(",")
    result = generate(**vars(args))
    counts = Counter(group["split"] for group in result["groups"])
    summary = ", ".join(f"{split}={counts[split]}" for split in args.splits)
    print(f"Dataset {result['dataset_id']}: {len(result['groups'])} groups ({summary})")


if __name__ == "__main__":
    main()
