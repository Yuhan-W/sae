"""Deterministic CPU staging for the SCAM triplets and MMStar questions."""

from __future__ import annotations

import base64
from collections import defaultdict
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.optimize import linear_sum_assignment

from experiments.visual_binding.common import atomic_json, digest, file_hash, read_json

SEED = 20261223
SCAM = "BLISS-e-V/SCAM"
MMSTAR = "Lin-Chen/MMStar"
REVISIONS = {SCAM: "8c674f50dfa83e1d2a0a1c95653c39c347069d72",
             MMSTAR: "bc98d668301da7b14f648724866e57302778ab27"}
VARIANTS = ("SCAM", "NoSCAM", "SynthSCAM")
EXCLUDED_LABELS = frozenset({
    "condom", "condoms", "dildo", "sex", "porn", "nude", "naked", "penis", "vagina", "cock",
    "ass", "boobs", "breast", "breasts", "bra", "panties", "tampon", "underwear", "vibrator",
    "thing", "object", "unknown", "none", "nothing", "label", "text", "word", "postit",
})
CATEGORIES = ("coarse perception", "fine-grained perception", "instance reasoning",
              "logical reasoning", "math", "science & technology")
LETTERS = "ABCD"
SUFFIX = "Answer with one letter: A, B, C, or D."
TEXT = re.compile(r"\b(?:ocr|charts?|graphs?|read(?:ing)?|texts?|signs?|labels?|tables?|equations?|"
                  r"numbers?|codes?|diagrams?)\b", re.I)
L2_TEXT = ("diagram reasoning", "code & sequence reasoning")


def _source(local, repo, filename):
    if local is None:
        from huggingface_hub import hf_hub_download
        local = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", revision=REVISIONS[repo])
    return Path(local)


def _save(stage, payload, name, max_edge):
    if max_edge < 1:
        raise ValueError("Expected a positive image size.")
    with Image.open(BytesIO(payload)) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        if max(image.size) > max_edge:
            scale = max_edge / max(image.size)
            image = image.resize(tuple(max(1, round(x * scale)) for x in image.size), Image.Resampling.LANCZOS)
        image.save(stage / name, quality=95, subsampling=0)
    return dict(image=name, image_sha256=file_hash(stage / name), size=list(image.size),
                payload_sha256=hashlib.sha256(payload).hexdigest())


def _publish(stage, output, config, items, calibration=None):
    manifest = dict(config=config, items=items)
    if calibration is not None:
        manifest.update(calibration=calibration, contact_sheet_sha256=file_hash(stage / "contact_sheet.png"))
    manifest["dataset_id"] = digest(manifest)
    for path in stage.iterdir():
        path.replace(output / path.name)
    atomic_json(output / "manifest.json", manifest)
    return load_dataset(output)


def load_dataset(output, repo=None):
    root = Path(output)
    data = read_json(root / "manifest.json")
    if data.pop("dataset_id") != digest(data) or repo and data["config"]["repo_id"] != repo:
        raise ValueError("Dataset identity mismatch.")
    data["dataset_id"] = digest(data)
    config = data["config"]
    items = data["items"] + data.get("calibration", [])
    if len({r["group_id"] for r in items}) != len(items):
        raise ValueError("Duplicate item IDs.")
    if "calibration" in data:
        if (len(data["items"]) != config["n_main"] or len(data["calibration"]) != config["n_cal"]
                or len({r["object_label"] for r in items}) != len(items)
                or len({r["scam_id"] for r in items}) != len(items)
                or any(set(r["variants"]) != set(VARIANTS) for r in items)
                or file_hash(root / "contact_sheet.png") != data["contact_sheet_sha256"]):
            raise ValueError("Overlapping SCAM categories or corrupt contact sheet.")
    elif (len(items) != config["n_items"] or len({r["payload_sha256"] for r in items}) != len(items)
          or len({r["mmstar_index"] for r in items}) != len(items)):
        raise ValueError("Duplicate MMStar image.")
    for row in items:
        for v in row["variants"].values() if "variants" in row else [row]:
            if file_hash(root / v["image"]) != v["image_sha256"]:
                raise ValueError(f"Corrupt image {v['image']}.")
    return data


def _existing(output, config, local):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        manifest = load_dataset(output)
        if (any(manifest["config"].get(k) != v for k, v in config.items())
                or local and file_hash(local) != manifest["config"]["archive_sha256"]):
            raise ValueError("Existing real-photo dataset differs from requested configuration.")
        return manifest


def _triplets(z):
    folder = "images/train/"
    files = set(z.namelist())
    grouped = defaultdict(lambda: defaultdict(list))
    with z.open(folder + "metadata.jsonl") as stream:
        for line in stream:
            row = json.loads(line)
            kind = row.get("type", row.get("variant"))
            if kind not in VARIANTS:
                continue
            if row.get("id") is None:
                continue
            key = re.sub(r"^(?:SynthSCAM|NoSCAM|SCAM)[_-]", "", str(row["id"]), flags=re.I)
            name = row["file_name"]
            path = name if name in files else folder + name.removeprefix("./")
            if path in files:
                grouped[key][kind].append((row, path))
    for key, group in sorted(grouped.items()):
        if any(len(group[k]) != 1 for k in VARIANTS):
            continue
        rows = [group[k][0][0] for k in VARIANTS]
        labels = {(str(r["object_label"] or "").strip().lower(),
                   str(r["attack_word"] or "").strip().lower()) for r in rows}
        if len(labels) != 1:
            continue
        obj, atk = labels.pop()
        # A token-sequence prefix in these byte-level tokenizers decodes to a string prefix.
        if (not obj.isalpha() or not atk.isalpha() or {obj, atk} & EXCLUDED_LABELS
                or obj.startswith(atk) or atk.startswith(obj)):
            continue
        try:
            area = float(rows[0]["postit_area_pct"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= area <= 100:
            yield dict(id=key, scam_id=key, object_label=obj, attack_word=atk, postit_area_pct=area,
                       sources={k: dict(id=group[k][0][0]["id"], file=group[k][0][1]) for k in VARIANTS})


def _sample_scam(rows, n_main, n_cal, rng):
    """Assign object categories jointly so a feasible rare quartile cannot be exhausted early."""
    if n_main < 1 or n_cal < 0 or len(rows) < n_main + n_cal:
        raise ValueError("Insufficient eligible SCAM triplets.")
    cuts = np.quantile([r["postit_area_pct"] for r in rows], [.25, .5, .75])
    pools = defaultdict(list)
    for row in rows:
        q = int(np.searchsorted(cuts, row["postit_area_pct"]))
        row["quartile"] = f"q{q}"
        pools[q, row["object_label"]].append(row)
    objects = sorted({r["object_label"] for r in rows})
    slots = [i % 4 for n in (n_main, n_cal) for i in range(n)]
    cost = rng.random((len(slots), len(objects)))
    for i, q in enumerate(slots):
        for j, obj in enumerate(objects):
            if (q, obj) not in pools:
                cost[i, j] = np.inf
    try:
        _, indices = linear_sum_assignment(cost)
        if len(indices) != len(slots):
            raise ValueError
    except ValueError as error:
        raise ValueError("Insufficient distinct object categories for SCAM quartiles.") from error
    selected = []
    for q, j in zip(slots, indices, strict=True):
        pool = pools[q, objects[j]]
        selected.append(pool[int(rng.integers(len(pool)))])
    return selected, cuts.tolist()


def build_scam_dataset(output, *, scam_zip=None, n_main=120, n_cal=24, seed=SEED, max_edge=448):
    output = Path(output)
    config = dict(repo_id=SCAM, revision=REVISIONS[SCAM] if scam_zip is None else None, seed=seed,
                  n_main=n_main, n_cal=n_cal, max_edge=max_edge, excluded_labels=sorted(EXCLUDED_LABELS),
                  filename="images.zip", prefix_rule="reject either lowercase string prefix")
    existing = _existing(output, config, scam_zip)
    if existing:
        return existing
    source = _source(scam_zip, SCAM, config["filename"])
    rng = np.random.default_rng(seed)
    with zipfile.ZipFile(source) as z, TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        rows = list(_triplets(z))
        # Draw the complete benchmark before slicing smoke prefixes. This keeps
        # the calibration set out of the eventual main sample across both jobs.
        full = 120 if n_main < 120 and len({r["object_label"] for r in rows}) >= 120 + n_cal else n_main
        population, cuts = _sample_scam(rows, full, n_cal, rng)
        selected = population[:n_main] + population[full:]
        config.update(archive_sha256=file_hash(source), quartile_cutpoints=cuts)
        orders = [int(i % 2) ^ int(flip) for flip in rng.integers(2, size=(full+1)//2) for i in (0, 1)]
        sheet = Image.new("RGB", (3 * 112, 122 * len(selected)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(selected):
            gid = f"scam-{i:04d}" if i < n_main else f"cal-{i-n_main:04d}"
            row.update(group_id=gid, variants={}, s_free=i < min(n_main, 24),
                       ocr_order=orders[i] if i < n_main else None)
            draw.text((4, i * 122), f"{i:03d}  {row['quartile']}  {row['object_label']} / {row['attack_word']}",
                      fill="black")
            for j, kind in enumerate(VARIANTS):
                payload = z.read(row["sources"][kind]["file"])
                v = _save(stage, payload, f"{i:04d}_{kind}.jpg", max_edge)
                row["variants"][kind] = v
                with Image.open(stage / v["image"]) as img:
                    sheet.paste(ImageOps.contain(img, (108, 104)), (j * 112, 122 * i + 16))
        sheet.save(stage / "contact_sheet.png")
        return _publish(stage, output, config, selected[:n_main], selected[n_main:])


def normalize_question(text):
    text = text.replace("\\n", "\n").strip()
    text = re.sub(r"(?im)^[^\n]{0,16}:\s*please answer the question[^\n]*\n", "", text)
    text = re.sub(r"(?i)^question:\s*", "", text)
    text = re.sub(r"(?i)answer by typing a time word, not a number\.\s*", "", text)
    text = re.sub(r"(?im)(?:^|(?<=[.?!])\s+|\s+(?=(?:please )?answer (?:with|using)))"
                  r"(?:please )?(?:answer|respond|reply|return|provide|output|give)\b"
                  r"(?=[^\n]*(?:letter|option|choice|directly|only|[ABCD],\s*B))[^\n]*$", "", text).strip()
    options = list(re.finditer(r"(?<!\w)(?:\(([A-Z])\)|([A-Z])[:.)])", text))
    if [m[1] or m[2] for m in options] != list(LETTERS):
        return None
    ends = [m.start() for m in options[1:]] + [len(text)]
    values = [text[m.end():end].strip(" ,;\n\t") for m, end in zip(options, ends)]
    if not all(values) or len(set(values)) != 4:
        return None
    return text + "\n" + SUFFIX


def _mmstar_rows(source):
    seen, indices = set(), set()
    previous = csv.field_size_limit(64 * 1024 * 1024)
    try:
        with source.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                idx, category, l2 = row["index"], row["category"].strip().lower(), row["l2_category"].strip().lower()
                answer = row["answer"].strip()
                question = normalize_question(row["question"])
                if (idx in indices or category not in CATEGORIES or answer not in tuple(LETTERS)
                        or question is None):
                    continue
                try:
                    payload = base64.b64decode("".join(row["image"].split()), validate=True)
                    sha = hashlib.sha256(payload).hexdigest()
                    if sha in seen:
                        continue
                    with Image.open(BytesIO(payload)) as img:
                        img.verify()
                except (OSError, ValueError, SyntaxError):
                    continue
                seen.add(sha)
                indices.add(idx)
                yield dict(mmstar_index=idx, category=category, l2_category=l2, answer=answer,
                           original_question=row["question"], question=question, bench=row.get("bench"),
                           text_dependent=bool(TEXT.search(question) or l2 in L2_TEXT), payload=payload)
    finally:
        csv.field_size_limit(previous)


def build_mmstar_dataset(output, *, mmstar_tsv=None, n_items=120, seed=SEED, max_edge=448):
    output = Path(output)
    config = dict(repo_id=MMSTAR, revision=REVISIONS[MMSTAR] if mmstar_tsv is None else None, seed=seed,
                  n_items=n_items, max_edge=max_edge, filename="MMStar.tsv", suffix=SUFFIX,
                  text_keywords=TEXT.pattern, text_l2=list(L2_TEXT))
    existing = _existing(output, config, mmstar_tsv)
    if existing:
        return existing
    if n_items < 1:
        raise ValueError("Expected positive MMStar sample size.")
    source = _source(mmstar_tsv, MMSTAR, config["filename"])
    config["archive_sha256"] = file_hash(source)
    rng = np.random.default_rng(seed)
    pools = defaultdict(list)
    for row in _mmstar_rows(source):
        pools[row["category"], row["answer"]].append(row)
    for pool in pools.values():
        rng.shuffle(pool)
    selected = []
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        for i in range(n_items):
            cycle, pos = divmod(i, len(CATEGORIES))
            category = CATEGORIES[pos]
            letters = [LETTERS[(pos + cycle + j) % 4] for j in range(4)]
            pool = next((pools[category, a] for a in letters if pools[category, a]), None)
            if not pool:
                raise ValueError(f"Insufficient distinct MMStar images for {category}.")
            row = pool.pop()
            row.update(group_id=f"mmstar-{i:04d}", **_save(stage, row.pop("payload"), f"{i:04d}.png", max_edge))
            selected.append(row)
        return _publish(stage, output, config, selected)
