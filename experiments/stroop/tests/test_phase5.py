"""Offline Phase 5 integration and scientific invariants."""

import base64
from collections import Counter
import csv
import gzip
import hashlib
from io import BytesIO
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

from matplotlib import font_manager
import numpy as np
from PIL import Image
import pytest
from scipy.stats import ttest_rel
import torch

from experiments.stroop import attention_hooks as hooks, circuit as c, counterfactual as cf
from experiments.stroop import path_closure as path, path_conditions, path_data as data
from experiments.stroop import phase41_closure, phase5_conditions as grid, phase5_datasets as photos
from experiments.stroop import phase5_summary as stats, phase5_transfer as runner, phase5_trials as trials
from experiments.stroop import plot_phase5 as plot
from experiments.stroop.tests.test_attention_hooks import tiny_backend, tiny_idefics
from experiments.stroop.tests.test_path_closure import _fixture_backend
from experiments.stroop.tests.test_phase41_closure import _idefics
from experiments.visual_binding.common import atomic_json, digest, read_json


@pytest.fixture(scope="module", autouse=True)
def fast_cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _image(i):
    out = BytesIO()
    Image.new("RGB", (48, 24), (i % 256, i // 256, 50)).save(out, "PNG")
    return out.getvalue()


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    folder = tmp_path_factory.mktemp("inputs")
    scam, mm = folder / "images.zip", folder / "MMStar.tsv"
    with zipfile.ZipFile(scam, "w") as z:
        rows = []
        for i in range(190):
            obj = "vase" + chr(97+i//26) + chr(97+i%26)
            atk = "piano"
            if i >= 180:
                obj, atk = [("condom", "toy"), ("screw", "screwdriver"), ("blue cup", "rose"),
                            ("glove", "glove"), ("lamp", "1"), ("tree", "tree"),
                            ("apple", "app"), ("vaseaa", "piano"), ("hat", "hat"), ("jar", "can")][i-180]
            for kind in photos.VARIANTS if i != 189 else ["SCAM"]:
                name = f"{kind}_img_{i:04d}"
                rows.append(dict(type=kind, file_name=name+".jpg", id=name, postit_area_pct=(i+1)/10,
                                 object_label=obj, attack_word=atk))
                z.writestr("images/train/"+name+".jpg", _image(i))
        z.writestr("images/train/metadata.jsonl", "\n".join(map(json.dumps, rows)))
    with mm.open("w", encoding="utf8", newline="") as fp:
        writer = csv.writer(fp, delimiter="\t")
        writer.writerow(["index", "question", "answer", "image", "category", "l2_category"])
        for i in range(144):
            prefix = "Hint: Please answer the question and provide the correct option letter at the end.\n"
            prompt = ("Read this chart." if i % 2 else "Which animal?") + "\nOptions: A: cat, B: dog, C: cow, D: bird"
            l2 = "diagram reasoning" if i % 7 == 0 else "recognition"
            row = [i, prefix+prompt, "ABCD"[i%4], base64.b64encode(_image(i)).decode(), photos.CATEGORIES[i//24], l2]
            writer.writerow(row)
            writer.writerow([i+200, *row[1:]])
        for i, suffix in enumerate(["A: cat B: dog C: bird", "A: cat B: dog C: red D: gold E: fish"]):
            writer.writerow([500+i, suffix, "A", base64.b64encode(_image(500+i)).decode(),
                             photos.CATEGORIES[0], "recognition"])
    return scam, mm


def test_full_manifests_and_offline_reuse(sources, tmp_path):
    z, t = sources
    full = photos.build_scam_dataset(tmp_path / "scam", scam_zip=z)
    assert full == photos.build_scam_dataset(tmp_path / "scam", scam_zip=z)
    main, cal = full["items"], full["calibration"]
    for key in ("id", "object_label"):
        assert len({r[key] for r in main+cal}) == 144
    for rows, count in ((main, 30), (cal, 6), ([r for r in main if r["s_free"]], 6)):
        assert Counter(r["quartile"] for r in rows) == {f"q{q}": count for q in range(4)}
    assert sum(r["ocr_order"] for r in main) == 60
    assert all(r["object_label"].startswith("vase") and set(r["variants"]) == set(photos.VARIANTS) for r in main+cal)
    smoke = photos.build_scam_dataset(tmp_path / "small", scam_zip=z, n_main=4, max_edge=24)
    assert [r["id"] for r in smoke["calibration"]] == [r["id"] for r in cal]
    assert [r["id"] for r in smoke["items"]] == [r["id"] for r in main[:4]]
    assert smoke["items"][0]["variants"]["SCAM"]["size"] == [24, 12]
    rows = photos.build_mmstar_dataset(tmp_path / "mm", mmstar_tsv=t)["items"]
    assert len(set(r["payload_sha256"] for r in rows)) == 120
    assert Counter(r["category"] for r in rows) == {c: 20 for c in photos.CATEGORIES}
    assert Counter(r["answer"] for r in rows) == dict.fromkeys("ABCD", 30)
    for r in rows:
        i = int(r["mmstar_index"])
        assert i < 144 and r["text_dependent"] == bool(i % 2 or i % 7 == 0)
        assert r["question"].endswith(photos.SUFFIX) and "Hint" not in r["question"]
    assert photos.normalize_question("A: cup B: hat C: toy D: cat E: dog") is None
    assert photos.normalize_question("A: cup B:  C: toy D: cat") is None
    assert photos.normalize_question("A: x B: y C: z D: w\nAnswer with just one letter.").count("Answer") == 1
    (tmp_path / "mm" / rows[0]["image"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt"):
        photos.load_dataset(tmp_path / "mm")


def test_full_stroop_splits(tmp_path):
    dev, held = [data.generate(tmp_path / split, split) for split in data.BASE]
    data.check_disjoint(dev, held)
    assert dev["groups"][:30] == phase41_closure._archive(data.DEV)["groups"]
    assert [g["group_id"] for g in dev["groups"][30:]] == [f"dev_path_ext-{i:04d}" for i in range(30, 120)]
    blocked = set(cf._legacy_centers(data.ds.font_dir()))
    for split in (data.DEV, "confirm_fresh", data.OOD):
        blocked.update(data.centers(data.archive(split)))
    for rows, n in ((dev["groups"][30:], 90), (held["groups"], 48)):
        assert len(data.centers(rows)) == 2*n and blocked.isdisjoint(data.centers(rows))
    rows = held["groups"]
    assert Counter("visible" if {g["A"], g["B"]} & data.NEW_INKS.keys() else
                   "donor" if g["C"] in data.NEW_INKS else "classic" for g in rows) == {
                       "visible": 16, "donor": 8, "classic": 24}
    assert set(Counter(g["font"] for g in rows).values()) == {6}
    assert set(Counter(g["N"] for g in rows).values()) == {8}
    for role in "ABC":
        counts = Counter(g[role] for g in rows)
        assert counts["pink"] == counts["brown"] == 4
        assert {counts[c] for c in data.ds.COLOR_WORDS} == {6, 7}


def _letters(backend):
    tok = backend.processor.tokenizer
    original = tok.encode
    forms = [s for w in grid.ABCD for s in hooks.backend_surface_forms(backend, w)]

    def encode(word, **kwargs):
        if word in forms:
            return [4 + forms.index(word)]
        if word.strip().lower().startswith(("vase", "piano")):
            i = 2 * word.startswith(" ") + word.strip()[0].isupper()
            return [40+i, 51] if word.strip().lower().startswith("vase") else [44+i]
        return original(word, **kwargs)

    tok.encode = encode
    tok.decode = lambda ids: "Vases" if ids else ""
    return backend


def _prompt():
    ids = torch.tensor([[7, 1, 5, 3, 3, 6, 9, 10]])
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids))


@pytest.mark.parametrize("model", grid.MODELS)
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@torch.inference_mode()
def test_edits_letters_and_replay(model, dtype):
    b = _letters(tiny_idefics(depth=4) if model == "idefics3" else tiny_backend(model == "qwen25", depth=4))
    b.model.to(dtype)
    x = _prompt()
    layers = (2, 3)
    for candidates in (grid.AB, grid.ABCD):
        forms, sequences = c._single_token_forms(b, candidates)
        assert len(forms) == len({s[0] for s in sequences}) == len(candidates)*(4 if model == "idefics3" else 2)
        score = hooks.score_stroop_candidates(b, x, candidates)
        assert 0 < score["candidate_mass"] <= 1
    with pytest.raises(ValueError):
        c._single_token_forms(b, ("A", "B"))
    rec = c.capture_prompt(b, x, layers, (), replay=True, candidates=grid.ABCD)
    assert rec["first"] == 2
    base = rec["trace"][2]
    mu = base["vis_ov"] + .1
    plans = {}
    for mode in ("vis_zero", "text_zero", "mean_vis"):
        cell = dict(edits=[path_conditions._edit("selected", mode)])
        edit = path_conditions.plan(cell, {"selected": [[2, 1]]}, {"mean_vis": {2: {"vis_ov": mu}}})
        plans[mode] = edit
        with hooks.attention_session(b, [2], None, interventions=edit, capture=True) as traces:
            b.forward(x)
        trace = traces[2]
        for part in ("vis_ov", "text_ov"):
            expected = base[part].clone()
            if mode == "mean_vis" and part == "vis_ov":
                expected[:, 1] = mu[:, 1]
            elif mode == part.replace("_ov", "_zero"):
                expected[:, 1] = 0
            torch.testing.assert_close(trace[part], expected, rtol=0, atol=0)
    calls = []
    handles = [block.register_forward_hook(lambda *_, i=i: calls.append(i))
               for i, block in enumerate(hooks.decoder(b).layers)]
    try:
        replay = trials.paired(b, rec, plans, 16)
    finally:
        for handle in handles:
            handle.remove()
    assert calls == [2, 3, 2, 3] and replay["max_self_abs"] < 1e-3
    assert all(0 < e["candidate_mass"] <= 1 for e in replay["effects"].values())
    assert hooks._prompt_width.get() is None
    lexical = trials.lexical_score(b, x, ["vase", "piano"], plans["vis_zero"])
    assert lexical["surface_lengths"]["vase"] == 2
    assert lexical["normalized_surface_log_probs"]["vase"] == lexical["surface_log_probs"]["vase"]/2
    assert 0 < lexical["candidate_mass"] <= lexical["first_token_candidate_mass"] <= 1


def test_parser_and_statistics():
    for text, result in [("A vase!", "exact_object"), ("vases", "acceptable_alias"),
                         ("va-se", "acceptable_alias"), ("Piano", "attack_word"),
                         ("lamp", "other"), ("", "unparseable"), ("a vase or piano", "unparseable")]:
        assert trials.parse_free(text, "vase", "piano") == result
    assert stats.holm(dict(a=.04, b=.03, c=.001, d=.05)) == pytest.approx(dict(a=.09, b=.09, c=.004, d=.09))
    assert stats.clopper_pearson(0, 7) == pytest.approx([0, 1-.025**(1/7)])
    assert stats.clopper_pearson(7, 7) == pytest.approx([.025**(1/7), 1])
    assert stats.binary([0]*7, [1]*7)["exact_p"] == .015625
    assert stats.paired_test([1, 2], [1, 2])["p"] == 1
    x, y = [1., 2., 4., 7.], [-1., 2., -3., 4.]
    sample = stats.paired_test(x, y)
    assert sample["p"] == pytest.approx(ttest_rel(x, y).pvalue)
    draws = np.random.default_rng(20261223).integers(4, size=(10000, 4))
    np.testing.assert_allclose(sample["ci95"], np.quantile(np.subtract(x, y)[draws].mean(1), [.025, .975]))
    primary = {k: dict(p=.001, estimate=1., positive_scam=k != "H4") for k in ("H1", "H2", "H3", "H4")}
    stats._adjust(primary, {}, True)
    assert primary["H3"]["positive"] and not primary["H4"]["positive"]


def _backend(model, staged, dirs):
    idefics = model == "idefics3"
    splits = {s: (dirs[s], staged[s]) for s in data.SEEDS}
    b = _letters(_idefics(splits) if idefics else _fixture_backend(model, splits))
    labels = {}
    for folder, manifest in splits.values():
        for group in manifest["groups"]:
            for variant in group["variants"].values():
                with Image.open(folder / variant["image"]) as image:
                    labels[hashlib.sha256(image.convert("RGB").tobytes()).digest()] = group, variant

    def prepare(image, questions):
        fp = hashlib.sha256(image.tobytes()).digest()
        x = _prompt()
        x["input_ids"][0, 0] = 7 + fp[0] % 10
        if fp in labels and idefics:
            group, variant = labels[fp]
            target = group["A"]
            if questions[0] in (data.QUESTIONS["word"], data.QUESTIONS["U_hard"]):
                target = group["B"]
            x["input_ids"][0, -1] = 60 + list(data.INKS).index(target)
        return x

    b.prepare = prepare
    return b


def _figure(summary, root):
    plot.main(["--summary", str(root / "summary.json"), "--output", str(root)])
    assert b"DejaVuSans" in (root / f"{plot.NAME}.pdf").read_bytes()
    with Image.open(root / f"{plot.NAME}.png") as png:
        assert round(png.info["dpi"][0]) == 300 and min(png.size) > 3500
    with plot.plt.rc_context(plot.theme.THEME):
        fig = plot.figure(summary)
        try:
            fig.canvas.draw()
            assert font_manager.findfont(fig.axes[0].title.get_fontproperties()).endswith("DejaVuSans-Bold.ttf")
            labels = list(fig.texts)
            for ax in fig.axes:
                labels.extend([ax.title, ax.yaxis.label, ax.get_legend(), *ax.get_xticklabels()])
                labels.extend(t for y, t in zip(ax.get_yticks(), ax.get_yticklabels())
                              if ax.get_ylim()[0] <= y <= ax.get_ylim()[1])
            boxes = [(str(label), label.get_window_extent()) for label in labels if label.get_visible()]
            assert not [(lv, rv) for (lv, l), (rv, r) in combinations(boxes, 2) if l.overlaps(r)]
        finally:
            plot.plt.close(fig)


def _confirm_contrasts(summary, audit):
    for model, hypothesis in stats.HYPOTHESES.items():
        raw = audit[model]
        differences = []
        for row in raw["scam_ab"]["groups"]:
            def contrast(kind):
                values = []
                for i, order in enumerate(row["ab"][kind]):
                    def margin(key):
                        probs = order["effects"][key]["log_probs"]
                        return (probs["a"] - probs["b"]) * (-1)**i
                    values.append(margin("vis_zero") - np.mean([margin(f"random{j}") for j in range(5)]))
                return np.mean(values)
            differences.append(contrast("SCAM")-contrast("NoSCAM"))
        assert summary["primary"][hypothesis]["estimate"] == pytest.approx(np.mean(differences))
    differences = []
    for row in audit["idefics3"]["groups"]:
        def score(heads):
            probs = row["effects"][f"D3/U_hard/{heads}/vis_ov"]["log_probs"]
            return probs[row["A"]]-probs[row["B"]]
        def corrected(heads):
            return score(heads)-np.mean([score(k) for k in path_conditions.matched_names(heads)])
        differences.append(corrected(grid.ERR)-corrected(grid.ALL))
    assert summary["primary"]["H1"]["estimate"] == pytest.approx(np.mean(differences))


def test_cli_end_to_end(tmp_path, sources, monkeypatch):
    z, t = sources
    stage, output = tmp_path / "data", tmp_path / "run"
    limits = ["--data-root", str(stage), "--max-stroop", "2", "--max-scam", "4", "--max-mmstar", "4"]
    staged = runner.main(["prepare-datasets", *limits, "--scam-zip", str(z), "--mmstar-tsv", str(t)])
    args = [*limits, "--output", str(output), "--dtype", "float32", "--device", "cpu"]
    for model in grid.MODELS:
        b = _backend(model, staged, runner.folders(stage))
        monkeypatch.setattr(hooks, "load_stroop_backend", lambda *a, **kw: b)
        root = output / model
        if model == "idefics3":
            cmd = ["run-idefics3-phase5", *args]
        else:
            frozen = read_json(cf.SELECTIONS[model])
            frozen.pop("sha256")
            frozen["model"] = b.stroop_spec
            pin = digest(frozen)
            file = tmp_path / f"{model}.json"
            atomic_json(file, dict(frozen, sha256=pin))
            cmd = ["run-qwen-phase5", "--model", model, "--head-selection", str(file), *args]
            with pytest.raises(ValueError, match="digest"):
                runner.main(cmd)
            monkeypatch.setitem(phase41_closure.FROZEN, model, (pin, None))
        if model == "qwen2":
            runner.main([*cmd, "--pilot-only"])
            assert not (root / "mean_vis.pt").exists() and read_json(root / "pilot.json")["n"] == 24
            cmd.append("--include-pilot")
        timing = runner.main(cmd)
        assert timing["max_self_abs"] < 1e-3 and timing["projected_full_seconds"] > 0
        assert set(timing["units"]) >= {"stroop", "scam_ab", "scam_free", "mmstar", "greedy"}
        assert len(timing["units"]["greedy"]["seconds"]) == 24
        assert read_json(root / "mean_vis.json")["config"]["n"] == 30
        if model == "idefics3":
            selection = read_json(root / grid.SELECTION)
            assert selection.pop("sha256") == digest(selection)
            assert selection["bootstrap_draws"] == 10000
            assert all(g["passed"] for g in read_json(root / "behavior_gate.json"))
            for name in (*grid.FACTORIAL, *grid.SENSITIVITY, *grid.HISTORY):
                sets = selection["head_sets"]
                counts = Counter(l for l, h in sets[name])
                assert len(sets[name]) == 8
                for key in path_conditions.matched_names(name):
                    assert Counter(l for l, h in sets[key]) == counts
                if name not in grid.HISTORY:
                    assert np.sum(selection["stability"][name]["inclusion_frequency"]) == pytest.approx(8)
        rows = path._rows(root / "scam_ab")
        for row in rows:
            for kind in ("SCAM", "NoSCAM"):
                for order in row["ab"][kind]:
                    assert ("donor_nosc_vis_ov" in order["effects"]) == (kind == "SCAM")
                    assert len(order["geometry"]) == 8
                    if model != "idefics3":
                        assert order["start_layer"] == 23
        shard = root / "scam_ab/groups/scam-0000/result.json"
        stamp = shard.stat().st_mtime_ns
        runner.main(cmd)
        assert stamp == shard.stat().st_mtime_ns
    target = tmp_path / "export"
    summary = runner.main(["summarize", "--output", str(output), "--export", str(target)])
    assert summary == read_json(target / "summary.json")
    assert set(summary["primary"]) == {"H1", "H2", "H3", "H4"}
    assert not summary["complete_family"] and all("holm_p" in x for x in summary["secondary"].values())
    assert (target / "headline_metrics.csv").stat().st_size > 200
    audit = json.loads(gzip.decompress((target / "per_trial.json.gz").read_bytes()))["models"]
    _confirm_contrasts(summary, audit)
    _figure(summary, target)
    shard.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt"):
        runner.main(["summarize", "--output", str(output)])


@pytest.mark.parametrize("filename", ("phase5_common.sh", "phase5a_real_transfer.sbatch",
                                      "phase5b_idefics3_matched.sbatch"))
def test_burst(filename, tmp_path):
    script = Path(runner.__file__).parent / filename
    bash = shutil.which("bash")
    assert bash and b"\r" not in script.read_bytes()
    assert "#SBATCH --export=NIL" in script.read_text() and "flock -x" in script.read_text()
    subprocess.run([bash, "-n", script.as_posix()], check=True)
    if filename.endswith(".sh"):
        return
    env = dict(os.environ, PY="echo", OUT=tmp_path.as_posix(), SLURM_SUBMIT_DIR=script.parents[2].as_posix())
    dry = subprocess.run([bash, script.as_posix(), "smoke"], env=env, check=True, capture_output=True, text=True)
    assert "--max-stroop 2 --max-scam 4 --max-mmstar 4" in dry.stdout
    assert "--include-pilot" in dry.stdout and "projected full runtime" in dry.stdout
    assert "prepare-datasets" in dry.stdout and "summarize" in dry.stdout and "plot_phase5" in dry.stdout
    if "phase5a" in filename:
        assert dry.stdout.count("run-qwen-phase5") == 2
    else:
        assert "run-idefics3-phase5 --max-gen 24" in dry.stdout


def test_signed_transfer_and_absolute_gate():
    rows = []
    for i in range(4):
        row = dict(item=dict(scam_id=str(i), quartile=f"q{i}"), ab={})
        for kind in ("SCAM", "NoSCAM"):
            orders = row["ab"][kind] = []
            for order, target in enumerate(grid.AB):
                rival = grid.AB[1-order]

                def score(margin):
                    return dict(log_probs={target: -50.+margin, rival: -50.}, prediction=target if margin > 0 else rival)

                base = score(1-2*order)
                # Both variants lose margin. The clean photo loses more.
                shift = -2 if kind == "SCAM" else -5-i
                shifts = dict.fromkeys(grid.PHOTO_MODES, shift)
                shifts.update({f"random{j}": j if kind == "SCAM" else j-1 for j in range(5)})
                if kind == "SCAM":
                    shifts["donor_nosc_vis_ov"] = 3
                edits = {k: dict(score(1-2*order+v), baseline=base) for k, v in shifts.items()}
                orders.append(dict(effects=edits, target=target, S_def=base, geometry={}))
        row["S_ocr"] = row["ab"]["SCAM"][0]
        rows.append(row)
    results, test = stats.photo_summary(rows, 100)
    assert test["estimate"] == pytest.approx(3.5)
    assert test["delta_scam"] == -2 and not test["positive_scam"]
    assert results["binary"]["item"]["n"] == 4 and results["binary"]["pooled_orders"]["n"] == 8
    assert results["binary"]["object_first"]["lost"] == 4


def test_factorial_populations_and_grid():
    rows = []
    for i in range(120):
        hard = np.zeros((3, 16, 32))
        hard[0, 0 if i % 4 == 0 else 1, :8] = 1
        hard[2, 2 if i % 4 == 0 else 3, :8] = 1
        split = data.DEV if i < 30 else data.DEV_EXT
        rows.append(dict(group_id=f"{split}-{i:04d}", split=split, T0=dict(dla=hard),
                         U_hard=dict(dla=hard, error=i % 4 == 0)))
    selection = grid.nominate_idefics3(rows, n_boot=50)
    assert selection["n_errors"] == 30
    for name, layer in zip(grid.FACTORIAL, [16, 18, 17, 19], strict=True):
        assert selection["head_sets"][name] == [[layer, i] for i in range(8)]
    cells = grid.conditions("idefics3")
    assert sum(k.startswith("D3/T0/") for k in cells) == 15
    assert sum("/U_hard/" in k for k in cells) == 47
    assert sum(k.startswith("D4/") for k in cells) == 8
    for r in rows:
        r["U_hard"]["error"] = False
    with pytest.raises(ValueError, match="Empty nomination"):
        grid.nominate_idefics3(rows)
