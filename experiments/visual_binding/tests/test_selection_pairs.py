import hashlib
import io
from itertools import permutations

import pytest
from PIL import Image

from experiments.visual_binding.dataset import SHAPES, render
from experiments.visual_binding.selection_pairs import (
    BACKGROUNDS, RADII, generate_pairs, load_pairs, main, split_triples,
)


def test_split_triples_disjoint_and_balanced():
    splits = split_triples(3)
    dev, test = splits["dev"], splits["test"]
    all_triples = set(permutations(SHAPES, 3))
    assert len(dev) == len(test) == 60
    assert set(dev).isdisjoint(test)
    assert set(dev) | set(test) == all_triples
    for role_index in range(3):
        for shape in SHAPES:
            dev_count = sum(triple[role_index] == shape for triple in dev)
            test_count = sum(triple[role_index] == shape for triple in test)
            assert abs(dev_count - test_count) <= 4


def test_generate_deterministic_and_valid(tmp_path):
    manifest_a = generate_pairs(tmp_path / "a", 6, 6, seed=3, size=56)
    manifest_b = generate_pairs(tmp_path / "b", 6, 6, seed=3, size=56)
    assert manifest_a == manifest_b
    for group_a, group_b in zip(manifest_a["groups"], manifest_b["groups"]):
        assert len({obj["shape"] for obj in group_a["donor"]["objects"] +
                    group_a["receiver"]["objects"]}) == 4
        candidates = group_a["candidates"]
        assert (candidates["original"], candidates["transfer"], candidates["content"]) == (
            group_a["receiver"]["objects"][0]["shape"],
            group_a["receiver"]["objects"][1]["shape"],
            group_a["donor"]["objects"][1]["shape"])
        assert len({candidates[key] for key in ("original", "transfer", "content")}) == 3
        assert group_a["radius"] in RADII
        assert group_a["background"] in BACKGROUNDS
        for role in ("donor", "receiver"):
            buffer = io.BytesIO()
            render(group_a[role]["objects"], 56, group_a["radius"],
                   group_a["background"]).save(buffer, format="PNG")
            assert hashlib.sha256(buffer.getvalue()).hexdigest() == group_a[role]["image_sha256"]
            image_a = (tmp_path / "a" / group_a[role]["image"]).read_bytes()
            image_b = (tmp_path / "b" / group_b[role]["image"]).read_bytes()
            assert image_a == image_b
            with Image.open(io.BytesIO(image_a)) as image:
                assert image.size == (56, 56)
        queries_by_role = {(query["role"], query["template"]): query
                           for query in group_a["queries"]}
        assert {query["template"] for query in group_a["queries"]} == {0, 1}
        for template in (0, 1):
            assert queries_by_role[("donor", template)]["answer"] == candidates["content"]
            assert "right" in queries_by_role[("donor", template)]["question"]
            assert queries_by_role[("receiver", template)]["answer"] == candidates["original"]
            assert "left" in queries_by_role[("receiver", template)]["question"]


def test_test_triples_unseen_in_dev(tmp_path):
    manifest = generate_pairs(tmp_path / "pairs", 8, 8, seed=4, size=56)
    assert set(map(tuple, manifest["triples"]["dev"])).isdisjoint(
        map(tuple, manifest["triples"]["test"]))
    dev_triples = {(g["candidates"]["content"], g["candidates"]["original"],
                    g["candidates"]["transfer"])
                   for g in manifest["groups"] if g["split"] == "dev"}
    test_triples = {(g["candidates"]["content"], g["candidates"]["original"],
                     g["candidates"]["transfer"])
                    for g in manifest["groups"] if g["split"] == "test"}
    assert dev_triples.isdisjoint(test_triples)


def test_existing_dataset_checks(tmp_path):
    output = tmp_path / "pairs"
    manifest = generate_pairs(output, 4, 4, seed=5, size=56)
    assert generate_pairs(output, 4, 4, seed=5, size=56) == manifest
    with pytest.raises(ValueError, match="different configuration"):
        generate_pairs(output, 4, 4, seed=6, size=56)
    image_path = output / manifest["groups"][0]["donor"]["image"]
    image_path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Image changed"):
        load_pairs(output)


def test_cli_small(tmp_path):
    output = tmp_path / "cli"
    main(["--output", str(output), "--dev-groups", "4", "--test-groups", "4",
          "--seed", "5", "--size", "56"])
    manifest = load_pairs(output)
    assert len(manifest["groups"]) == 8
    assert len(list((output / "images").glob("*.png"))) == 16


def test_zero_test_groups(tmp_path):
    output = tmp_path / "pairs"
    manifest = generate_pairs(output, 3, 0, seed=2, size=56)
    assert len(manifest["groups"]) == 3
    assert all(group["split"] == "dev" for group in manifest["groups"])
    assert load_pairs(output) == manifest
    with pytest.raises(ValueError):
        generate_pairs(tmp_path / "x", 0, 1, size=56)
