import numpy as np
import pytest
from PIL import Image
from experiments.visual_binding.dataset import generate, load_dataset, HELDOUT, queries
from experiments.visual_binding.model import visual_geometry
from experiments.visual_binding.patch import make_pairs


def test_paired_dataset_and_composition_exclusion(tmp_path):
    data = generate(tmp_path, groups=40, size=56, seed=8)
    assert generate(tmp_path, groups=40, size=56, seed=8) == data
    assert load_dataset(tmp_path) == data
    splits = {}
    for group in data["groups"]:
        splits[group["split"]] = splits.get(group["split"], 0)+1
        scenes = {s["variant"]: s for s in group["scenes"]}
        base = scenes["base"]["objects"]
        assert scenes["position_swap"]["objects"] == base[::-1]
        edited = group["edited_side"]
        assert scenes["target_recolor"]["objects"][1-edited] == base[1-edited]
        assert scenes["repeated_color"]["objects"][0]["color"] == scenes["repeated_color"]["objects"][1]["color"]
        assert scenes["nonrepeated_recolor"]["objects"][edited] == base[edited]
        contains = any((o["color"], o["shape"]) in HELDOUT for s in group["scenes"] for o in s["objects"])
        assert contains == (group["split"] == "test_composition")
        for scene in group["scenes"]:
            assert len(scene["queries"]) == 8
            for q in scene["queries"]:
                obj = scene["objects"][q["target_side"]]
                expected = obj["shape"] if q["family"] == "position_shape" else ("left", "right")[q["target_side"]] if q["family"] == "shape_position" else obj["color"]
                assert q["answer"] == expected
            assert Image.open(tmp_path / scene["image"]).size == (56, 56)
    assert splits == {"train": 24, "validation": 8, "test_iid": 4, "test_composition": 4}
    first = data["groups"][0]["scenes"][0]
    (tmp_path / first["image"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Image changed"):
        load_dataset(tmp_path)


def test_geometry_respects_merge_order():
    objects = [{"shape": "circle", "color": "red"}, {"shape": "square", "color": "blue"}]
    geometry = visual_geometry([1, 32, 32], 2, 448, objects, .12)
    assert geometry["raw_yx"][:8].tolist() == [[0,0],[0,1],[1,0],[1,1],[0,2],[0,3],[1,2],[1,3]]
    assert geometry["merged_yx"][:3].tolist() == [[0,0],[0,1],[0,2]]
    for grid in ("raw", "merged"):
        coverage = geometry[f"{grid}_coverage"]
        assert np.all(coverage.sum(1) > 0)
        assert np.all(coverage[np.arange(2), geometry[f"{grid}_centers"]] == 1)
        assert np.all((coverage[0] * coverage[1]) == 0)


def test_patch_pairs_are_disjoint_within_split(tmp_path):
    data = generate(tmp_path, groups=200, size=56)
    image_hashes = [s["image_sha256"] for g in data["groups"] for s in g["scenes"]]
    assert len(set(image_hashes)) == len(image_hashes)
    train_objects = [o for g in data["groups"] if g["split"] == "train" for s in g["scenes"] for o in s["objects"]]
    from experiments.visual_binding.dataset import SHAPES, COLORS
    assert {o["shape"] for o in train_objects} == set(SHAPES)
    assert {o["color"] for o in train_objects} == set(COLORS)
    plan = make_pairs(data, per_split=10)
    groups = {g["group_id"]: g for g in data["groups"]}
    assert len(plan["pairs"]) + 2*len(plan["excluded"]) == 80
    for excluded in plan["excluded"]:
        shapes = {o["shape"] for o in groups[excluded["group_id"]]["scenes"][0]["objects"]}
        assert all(shapes.intersection(o["shape"] for o in g["scenes"][0]["objects"])
                   for g in data["groups"] if g["split"] == excluded["split"])
    for pair in plan["pairs"]:
        receiver, donor = groups[pair["receiver"]], groups[pair["donor"]]
        assert receiver["split"] == donor["split"] == groups[pair["random_donor"]]["split"]
        a = {o["shape"] for o in receiver["scenes"][0]["objects"]}
        b = {o["shape"] for o in donor["scenes"][0]["objects"]}
        assert not a & b
        assert pair["receiver_side"] != pair["donor_side"]


def test_pixel_preprocessing_order_matches_coordinate_map(tiny_backend):
    image = np.zeros((56,56,3), dtype=np.uint8)
    for y in range(4):
        for x in range(4):
            image[y*14:(y+1)*14,x*14:(x+1)*14] = y*4+x
    batch = tiny_backend.processor.image_processor(images=Image.fromarray(image), do_rescale=False, do_normalize=False, return_tensors="np")
    objects = [{"shape":"circle","color":"red"}, {"shape":"square","color":"blue"}]
    coords = visual_geometry(batch["image_grid_thw"][0], 2, 56, objects, .12)["raw_yx"]
    np.testing.assert_allclose(batch["pixel_values"].mean(axis=1), coords[:,0]*4+coords[:,1])


def test_pairing_keeps_query_referent_fixed_under_swap():
    from experiments.visual_binding.analyze import corresponding_query
    base = [{"shape":"circle","color":"red"}, {"shape":"square","color":"blue"}]
    for query in queries(base[::-1]):
        before = corresponding_query(queries(base), query)
        assert before["question"] == query["question"]
        if query["family"] == "shape_position":
            assert before["answer"] != query["answer"]
        if query["family"] == "shape_color":
            assert before["answer"] == query["answer"]
