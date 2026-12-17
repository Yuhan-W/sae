"""Test the affordance plan and render only the development split."""

from collections import Counter
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from experiments.affordance import dataset
from experiments.visual_binding.common import digest


class PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = {split: dataset.plan_groups(split) for split in dataset.DEFAULT_SPLITS}

    def assert_balanced(self, values, levels):
        counts = Counter(values)
        self.assertEqual(set(counts), set(levels))
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_counts_balance_and_determinism(self):
        for split, groups in self.plans.items():
            with self.subTest(split=split):
                _, replicates = dataset.SPLITS[split]
                self.assertEqual(len(groups), 15 * replicates)
                self.assertEqual(digest(groups), digest(dataset.plan_groups(split)))
                for cell, values in enumerate(dataset.CELLS):
                    rows = [row for row in groups if row["cell"] == cell]
                    self.assertEqual(len(rows), replicates)
                    for disagree in (False, True):
                        stratum = [row for row in rows if row["disagree"] == disagree]
                        self.assertEqual(len(stratum), replicates // 2)
                        for row in stratum:
                            self.assertEqual((row["L0"], row["m0"]), values)
                            self.assertEqual(row["replicate"] % 2 == 1, disagree)
                        if replicates == 4:
                            self.assert_balanced((row["sx"] for row in stratum), (-1, 1))
                            self.assert_balanced((row["inner_width"] for row in stratum), dataset.INNER_WIDTHS)
                ordinary = [row for row in groups if not row["disagree"]]
                disagreement = [row for row in groups if row["disagree"]]
                for field, levels in (("button_fill", dataset.BUTTON_FILLS), ("arm_fill", dataset.ARM_FILLS),
                                      ("background", dataset.BACKGROUNDS), ("sy", (-1, 1)), ("rot_sign", (-1, 1))):
                    self.assert_balanced((row[field] for row in groups), levels)
                self.assert_balanced((row["ordinary_bearing"] for row in ordinary), dataset.ORDINARY_BEARINGS)
                self.assert_balanced((row["disagree_dx"] for row in disagreement), dataset.DISAGREE_DX)
                if replicates == 2:
                    for rows in (ordinary, disagreement):
                        self.assert_balanced((row["sx"] for row in rows), (-1, 1))
                        self.assert_balanced((row["inner_width"] for row in rows), dataset.INNER_WIDTHS)
                if split in ("test_iid", "test_shift"):
                    self.assert_balanced(((row["sx"], row["ox_sign"]) for row in ordinary),
                                         [(side, sign) for side in (-1, 1) for sign in (-1, 1)])
                if split == "test_shift":
                    self.assert_balanced((row["offset"][1] for row in groups), (-24, 24))

    def test_geometry_and_truth(self):
        deltas = {
            "reference": (0, 0), "radial_in": (0, -16), "radial_out": (0, 16),
            "arm_long": (16, 0), "arm_short": (-16, 0), "arc": (0, 0), "rotation": (0, 0),
            "hybrid_long_in": (16, -16), "hybrid_long_out": (16, 16),
            "hybrid_short_in": (-16, -16), "hybrid_short_out": (-16, 16),
        }
        for split, groups in self.plans.items():
            for group in groups:
                with self.subTest(group=group["group_id"]):
                    images = group["images"]
                    self.assertEqual(set(images), set(deltas))
                    ox, oy = group["offset"]
                    if split == "test_shift":
                        self.assertEqual(abs(oy), 24)
                    else:
                        self.assertIn(oy, range(-8, 9))
                    if group["disagree"]:
                        limit = (48,) if split == "test_shift" else range(36, 45)
                        self.assertIn(-group["sx"] * ox, limit)
                    elif split in ("test_iid", "test_shift"):
                        limit = (24,) if split == "test_shift" else range(4, 9)
                        self.assertIn(group["ox_sign"] * ox, limit)
                    else:
                        self.assertIn(ox, range(-8, 9))
                    for name, spec in images.items():
                        delta_length, delta_distance = deltas[name]
                        length = group["L0"] + delta_length
                        distance = group["L0"] - group["m0"] + delta_distance
                        self.assertEqual((spec["L"], spec["d"], spec["m"]), (length, distance, length - distance))
                        self.assertEqual(spec["reach"], length >= distance)
                        self.assertEqual(spec["reach_answer_pos"], "Yes" if spec["reach"] else "No")
                        self.assertEqual(spec["reach_answer_neg"], "No" if spec["reach"] else "Yes")
                        self.assertEqual(spec["pin"], [224.0 + ox, 224.0 + oy])
                        self.assertAlmostEqual(math.dist(spec["pin"], spec["button"]), distance, delta=1e-6)
                        self.assertAlmostEqual(math.dist(spec["pin"], spec["tip"]), length, delta=1e-6)
                        px, py = spec["pin"]
                        bx, by = spec["button"]
                        phi = (group["phi"] + (group["rot_sign"] * 30 if name == "rotation" else 0)) % 360
                        separation = abs((phi - math.degrees(math.atan2(by - py, bx - px)) + 180) % 360 - 180)
                        self.assertEqual(spec["phi"], phi)
                        self.assertEqual(spec["separation"], separation)
                        self.assertGreaterEqual(separation, 60)
                        self.assertLessEqual(separation, 170)
                        self.assertEqual(spec["relative_side"], "Right" if bx > px else "Left")
                        self.assertEqual(spec["image_half"], "Right" if bx >= 224 else "Left")
                        self.assertEqual(spec["half_disagrees"], spec["relative_side"] != spec["image_half"])
                        if group["disagree"]:
                            self.assertAlmostEqual(abs(bx - px), group["disagree_dx"])
                            if name != "arc":
                                self.assertTrue(spec["half_disagrees"])
                        else:
                            self.assertEqual(spec["beta"], group["ordinary_bearing"])
                    self.assertNotEqual(images["arc"]["relative_side"], images["reference"]["relative_side"])
                    for name, edit in group["edits"].items():
                        self.assertEqual(edit["delta_m"], deltas[name][0] - deltas[name][1])
                        self.assertEqual(edit["crosses_zero"], images[name]["reach"] != images["reference"]["reach"])
                    expected_donor = "arm_long" if group["m0"] in (-24, -8) else "arm_short"
                    self.assertEqual(len(group["hybrids"]), 4)
                    for name, pair in group["hybrids"].items():
                        donor = images[pair["donor"]]
                        receiver = images[pair["receiver"]]
                        self.assertEqual((pair["L_D"], pair["d_R"]), (donor["L"], receiver["d"]))
                        self.assertEqual((images[name]["L"], images[name]["d"]), (pair["L_D"], pair["d_R"]))
                        self.assertEqual(images[name]["beta"], receiver["beta"])
                        self.assertEqual(pair["donor_reach"], donor["reach"])
                        self.assertEqual(pair["receiver_reach"], receiver["reach"])
                        self.assertEqual(pair["hybrid_reach"], images[name]["reach"])
                        self.assertEqual(pair["qualifying_donor"], pair["donor"] == expected_donor)
                        if pair["qualifying_donor"]:
                            self.assertEqual(pair["hybrid_reach"], pair["receiver"] == "radial_in")


class DatasetTests(unittest.TestCase):
    def test_generate_load_and_detect_tampering(self):
        with TemporaryDirectory() as first_dir, TemporaryDirectory() as second_dir:
            first, second = Path(first_dir), Path(second_dir)
            manifest = dataset.generate(first, splits=("dev",))
            self.assertEqual(len(list((first / "images").glob("*.png"))), 330)
            self.assertEqual(len(list((first / "masks").glob("*.png"))), 990)
            self.assertEqual(manifest, dataset.load_dataset(first))
            self.assertEqual(manifest, dataset.generate(first, splits=("dev",)))
            with self.assertRaisesRegex(ValueError, "different configuration"):
                dataset.generate(first, splits=("train",))
            self.assertEqual(manifest["dataset_id"], dataset.generate(second, splits=("dev",))["dataset_id"])
            self.assertEqual(set(manifest["render_checks"]["dev"]), {"radial", "arm"})
            for summary in manifest["render_checks"]["dev"].values():
                for stats in summary.values():
                    self.assertGreater(stats["min"], 0)
                    self.assertGreaterEqual(stats["median"], stats["min"])
            with Image.open(first / "contact_sheet.png") as contact_sheet:
                self.assertEqual(contact_sheet.size, (672, 112))
            reference = manifest["groups"][0]["images"]["reference"]
            image_path = first / reference["image"]
            with Image.open(image_path) as image:
                self.assertEqual((image.mode, image.size), ("RGB", (448, 448)))
            for record in reference["masks"].values():
                with Image.open(first / record["path"]) as mask:
                    self.assertEqual((mask.mode, mask.size), ("L", (448, 448)))
                    self.assertEqual(mask.getextrema(), (0, 255))
            image_path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "file hash mismatch"):
                dataset.load_dataset(first)
            self.assertEqual(manifest, dataset.load_dataset(first, verify_images=False))


if __name__ == "__main__":
    unittest.main()
