"""Check Stroop split design, rendering, and dataset integrity."""

from collections import Counter
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageColor

from experiments.stroop import dataset


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.output = cls.root / "stimuli"
        cls.manifest = dataset.generate(cls.output)

    def test_split_plans(self):
        directory = dataset.font_dir()
        expected = {
            "dev": (132, dataset.TRAIN_FONTS, dataset.NEUTRAL_DEV),
            "test_iid": (54, dataset.TRAIN_FONTS, dataset.NEUTRAL_TEST),
            "test_font": (54, dataset.HELDOUT_FONTS, dataset.NEUTRAL_TEST),
            "sae_train": (780, dataset.TRAIN_FONTS, dataset.NEUTRAL_DEV + dataset.NEUTRAL_TEST),
        }
        self.assertEqual(Counter(group["split"] for group in self.manifest["groups"]),
                         {split: expected[split][0] for split in dataset.DEFAULT_SPLITS})
        dev = dataset.plan_groups("dev", 20261202, 448, directory)
        for split in ("sae_train", "test_font", "test_iid", "dev"):
            with self.subTest(split=split):
                count, fonts, neutral_words = expected[split]
                groups = dataset.plan_groups(split, 20261202, 448, directory)
                self.assertEqual(len(groups), count)
                self.assertEqual({group["font"] for group in groups}, set(fonts))
                self.assertEqual({group["word"] for group in groups},
                                 set(dataset.COLOR_WORDS + neutral_words + (dataset.LETTERS,)))
                if split == "dev":
                    self.assertEqual(groups, dev)

        rendered_dev = [group for group in self.manifest["groups"] if group["split"] == "dev"]
        self.assertEqual([{key: group[key] for key in dev[0]} for group in rendered_dev], dev)

    def test_mask_and_variant_pixels(self):
        size = self.manifest["config"]["size"]
        for group in self.manifest["groups"]:
            with self.subTest(group=group["group_id"]):
                self.assertEqual(group["mask"], f"masks/{group['group_id']}.png")
                with Image.open(self.output / group["mask"]) as mask:
                    self.assertEqual(mask.mode, "L")
                    self.assertEqual(mask.size, (size, size))
                    self.assertEqual(list(mask.getbbox()), group["ink_bbox"])
                    alpha = np.array(mask)
                left, top, right, bottom = group["ink_bbox"]
                self.assertTrue(28 <= left < right <= size - 28)
                self.assertTrue(28 <= top < bottom <= size - 28)
                self.assertTrue(0.30 <= (right - left) / size <= 0.70)
                outside, opaque = alpha == 0, alpha == 255
                self.assertTrue(outside.any())
                self.assertTrue(opaque.any())
                background = ImageColor.getrgb(group["background"])
                for variant in group["variants"]:
                    with Image.open(self.output / variant["image"]) as image:
                        self.assertEqual(image.mode, "RGB")
                        self.assertEqual(image.size, (size, size))
                        pixels = np.array(image)
                    ink = ImageColor.getrgb(variant["ink_hex"])
                    self.assertTrue(np.all(pixels[outside] == background), variant["image"])
                    self.assertTrue(np.all(pixels[opaque] == ink), variant["image"])

    def test_conditions_and_answers(self):
        counts = Counter()
        for group in self.manifest["groups"]:
            with self.subTest(group=group["group_id"]):
                kind = group["word_type"]
                word = group["word"]
                variants = group["variants"]
                self.assertEqual(tuple(variant["variant"] for variant in variants), dataset.VARIANTS)
                conditions = Counter(variant["condition"] for variant in variants)
                expected = {"congruent": 1, "incongruent": 5} if kind == "color" else {kind: 6}
                self.assertEqual(conditions, {"black": 1, **expected})
                if kind == "letters":
                    self.assertEqual(word, dataset.LETTERS)
                    self.assertRegex(group["text"], r"^x{3,6}$")
                else:
                    self.assertEqual(group["text"], word)
                for variant in variants:
                    ink = variant["variant"]
                    self.assertEqual(variant["ink"], ink)
                    self.assertEqual(variant["ink_answer"], None if ink == "black" else ink)
                    self.assertEqual(variant["word_answer"], None if kind == "letters" else word)
                    self.assertEqual(variant["ink_hex"], dataset.BLACK if ink == "black" else dataset.INKS[ink])
                    if kind == "color" and ink != "black":
                        self.assertEqual(variant["condition"], "congruent" if ink == word else "incongruent")
                counts[f"{group['split']}/{kind}/{group['font']}"] += 1
        self.assertEqual(self.manifest["balance_counts"], dict(sorted(counts.items())))

    def test_regeneration(self):
        self.assertEqual(dataset.generate(self.output), self.manifest)
        with self.assertRaisesRegex(ValueError, "different configuration"):
            dataset.generate(self.output, seed=20261203)
        with tempfile.TemporaryDirectory(dir=self.root) as second:
            regenerated = dataset.generate(second)
            self.assertEqual(regenerated["dataset_id"], self.manifest["dataset_id"])
            self.assertEqual((Path(second) / "manifest.json").read_bytes(),
                             (self.output / "manifest.json").read_bytes())

    def test_hash_verification(self):
        group = self.manifest["groups"][0]
        for relative_path in (group["variants"][0]["image"], group["mask"], "manifest.json"):
            with self.subTest(path=relative_path):
                path = self.output / relative_path
                original = path.read_bytes()
                try:
                    changed = original
                    if relative_path == "manifest.json":
                        changed = changed.replace(b'"seed": 20261202', b'"seed": 20261203')
                    else:
                        changed += b"changed"
                    path.write_bytes(changed)
                    with self.assertRaises(ValueError) as error:
                        dataset.load_dataset(self.output)
                    self.assertIn(relative_path, str(error.exception))
                    if relative_path != "manifest.json":
                        self.assertEqual(dataset.load_dataset(self.output, verify_images=False), self.manifest)
                finally:
                    path.write_bytes(original)

    def test_missing_font(self):
        directory = self.root / "empty_fonts"
        directory.mkdir()
        with self.assertRaises(FileNotFoundError) as error:
            dataset.font_files(directory)
        self.assertIn(dataset.TRAIN_FONTS[0], str(error.exception))
        self.assertIn(str(directory), str(error.exception))

    def test_invalid_size_and_splits(self):
        for arguments in ({"size": 196}, {"size": 225}, {"splits": ("unknown",)},
                          {"splits": ("dev", "dev")}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                dataset.generate(self.root / "invalid", **arguments)

    def test_contact_sheet(self):
        thumb = self.manifest["config"]["size"] // 2
        with Image.open(self.output / "contact_sheet.png") as sheet:
            self.assertEqual(sheet.size, (7 * thumb, 9 * (thumb + 24)))


if __name__ == "__main__":
    unittest.main()
