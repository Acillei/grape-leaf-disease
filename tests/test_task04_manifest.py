import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import task04_manifest as task04


class Task04ManifestUnitTests(unittest.TestCase):
    def test_classlabel_aliases_are_canonicalized(self):
        expected = {
            "Black Rot": "Black rot",
            "Grape___Black_rot": "Black rot",
            "Esca (Black Measles)": "Esca",
            "Black Measles": "Esca",
            "Leaf Blight (Isariopsis Leaf Spot)": "Leaf blight",
            "Isariopsis Leaf Spot": "Leaf blight",
            "Healthy": "Healthy",
        }
        for source, target in expected.items():
            self.assertEqual(task04.canonical_label(source), target)

    def test_review_decisions_are_normalized(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.csv"
            path.write_text("path_a,path_b,decision\na.jpg,b.jpg,merge\n", encoding="utf-8")
            result = task04.read_review_decisions(path)
            self.assertEqual(result[(str(Path("a.jpg").resolve()), str(Path("b.jpg").resolve()))], "merge")

    def test_source_image_metadata_and_fallback_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "healthy.png"
            Image.new("RGB", (17, 23), (10, 20, 30)).save(image)
            source = root / "source.csv"
            with source.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["path", "label", "leaf_id"])
                writer.writeheader()
                writer.writerow({"path": str(image), "label": "Healthy", "leaf_id": ""})
            rows = task04.read_source(source)
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["leaf_id_fallback"])
            self.assertEqual(rows[0]["image_width"], 17)
            self.assertEqual(rows[0]["image_height"], 23)
            self.assertFalse(rows[0]["image_corrupt"])
            self.assertTrue(rows[0]["image_id"].startswith("img-"))

    def test_fallback_prefix_is_unverified_and_not_leaf_metadata(self):
        self.assertTrue(task04.is_unverified_leaf_id("fallback_abc"))
        self.assertTrue(task04.is_unverified_leaf_id("fallback:abc"))
        self.assertFalse(task04.is_unverified_leaf_id("leaf-001"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "healthy.png"
            Image.new("RGB", (4, 4), (10, 20, 30)).save(image)
            source = root / "source.csv"
            source.write_text(
                "path,label,leaf_id\n"
                f"{image},Healthy,fallback_original\n",
                encoding="utf-8",
            )
            rows = task04.read_source(source)
            self.assertTrue(rows[0]["leaf_id_fallback"])

    def test_contact_sheet_is_paginated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "one.png"
            Image.new("RGB", (8, 8), (255, 0, 0)).save(image)
            pairs = [{"path_a": str(image), "path_b": str(image), "hamming": 5} for _ in range(51)]
            task04.write_contact_sheet(root / "sheet.jpg", pairs)
            self.assertTrue((root / "sheet.jpg").exists())
            self.assertTrue((root / "sheet_page_002.jpg").exists())


if __name__ == "__main__":
    unittest.main()
