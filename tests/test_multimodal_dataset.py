import unittest
from pathlib import Path

from multimodal_dataset import MultimodalChordDataset, category_from_label, load_metadata


class MultimodalDatasetTests(unittest.TestCase):
    def test_sharp_sus_uses_chord_quality_not_source_category(self):
        for label in ("Cs_sus", "Ds_sus", "Fs_sus", "Gs_sus"):
            self.assertEqual(category_from_label(label), "sus")
        self.assertEqual(category_from_label("Cs_maj"), "#")
        self.assertEqual(category_from_label("A_7"), "7")
        self.assertEqual(category_from_label("A_min"), "minor")

    def test_csv_with_different_original_categories_loads(self):
        audio, images, label_map, category_map = load_metadata()
        self.assertEqual(len(label_map), 39)
        self.assertEqual(category_map["Cs_sus"], "sus")
        self.assertTrue(audio and images)

    def test_pairing_covers_both_modalities_without_cross_split(self):
        audio = [{"split": "train", "chord_label_aligned": "A_maj", "file_path": Path(f"a{i}")}
                 for i in range(3)]
        images = [{"split": "train", "chord_label_aligned": "A_maj", "file_path": Path("g1")}]
        data = MultimodalChordDataset("train", audio, images, {"A_maj": 0})
        self.assertEqual(len(data), 3)
        self.assertEqual({audio_path for audio_path, _, _ in data.pairs}, {Path("a0"), Path("a1"), Path("a2")})
        data.set_epoch(1)
        self.assertEqual(len(data), 3)


if __name__ == "__main__":
    unittest.main()
