import unittest

from align_and_split_dataset import align_label, assign_groups
from dataset_stage3_common import group_targets, leakage_report


class AlignmentSplitTests(unittest.TestCase):
    def test_alignment_preserves_root_and_merges_guitarset_sus(self):
        self.assertEqual(align_label("F#_sus4", "guitarset"), "Fs_sus")
        self.assertEqual(align_label("C_sus2", "guitarset"), "C_sus")
        self.assertEqual(align_label("C_sus2", "mandiri"), "C_sus2")
        self.assertEqual(align_label("Gs_maj", "guitarset"), "Gs_maj")

    def test_rare_group_targets(self):
        self.assertEqual(group_targets(1), [1, 0, 0])
        self.assertEqual(group_targets(2), [1, 0, 1])
        self.assertEqual(group_targets(3), [1, 1, 1])
        self.assertEqual(group_targets(100), [70, 15, 15])
        for n in range(3, 250):
            targets = group_targets(n)
            self.assertEqual(sum(targets), n)
            self.assertTrue(all(v >= 1 for v in targets))

    def test_multilabel_groups_obey_all_rare_constraints(self):
        rows = []
        for label, groups in {"A": ["g1", "g2"], "B": ["g1", "g2", "g3"], "C": ["g1"]}.items():
            for group in groups:
                rows.append({"recording_group": group, "chord_label_aligned": label,
                             "output": label + group, "sha256": label + group})
        assign_groups({"audio": rows})
        by_group = {r["recording_group"]: r["split"] for r in rows}
        self.assertEqual(by_group, {"g1": "train", "g2": "test", "g3": "val"})
        self.assertEqual(leakage_report({"audio": rows})["global_groups_cross_split"], 0)

    def test_cross_modality_group_leakage_is_rejected(self):
        data = {"audio": [{"recording_group": "shared", "split": "train", "sha256": "audio"}],
                "gambar": [{"recording_group": "shared", "split": "test", "pixel_sha256": "image"}]}
        with self.assertRaises(ValueError):
            leakage_report(data)


if __name__ == "__main__":
    unittest.main()
