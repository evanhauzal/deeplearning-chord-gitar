"""Uji filter chroma dan batas penghapusan sebelum menjalankan penggabungan."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml_research import merge_all_datasets as merge
import numpy as np
import soundfile as sf


class MergeTests(unittest.TestCase):
    def test_image_label_preserves_sharp_priority_and_copy_suffix(self):
        self.assertEqual(merge.image_label(Path("Training/Sus/C#sus2.jpg"), "Chord_Labeled"),
                         ("C#sus2", "#", "Cs_sus2"))
        self.assertEqual(merge.image_label(Path("Training/Minor/Bm_02.jpg"), "INDOOR_labeled"),
                         ("Bm", "minor", "B_min"))
        self.assertEqual(merge.image_label(Path("test/Am/arbitrary.jpg"), "guitar-chords-dataset"),
                         ("Am", "minor", "A_min"))

    def test_chroma_rejects_single_tone_and_accepts_triad(self):
        t = np.arange(22050) / 22050
        envelope = np.minimum(t / 0.02, 1) * np.minimum((1 - t) / 0.02, 1)
        single = np.sin(2 * np.pi * 130.8128 * t) * envelope
        triad = sum(np.sin(2 * np.pi * f * t) for f in (130.8128, 164.8138, 195.9977)) * envelope
        _, active_single = merge.chroma_profile(single)
        profile, active_triad = merge.chroma_profile(triad)
        self.assertLess(len(active_single), 3)
        self.assertGreaterEqual(len(active_triad), 3)
        self.assertTrue({0, 4, 7}.issubset(active_triad))
        self.assertEqual(active_triad, [i for i, x in enumerate(profile) if x > 0.4 * max(profile)])
        self.assertEqual(merge.chroma_profile(np.zeros(22050))[1], [])

    def test_remove_is_hash_guarded_and_restartable(self):
        temp = Path(os.environ["LOCALAPPDATA"]) / "Temp" / "opencode"
        with tempfile.TemporaryDirectory(dir=temp) as directory:
            root = Path(directory)
            reports = root / "reports"
            reports.mkdir()
            audio = root / "TEMP_AUDIO_CLEANED/idmt/major/C_maj/example.wav"
            audio.parent.mkdir(parents=True)
            pcm = np.full(22050, round(0.95 * 32768), dtype=np.int16)
            sf.write(audio, pcm, 22050, subtype="PCM_16")
            digest, _ = merge.validate_audio(audio)
            row = {"output": audio.relative_to(root).as_posix(), "input": "original.wav", "sha256": digest, "source": "idmt"}
            plan = {row["output"]: {"reason": "test_filter"}}
            with patch.object(merge, "ROOT", root), patch.object(merge, "REPORTS", reports):
                with self.assertRaises(ValueError):
                    merge.apply_removals([{**row, "sha256": "wrong_hash"}], plan)
                self.assertTrue(audio.exists())
                merge.apply_removals([row], plan)
                self.assertFalse(audio.exists())
                merge.apply_removals([row], plan)
                self.assertEqual(len((reports / "removed_cleaned_audio.jsonl").read_text().splitlines()), 1)
                outside = root / "original.wav"
                sf.write(outside, pcm, 22050, subtype="PCM_16")
                with self.assertRaises(ValueError):
                    merge.apply_removals([{**row, "output": "original.wav"}], {"original.wav": {"reason": "test"}})
                self.assertTrue(outside.exists())


if __name__ == "__main__":
    unittest.main()
