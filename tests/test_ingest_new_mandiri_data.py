"""Uji label ambigu, pemilihan onset, format PCM, dan padding audio."""

import unittest

import ingest_new_mandiri_data as ingest
import numpy as np


class IngestTests(unittest.TestCase):
    def test_natural_sus_is_not_sharp(self):
        for stem in ("Asus", "A Sus", "A_sus"):
            self.assertEqual(ingest.parse_label(stem)[:2], ("sus", "A_sus"))

    def test_filename_forms_and_category_priority(self):
        cases = {"F#m": ("#", "Fs_min"), "Fs_maj": ("#", "Fs_maj"),
                 "C#7": ("#", "Cs_7"), "A Minor(1)": ("minor", "A_min"),
                 "B MINOR": ("minor", "B_min"), "G": ("major", "G_maj"),
                 "Fs_sus": ("#", "Fs_sus"), "D_sus2": ("sus", "D_sus"),
                 "Cmaj7": ("7", "C_7"), "Amin7": ("7", "A_min7"), "Gsus4": ("sus", "G_sus4")}
        for label, expected in cases.items():
            with self.subTest(label=label):
                self.assertEqual(ingest.parse_label(label)[:2], expected)

    def signal(self, seconds, attacks):
        time = np.arange(round(seconds * ingest.SR)) / ingest.SR
        y = np.zeros_like(time)
        for start, amplitude in attacks:
            age = time - start
            envelope = np.where(age >= 0, np.exp(-5 * np.maximum(age, 0)), 0)
            y += amplitude * envelope * sum(np.sin(2 * np.pi * frequency * age) / (i + 1)
                                           for i, frequency in enumerate((110, 138.59, 164.81, 220)))
        return y.astype("float32")

    def test_weak_early_attack_does_not_win(self):
        pcm, evidence, candidates = ingest.standardize_audio(self.signal(2.5, [(0.2, 0.06), (1.1, 1)]))
        self.assertGreater(evidence["onset_time"], 0.9)
        self.assertLess(evidence["onset_time"], 1.2)
        self.assertTrue(any(not c["accepted"] for c in candidates))
        self.assertEqual(len(pcm), 22050)
        self.assertEqual(pcm.dtype, np.dtype("int16"))
        self.assertLessEqual(abs(evidence["output_peak"] - 0.95), 1 / 32768)
        self.assertAlmostEqual(evidence["onset_time"] - evidence["crop_start"], 0.03, delta=1 / ingest.SR)

    def test_short_tail_is_zero_padded(self):
        pcm, evidence, _ = ingest.standardize_audio(self.signal(0.65, [(0.25, 1)]))
        self.assertGreater(evidence["padded_samples"], 0)
        self.assertEqual(len(pcm), 22050)
        self.assertTrue(np.all(pcm[-evidence["padded_samples"]:] == 0))

    def test_silence_rejected(self):
        with self.assertRaises(ingest.Reject):
            ingest.standardize_audio(np.zeros(22050, dtype="float32"))

    def test_unknown_label_rejected(self):
        with self.assertRaises(ingest.Reject):
            ingest.parse_label("Screenshot 2026")


if __name__ == "__main__":
    unittest.main()
