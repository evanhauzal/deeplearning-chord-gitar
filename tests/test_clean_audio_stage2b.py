"""Synthetic envelopes verify the filter boundaries before dataset mutation."""

import unittest

import clean_audio_stage2b as stage
import numpy as np


class StrumFilterTests(unittest.TestCase):
    sr = 22050

    def signal(self, attacks):
        time = np.arange(self.sr) / self.sr
        y = np.zeros_like(time)
        for start, amplitude in attacks:
            age = time - start
            envelope = np.where(age >= 0, np.exp(-np.maximum(age, 0) * 5), 0)
            carrier = sum(np.sin(2 * np.pi * f * age) / (i + 1)
                          for i, f in enumerate((110, 138.59, 164.81, 220, 277.18, 329.63)))
            y += amplitude * envelope * carrier
        return y.astype(np.float32)

    def test_single_decay_is_kept(self):
        result = stage.analyze_signal(self.signal([(0.03, 1)]), self.sr)
        self.assertEqual(result["decision"], "keep", result["reason"])

    def test_second_strum_is_quarantined(self):
        result = stage.analyze_signal(self.signal([(0.03, 1), (0.5, 0.8)]), self.sr)
        self.assertIn("rms_reattack_ge_30pct", result["reason"])
        self.assertIn("strong_onset_after_0.22s", result["reason"])

    def test_delayed_dominant_attack_is_quarantined(self):
        result = stage.analyze_signal(self.signal([(0.03, 0.1), (0.4, 1)]), self.sr)
        self.assertIn("main_peak_after_0.25s", result["reason"])

    def test_silence_is_not_single_strum(self):
        result = stage.analyze_signal(np.zeros(self.sr, dtype=np.float32), self.sr)
        self.assertEqual(result["decision"], "quarantine")
        self.assertIn("silent_initial_attack", result["reason"])

    def test_continuously_rising_initial_attack_is_not_reattack(self):
        time = np.arange(self.sr) / self.sr
        envelope = np.where(time <= 0.23, time / 0.23, np.exp(-8 * (time - 0.23)))
        y = (envelope * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
        result = stage.analyze_signal(y, self.sr)
        self.assertNotIn("rms_reattack_ge_30pct", result["reason"])

    def test_nonfinite_audio_aborts(self):
        with self.assertRaises(ValueError):
            stage.analyze_signal(np.full(self.sr, np.nan), self.sr)


if __name__ == "__main__":
    unittest.main()
