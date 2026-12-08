import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from ml_research.augment_audio_offline import (
    AUDIO_SAMPLES,
    SAMPLE_RATE,
    apply_gain,
    augment_waveform,
    augmentation_count,
    deterministic_rng,
    normalize_prevent_clipping,
    run_offline_audio_augmentation,
    sample_augmentation_params,
    verify_recording_group_isolation,
)


class AudioAugmentationTests(unittest.TestCase):
    def test_only_paired_train_is_eligible_and_counts_match(self):
        for split in ("val", "test"):
            self.assertEqual(
                augmentation_count(
                    {"split": split, "is_multimodal_paired": "True", "chord_label_aligned": "A_sus", "source": "x"}
                ),
                0,
            )
        self.assertEqual(
            augmentation_count(
                {"split": "train", "is_multimodal_paired": "False", "chord_label_aligned": "A_sus", "source": "x"}
            ),
            0,
        )
        self.assertEqual(
            augmentation_count(
                {"split": "train", "is_multimodal_paired": "True", "chord_label_aligned": "A_maj", "source": "x"}
            ),
            2,
        )
        self.assertEqual(
            augmentation_count(
                {"split": "train", "is_multimodal_paired": "True", "chord_label_aligned": "A_min", "source": "x"}
            ),
            2,
        )
        for label in ("A_sus", "Cs_maj", "Cs_sus", "G_7"):
            self.assertEqual(
                augmentation_count(
                    {"split": "train", "is_multimodal_paired": "True", "chord_label_aligned": label, "source": "x"}
                ),
                4,
            )

    def test_waveform_preserves_length_pitch_and_no_clipping(self):
        t = np.linspace(0.0, 1.0, AUDIO_SAMPLES, endpoint=False, dtype=np.float32)
        # Simulasi nada A4 (440 Hz)
        y = 0.95 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        row = {"file_sha256": "abc", "output": "x.wav", "recording_group": "g1"}
        rng = deterministic_rng(row, 1)
        params = sample_augmentation_params(rng)
        self.assertEqual(params["pitch_shift_semitones"], 0.0)
        out = augment_waveform(y, params, rng)
        self.assertEqual(len(out), AUDIO_SAMPLES)
        self.assertLessEqual(float(np.max(np.abs(out))), 0.95001)
        # Cek frekuensi dominan tetap di ~440 Hz (tidak terjadi pitch shift)
        freqs = np.fft.rfftfreq(len(out), d=1.0 / SAMPLE_RATE)
        mag = np.abs(np.fft.rfft(out))
        peak_freq = float(freqs[int(np.argmax(mag))])
        self.assertAlmostEqual(peak_freq, 440.0, delta=4.0)

    def test_clipping_guard_caps_loud_gain(self):
        t = np.linspace(0.0, 1.0, AUDIO_SAMPLES, endpoint=False, dtype=np.float32)
        y = 0.95 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
        loud = apply_gain(y, 4.0)
        self.assertGreater(float(np.max(np.abs(loud))), 1.0)
        safe = normalize_prevent_clipping(loud)
        self.assertLessEqual(float(np.max(np.abs(safe))), 0.95001)

    def test_end_to_end_manifest_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_train = root / "train.wav"
            wav_val = root / "val.wav"
            t = np.linspace(0.0, 1.0, AUDIO_SAMPLES, endpoint=False, dtype=np.float32)
            tone = 0.9 * np.sin(2.0 * np.pi * 330.0 * t).astype(np.float32)
            sf.write(str(wav_train), tone, SAMPLE_RATE, subtype="PCM_16")
            sf.write(str(wav_val), tone, SAMPLE_RATE, subtype="PCM_16")

            in_csv = root / "in.csv"
            out_csv = root / "out.csv"
            out_dir = root / "aug"
            fields = [
                "source", "output", "recording_group", "chord_label_aligned",
                "kategori_5", "is_multimodal_paired", "split", "output_peak",
                "padded_samples", "file_sha256", "sha256",
            ]
            rows = [
                {"source": "s", "output": str(wav_train), "recording_group": "g_tr",
                 "chord_label_aligned": "E_sus", "kategori_5": "sus",
                 "is_multimodal_paired": "True", "split": "train", "output_peak": "0.9",
                 "padded_samples": "0", "file_sha256": "h1", "sha256": "h1"},
                {"source": "s", "output": str(wav_val), "recording_group": "g_va",
                 "chord_label_aligned": "E_sus", "kategori_5": "sus",
                 "is_multimodal_paired": "True", "split": "val", "output_peak": "0.9",
                 "padded_samples": "0", "file_sha256": "h2", "sha256": "h2"},
            ]
            with in_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)

            summary = run_offline_audio_augmentation(in_csv, out_csv, out_dir)
            self.assertEqual(summary["augmented_created"], 4)
            self.assertEqual(summary["new_total"], 6)
            with out_csv.open("r", encoding="utf-8", newline="") as f:
                out_rows = list(csv.DictReader(f))
            verify_recording_group_isolation(out_rows)
            aug_rows = [r for r in out_rows if r["is_augmented"] == "True"]
            self.assertEqual(len(aug_rows), 4)
            self.assertTrue(all(r["recording_group"] == "g_tr" and r["split"] == "train" for r in aug_rows))


if __name__ == "__main__":
    unittest.main()
