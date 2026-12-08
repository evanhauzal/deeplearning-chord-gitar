"""Uji batas segmentasi, filter label, onset, serta hasil WAV aktual."""

import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json

from ml_research import process_audio_stage1 as stage
import numpy as np
import soundfile as sf


class AudioStage1Tests(unittest.TestCase):
    def test_quality_filter_before_sharp_priority(self):
        for label in ("F#dim", "G#:maj6", "D#9", "C:sus2(7)/1", "N", "NC", "A Sus"):
            with self.subTest(label=label), self.assertRaises(stage.Reject):
                stage.parse_chord(label)
        expected = {
            "F#m": ("#", "Fs_min"), "D#7": ("#", "Ds_7"),
            "C#sus4": ("#", "Cs_sus4"), "Dsus2": ("sus", "D_sus2"),
            "C:maj7/3": ("7", "C_maj7"), "Am7": ("7", "A_min7"),
            "Bbmin": ("minor", "Bb_min"), "E": ("major", "E_maj"),
        }
        for label, result in expected.items():
            self.assertEqual(stage.parse_chord(label), result)

    def test_click_before_sustained_chord(self):
        y = np.zeros(4 * stage.SR, dtype=np.float32)
        y[2000:2020] = 0.2
        t = np.arange(stage.SR) / stage.SR
        y[2 * stage.SR:3 * stage.SR] = 0.5 * np.sin(2 * np.pi * 220 * t) * np.exp(-t)
        start, evidence = stage.select_onset(y)
        self.assertGreater(start / stage.SR, 1.8)
        self.assertLess(start / stage.SR, 2.1)
        self.assertGreaterEqual(evidence["onset_rms"], 0.45 * evidence["file_peak_rms"])
        self.assertAlmostEqual(evidence["onset_time"] - start / stage.SR, 0.03, delta=1 / stage.SR)
        with self.assertRaises(stage.Reject):
            stage.select_onset(np.zeros(stage.SR, dtype=np.float32))

    def test_notes_must_overlap_and_match_exact_chord(self):
        self.assertEqual(stage.simultaneous_segments([(0, 1, 60), (1, 2, 64), (2, 3, 67)]), [])
        self.assertEqual(stage.simultaneous_segments([(0, 1, 60), (0, 1, 64), (0, 1, 67)]), [(0, 1, "C:maj")])
        self.assertIsNone(stage.midi_label([60, 64, 67, 74]))  # Cadd9 bukan C major
        self.assertIsNone(stage.midi_label([60, 67]))  # power chord, hanya dua pitch class

    def test_mix_executes_both_selected_subsets(self):
        temp_root = Path(os.environ["LOCALAPPDATA"]) / "Temp" / "opencode"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as temporary:
            root = Path(temporary)
            mix = root / "guitar-chord-mix"
            t = np.arange(3 * stage.SR) / stage.SR
            y = np.where(t >= 0.5, 0.2 * np.sin(2 * np.pi * 220 * t), 0).astype(np.float32)
            for subset, stem in [("isolated-chords", "C_example"), ("guitar-techs", "P1_chords_Set1_maj")]:
                directory = mix / "clips" / subset
                directory.mkdir(parents=True)
                sf.write(directory / (stem + ".wav"), y, stage.SR)
                annotation = {"annotations": [{"namespace": "note_midi", "data": [
                    {"time": 0.5, "duration": 2.0, "value": pitch} for pitch in (60, 64, 67)
                ]}]}
                (directory / (stem + ".jams")).write_text(json.dumps(annotation))
            pipe = stage.Pipeline(root, root / "out", root / "reports")
            with patch.object(pipe, "emit", wraps=pipe.emit) as emit:
                pipe.mix(mix)
                self.assertEqual(emit.call_count, 2)
            pipe.handle.close()
            self.assertEqual(pipe.counts["guitar_chord_mix"]["major"], 2)

    def test_boundaries_padding_pcm_and_csv_footer(self):
        temp_root = Path(os.environ["LOCALAPPDATA"]) / "Temp" / "opencode"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as temporary:
            root = Path(temporary)
            annotation = root / "chords.csv"
            annotation.write_text("5.0,1.1:C\n5.5,1.2\n6.0,1.3:Dmin\n6.5,1.4\n7.0,2.1:NC\n1,1\n4,4\n4,4\n")
            self.assertEqual(stage.idmt_csv_segments(annotation, 8.0), [(5.0, 6.0, "C"), (6.0, 7.0, "Dmin"), (7.0, 8.0, "NC")])
            pipe = stage.Pipeline(root, root / "out", root / "reports")
            y = np.full(2 * stage.SR, 0.1, dtype=np.float32)
            # Setelah segmen target 0.6 detik ada chord lain yang jauh lebih keras.
            # Output harus padding, bukan memuat chord berikutnya.
            y[round(0.6 * stage.SR):] = 0.8
            row = pipe.base("guitarset", root / "track.wav", raw_label="C", segment=1)
            pipe.emit(row, y, 0, 0.6)
            pipe.emit({**row, "segment": 2}, y, 0, 0.599)
            pipe.handle.close()
            outputs = list((root / "out").rglob("*.wav"))
            self.assertEqual(len(outputs), 1)
            info = sf.info(outputs[0])
            self.assertEqual((info.frames, info.samplerate, info.channels, info.subtype), (22050, 22050, 1, "PCM_16"))
            clip, _ = sf.read(outputs[0])
            self.assertTrue(np.all(clip[13230:] == 0))
            self.assertAlmostEqual(float(np.max(np.abs(clip))), 0.95, delta=1 / 32768)
            with (root / "reports" / "manifest.csv").open(newline="", encoding="utf-8") as handle:
                records = list(csv.DictReader(handle))
            self.assertEqual([r["status"] for r in records], ["ok", "skipped"])
            self.assertEqual(records[1]["reason"], "segment_shorter_than_0.6s")


if __name__ == "__main__":
    unittest.main()
