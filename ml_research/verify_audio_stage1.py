"""Verifikasi independen seluruh output dan konsistensi manifest Tahap 1."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf


def main():
    root = Path(__file__).resolve().parents[1]
    reports = root / "AUDIO_STAGE1_REPORTS"
    output = root / "TEMP_AUDIO_CLEANED"
    with (reports / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    successful = [r for r in records if r["status"] == "ok"]
    paths = [r["output"] for r in successful]
    actual_paths = {p.relative_to(root).as_posix() for p in output.rglob("*.wav")}
    failures, counts = [], Counter()
    if len(paths) != len(set(paths)):
        failures.append("Manifest memiliki output ganda")
    if set(paths) != actual_paths:
        failures.append(f"File/manifest tidak cocok: missing={len(set(paths) - actual_paths)}, extra={len(actual_paths - set(paths))}")
    expected_mix_inputs = {
        p.relative_to(root).as_posix()
        for subset in ("guitar-techs", "isolated-chords")
        for p in (root / "guitar-chord-mix" / "clips" / subset).glob("*.wav")
    }
    recorded_mix_inputs = {r["input"] for r in records if r["source"] == "guitar_chord_mix"}
    missing_mix_inputs = sorted(expected_mix_inputs - recorded_mix_inputs)
    if missing_mix_inputs:
        failures.append(f"Input guitar-chord-mix belum diproses/dicatat: {len(missing_mix_inputs)}")
    for row in successful:
        path = root / row["output"]
        try:
            info = sf.info(path)
            assert (info.format, info.subtype, info.samplerate, info.channels, info.frames) == ("WAV", "PCM_16", 22050, 1, 22050), "format"
            samples, sr = sf.read(path, dtype="int16")
            assert abs(np.max(np.abs(samples.astype(np.float64))) / 32768 - 0.95) <= 1 / 32768, "peak"
            assert hashlib.sha256(samples.tobytes()).hexdigest() == row["sha256"], "hash"
            relative = path.relative_to(output)
            assert relative.parts[:3] == (row["source"], row["category"], row["chord"]), "directory_label"
            assert row["category"] in {"major", "minor", "sus", "#", "7"}, "category"
            assert "clips/guitarset/" not in row["input"] and "clips/egfxset/" not in row["input"], "excluded_mix_source"
            assert "/Noise/" not in row["input"], "noise"
            start, end, crop = map(float, (row["segment_start"], row["segment_end"], row["crop_start"]))
            assert end - start >= 0.6 - 1e-8, "duration_minimum"
            padding = int(row["padded_samples"])
            assert 0 <= padding <= 8820, "padding_minimum_signal_length"
            assert crop + (22050 - padding) / 22050 <= end + 1 / 22050, "crosses_segment_end"
            if padding:
                assert np.all(samples[-padding:] == 0), "padding_not_zero"
            if row["onset_time"]:
                assert crop > 0, "onset_crop_zero"
                assert float(row["onset_rms"]) >= 0.45 * float(row["file_peak_rms"]), "rms_threshold"
                assert 0 <= float(row["onset_time"]) - crop <= 0.03 + 1 / 22050, "pre_onset_margin"
            else:
                assert abs(crop - start) <= 1 / 22050, "timestamp_crop_alignment"
            counts[(row["source"], row["category"])] += 1
        except Exception as exc:
            failures.append(f"{row['output']}: {type(exc).__name__}: {exc}")
    summary = json.loads((reports / "summary.json").read_text(encoding="utf-8"))
    for source, categories in summary["counts"].items():
        for category, count in categories.items():
            if counts[source, category] != count:
                failures.append(f"Hitungan berbeda: {source}/{category}")
    report = {
        "checked_wav_files": len(actual_paths), "successful_manifest_rows": len(successful),
        "failures": failures, "passed": not failures,
        "processing_error_rows": sum(r["status"] == "error" for r in records),
        "exact_pcm_duplicate_rows": sum(bool(r["duplicate_of"]) for r in successful),
        "selected_mix_input_files": len(expected_mix_inputs),
        "unaccounted_mix_input_files": missing_mix_inputs,
        "texture_evidence": dict(Counter(r["texture_evidence"] for r in successful if r["source"] == "idmt")),
        "status_counts": dict(Counter(r["status"] for r in records)),
    }
    (reports / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 1 if failures or report["processing_error_rows"] else 0


if __name__ == "__main__":
    sys.exit(main())
