"""Tahap 1 audio: python -m ml_research.process_audio_stage1

Dependensi: numpy scipy librosa soundfile pyarrow imageio-ffmpeg.
Audit terpisah: python audit_audio_stage1.py.
Sumber dibatasi secara eksplisit; tidak menelusuri folder gambar.
"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

# Hindari oversubscription BLAS pada ribuan klip pendek.
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf


SR = 22050
SAMPLES = 22050
CLASSES = ("major", "minor", "sus", "#", "7")
SOURCES = {
    "mandiri": "audio_chord(.wav)",
    "mandiri_tambahan": "audio chord 1",
    "guitarset": "data_guitarset_raw",
    "guitar_chord_mix": "guitar-chord-mix",
    "isolated_guitar_chords": "isolated-guitar-chords",
    "idmt": "IDMT-SMT-GUITAR_V2",
}
PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
PATTERNS = {
    "maj": {0, 4, 7}, "min": {0, 3, 7}, "sus2": {0, 2, 7},
    "sus4": {0, 5, 7}, "7": {0, 4, 7, 10},
    "maj7": {0, 4, 7, 11}, "min7": {0, 3, 7, 10},
}
FIELDS = [
    "source", "input", "segment", "raw_label", "label_origin", "category", "chord",
    "status", "reason", "output", "segment_start", "segment_end", "crop_start",
    "onset_time", "onset_rms", "file_peak_rms", "padded_samples", "pre_normalization_peak",
    "output_peak", "sha256", "duplicate_of", "texture_evidence",
]


class Reject(ValueError):
    """Penolakan data yang diharapkan, bukan kegagalan eksekusi."""


def parse_chord(raw):
    """Whitelist kualitas penuh SEBELUM prioritas #; inversi bass diabaikan.

    Flat dipertahankan (Bb bukan otomatis A#): aturan kategori # mengikuti
    ejaan root label sumber. Sus tanpa angka tetap ambigu.
    """
    text = re.sub(r"\s+", "", raw).replace("♯", "#").replace("♭", "b")
    text = text.split("/", 1)[0]
    match = re.fullmatch(r"([A-Ga-g])([#b]?)(?::|_)?(.*)", text)
    if not match:
        raise Reject("unsupported_label")
    note, accidental, quality = match.groups()
    root = note.upper() + accidental
    if quality == "M":
        quality = "maj"
    elif quality == "M7":
        quality = "maj7"
    else:
        quality = quality.lower()
    quality = {"": "maj", "major": "maj", "m": "min", "minor": "min", "m7": "min7"}.get(quality, quality)
    if quality == "sus":
        raise Reject("ambiguous_sus2_or_sus4")
    if quality not in PATTERNS:
        raise Reject("unsupported_quality")
    category = ("#" if accidental == "#" else "sus" if quality in {"sus2", "sus4"}
                else "7" if quality in {"7", "maj7", "min7"}
                else "minor" if quality == "min" else "major")
    return category, root.replace("#", "s") + "_" + quality


def manual_label(path, additional=False):
    if not additional:
        return path.stem.split("Suara_Chord_")[-1]
    label = re.sub(r"^Copy of\s+", "", path.stem, flags=re.I)
    return re.sub(r"\(\d+\)$", "", label).strip()


def load_audio(path_or_bytes):
    if isinstance(path_or_bytes, bytes):
        data, rate = sf.read(io.BytesIO(path_or_bytes), dtype="float32", always_2d=True)
    elif Path(path_or_bytes).suffix.lower() == ".m4a":
        import imageio_ffmpeg
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path_or_bytes),
                   "-map", "0:a:0", "-vn", "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(SR), "pipe:1"]
        decoded = subprocess.run(command, check=True, capture_output=True)
        data, rate = np.frombuffer(decoded.stdout, dtype="<f4").reshape(-1, 1), SR
    else:
        data, rate = sf.read(path_or_bytes, dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if not np.isfinite(data).all():
        raise Reject("nonfinite_audio")
    if rate != SR:
        data = librosa.resample(data, orig_sr=rate, target_sr=SR, res_type="soxr_hq")
    return data


def select_onset(y):
    """RMS forward 0.4 s dibanding maksimum rolling RMS 0.4 s seluruh file.

    Kandidat backtracked tetap berurutan. Tidak ada fallback potong dari nol
    atau fallback memilih onset pertama tanpa uji energi.
    """
    if len(y) < round(0.6 * SR):
        raise Reject("audio_shorter_than_0.6s")
    if np.max(np.abs(y)) < 1e-4:
        raise Reject("silent_audio")
    window = round(0.4 * SR)
    power = np.r_[0.0, np.cumsum(y.astype(np.float64) ** 2)]
    rolling = (power[window:] - power[:-window]) / window
    peak_rms = float(np.sqrt(max(0.0, rolling.max())))
    hop = 256
    energy = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    candidates = librosa.onset.onset_detect(
        y=y, sr=SR, hop_length=hop, backtrack=True, energy=energy, units="samples",
    )
    for onset in np.unique(candidates):
        onset = int(onset)
        if onset <= 0:
            continue
        end = min(len(y), onset + window)
        # Window akhir diperlakukan dengan zero-padding, bukan dibagi durasi pendek.
        rms = float(np.sqrt(max(0.0, (power[end] - power[onset]) / window)))
        if rms >= 0.45 * peak_rms:
            start = max(1, onset - round(0.03 * SR))
            if len(y) - start < round(0.6 * SR):
                raise Reject("onset_tail_shorter_than_0.6s")
            return start, {"onset_time": onset / SR, "onset_rms": rms, "file_peak_rms": peak_rms}
    raise Reject("no_onset_meets_45_percent_rms")


def midi_label(pitches, quality_hint=None):
    """Exact pitch-class matching; tak boleh menjadikan subset chord kompleks triad."""
    pcs = {p % 12 for p in pitches}
    if len(pcs) < 3:
        return None
    matches = []
    for root in range(12):
        for quality, intervals in PATTERNS.items():
            if quality_hint is not None and quality != quality_hint:
                continue
            if pcs == {(root + interval) % 12 for interval in intervals}:
                matches.append((root, quality))
    if len(matches) > 1:
        # sus2/sus4 dapat memiliki set nada identik: hanya putuskan jika bass root.
        matches = [m for m in matches if m[0] == min(pitches) % 12]
    if len(matches) != 1:
        return None
    root, quality = matches[0]
    return f"{PITCH_NAMES[root]}:{quality}"


def simultaneous_segments(notes, quality_hint=None):
    """Sweep interval nada; minimal tiga pitch class yang sungguh overlap.

    Output hanya interval kontinu dengan pitch-class set identik. Tidak mengisi
    gap atau menyatukan nada berurutan yang sesungguhnya single notes.
    """
    boundaries = defaultdict(list)
    for start, end, pitch in notes:
        if np.isfinite([start, end, pitch]).all() and 0 <= start < end:
            boundaries[start].append((pitch, 1))
            boundaries[end].append((pitch, -1))
    times = sorted(boundaries)
    active, result = Counter(), []
    for index, start in enumerate(times[:-1]):
        for pitch, delta in boundaries[start]:
            active[pitch] += delta
            if active[pitch] <= 0:
                del active[pitch]
        end = times[index + 1]
        label = midi_label(active, quality_hint) if active else None
        if label is None:
            continue
        if result and result[-1][2] == label and abs(result[-1][1] - start) < 1e-8:
            result[-1] = (result[-1][0], end, label)
        else:
            result.append((start, end, label))
    return result


def jams_notes(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return [(float(d["time"]), float(d["time"] + d["duration"]), int(round(d["value"])))
            for a in data["annotations"] if a["namespace"] == "note_midi" for d in a["data"]]


def idmt_csv_segments(path, audio_duration):
    """Bar/beat bukan detik; abaikan tiga baris footer, carry label sampai change."""
    changes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = re.fullmatch(r"\s*([0-9.]+),\s*\d+\.\d+(?::(.*))?\s*", line)
        if match and match[2] is not None:
            changes.append((float(match[1]), match[2].strip()))
    if any(b[0] < a[0] for a, b in zip(changes, changes[1:])):
        raise ValueError(f"Timestamp chord tidak monoton: {path}")
    return [(start, changes[i + 1][0] if i + 1 < len(changes) else audio_duration, label)
            for i, (start, label) in enumerate(changes)]


def idmt_audio_pair(path):
    directory = path.parent.parent.parent / "audio"
    expected = directory / (path.stem + ".wav")
    if expected.exists():
        return expected
    # Satu CSV lokal salah nama 100BPM, sedangkan beat-nya dan audio 120BPM.
    # Cocokkan hanya kandidat unik dengan lagu sama DAN tempo anotasi terverifikasi.
    prefix = re.sub(r"_\d+BPM$", "", path.stem)
    candidates = list(directory.glob(prefix + "_*BPM.wav"))
    beats = [float(m[1]) for line in path.read_text().splitlines()
             if (m := re.match(r"^([0-9.]+),\d+\.\d+", line))]
    if len(candidates) == 1 and len(beats) >= 4:
        tempo = 60 / float(np.median(np.diff(beats)))
        named_tempo = int(re.search(r"_(\d+)BPM$", candidates[0].stem)[1])
        if abs(tempo - named_tempo) / named_tempo < 0.05 and max(beats) <= sf.info(candidates[0]).duration:
            print(f"  Koreksi pasangan anotasi: {path.name} -> {candidates[0].name} (beat {tempo:.2f} BPM)", flush=True)
            return candidates[0]
    raise Reject("missing_or_ambiguous_audio_annotation_pair")


def texture_limit(path, start, end):
    """Buang serangan monofonik yang dianotasi; jangan mengambil klip melintasinya.

    Sebagian besar dataset4 tidak memiliki anotasi texture. Pada kasus itu
    label chord CSV adalah bukti yang tersedia, ditandai eksplisit di manifest.
    """
    if not path.exists():
        return end, "chord_csv_only_texture_unavailable"
    events = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0] in {"1", "2"}:
            events.append((float(fields[1]), int(fields[0])))
    # Perbedaan timing anotasi beat vs onset ditoleransi 80 ms.
    relevant = sorted((t, kind) for t, kind in events if start - 0.08 <= t < end)
    if not relevant or relevant[0][1] != 2 or relevant[0][0] > start + 0.20:
        raise Reject("texture_not_polyphonic_at_segment_start")
    mono = [t for t, kind in relevant if kind == 1 and t >= start]
    return min([end] + mono), "polyphonic_texture_annotation"


class Pipeline:
    def __init__(self, root, output, reports, resume=False):
        self.root, self.output, self.reports, self.resume = root, output, reports, resume
        self.counts = {source: Counter() for source in SOURCES}
        self.statuses, self.reasons = Counter(), Counter()
        self.hashes = {}
        reports.mkdir(parents=True, exist_ok=True)
        self.handle = (reports / "manifest.csv").open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=FIELDS)
        self.writer.writeheader()

    def record(self, row):
        self.writer.writerow(row)
        self.handle.flush()
        self.statuses[row["status"]] += 1
        if row.get("reason"):
            self.reasons[f"{row['source']}:{row['reason']}"] += 1

    def base(self, source, path, **fields):
        return {"source": source, "input": str(path.relative_to(self.root)).replace("\\", "/"), **fields}

    def reject(self, source, path, reason, **fields):
        self.record(self.base(source, path, status="skipped", reason=reason, **fields))

    def emit(self, row, y, start=0.0, end=None, onset=False):
        row = dict(row)
        try:
            category, chord = parse_chord(row["raw_label"])
            row.update(category=category, chord=chord)
            end = len(y) / SR if end is None else min(end, len(y) / SR)
            if not np.isfinite([start, end]).all() or start < 0 or end <= start:
                raise Reject("invalid_segment_bounds")
            if end - start < 0.6 - 1e-8:
                raise Reject("segment_shorter_than_0.6s")
            row.update(segment_start=start, segment_end=end)
            left, right = round(start * SR), round(end * SR)
            clip_region = y[left:right]
            offset = 0
            if onset:
                offset, evidence = select_onset(clip_region)
                evidence["onset_time"] += left / SR
                row.update(evidence)
            row["crop_start"] = (left + offset) / SR
            clip = clip_region[offset:offset + SAMPLES]
            row["padded_samples"] = SAMPLES - len(clip)
            if not len(clip) or not np.isfinite(clip).all():
                raise Reject("empty_or_nonfinite_clip")
            peak = float(np.max(np.abs(clip)))
            if peak < 1e-4:
                raise Reject("silent_clip")
            row["pre_normalization_peak"] = peak
            clip = np.pad(clip.astype(np.float64) * (0.95 / peak), (0, SAMPLES - len(clip)))
            # Pembulatan eksplisit ke PCM16; peak 0.95 dalam toleransi kuantisasi 1 LSB.
            pcm = np.rint(clip * 32768).astype(np.int16)
            stem = re.sub(r"[^A-Za-z0-9_-]", "_", Path(row["input"]).stem)[:65]
            identity = f"{row['input']}|{row.get('segment', '')}|{row['raw_label']}"
            suffix = hashlib.sha256(identity.encode()).hexdigest()[:12]
            destination = self.output / row["source"] / category / chord / f"{stem}_{suffix}.wav"
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if not self.resume:
                    raise FileExistsError(f"Output sudah ada: {destination}")
                existing, rate = sf.read(destination, dtype="int16")
                if rate != SR or not np.array_equal(existing, pcm):
                    raise ValueError(f"Output lama berbeda; gunakan direktori output baru: {destination}")
            else:
                # Mode eksklusif menjaga hasil lama dan file sumber.
                with destination.open("xb") as handle:
                    sf.write(handle, pcm, SR, format="WAV", subtype="PCM_16")
            info = sf.info(destination)
            actual, rate = sf.read(destination, dtype="float64")
            if (info.format, info.subtype, info.samplerate, info.channels, info.frames) != ("WAV", "PCM_16", SR, 1, SAMPLES):
                raise ValueError(f"Verifikasi format gagal: {destination}")
            actual_peak = float(np.max(np.abs(actual)))
            if abs(actual_peak - 0.95) > 1 / 32768:
                raise ValueError(f"Verifikasi peak gagal: {destination}")
            row.update(output=destination.relative_to(self.root).as_posix(), output_peak=actual_peak,
                       sha256=hashlib.sha256(pcm.tobytes()).hexdigest(), status="ok")
            # Sumber tetap terpisah, tetapi duplikat PCM diberi penanda untuk audit gabungan.
            row["duplicate_of"] = self.hashes.get(row["sha256"], "")
            self.hashes.setdefault(row["sha256"], row["output"])
            self.counts[row["source"]][category] += 1
        except Reject as exc:
            row.update(status="skipped", reason=str(exc))
        except Exception as exc:
            row.update(status="error", reason=f"{type(exc).__name__}: {exc}")
        self.record(row)

    def file_task(self, source, path, function):
        try:
            function()
        except Reject as exc:
            self.reject(source, path, str(exc))
        except Exception as exc:
            self.record(self.base(source, path, status="error", reason=f"{type(exc).__name__}: {exc}"))

    def singles(self, source, folder):
        additional = source == "mandiri_tambahan"
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in {".wav", ".m4a"}:
                continue
            if "Noise" in path.parts:
                self.reject(source, path, "excluded_noise")
                continue
            raw = path.parent.name if source == "isolated_guitar_chords" else manual_label(path, additional)
            def work():
                parse_chord(raw)
                self.emit(self.base(source, path, raw_label=raw, label_origin="filename_or_folder"), load_audio(path), onset=True)
            self.file_task(source, path, work)

    def guitarset(self, folder):
        source = "guitarset"
        for path in sorted(folder.glob("data/*.parquet")):
            print(f"  Parquet: {path.name}", flush=True)
            # Baca metadata dahulu; hanya decode audio_mic baris comp.
            columns = ["track_id", "mode", "chords", "audio_mic"]
            for batch in pq.ParquetFile(path).iter_batches(batch_size=1, columns=columns):
                row = batch.to_pylist()[0]
                if row["mode"] != "comp":
                    self.reject(source, path, "excluded_solo", segment=row["track_id"])
                    continue
                def work():
                    annotations = json.loads(row["chords"])
                    verified = [c for c in annotations if c.get("source", "").strip()]
                    selected = verified or annotations
                    audio = row["audio_mic"]
                    if not audio.get("bytes"):
                        raise ValueError("audio_mic tidak memiliki byte audio lokal")
                    y = load_audio(audio["bytes"])
                    seen = set()
                    for index, chord in enumerate(selected):
                        key = (chord["time"], chord["duration"], chord["value"])
                        if key in seen:
                            continue
                        seen.add(key)
                        self.emit(self.base(source, path, segment=f"{row['track_id']}_seg{index:04d}",
                                            raw_label=chord["value"], label_origin=chord.get("source", "") or "guitarset_score"),
                                  y, chord["time"], chord["time"] + chord["duration"])
                self.file_task(source, path, work)

    def mix(self, folder):
        source = "guitar_chord_mix"
        for subset in ("guitar-techs", "isolated-chords"):
            for path in sorted((folder / "clips" / subset).glob("*.wav")):
                if subset == "guitar-techs" and "_chords_" not in path.stem:
                    self.reject(source, path, "excluded_scale_or_single_notes")
                    continue
                def work():
                    notes = jams_notes(path.with_suffix(".jams"))
                    if subset == "isolated-chords":
                        raw = path.stem.split("_")[0]
                        category, canonical = parse_chord(raw)
                        quality = canonical.split("_", 1)[1]
                        segments = simultaneous_segments(notes, quality)
                        # Leverage filename root spelling only after JAMS independently agrees.
                        valid = [s for s in segments if parse_chord(s[2]) == (category, canonical) and s[1] - s[0] >= 0.6]
                        if not valid:
                            raise Reject("jams_does_not_confirm_filename_chord")
                        self.emit(self.base(source, path, raw_label=raw, label_origin="filename_confirmed_by_simultaneous_jams"), load_audio(path), onset=True)
                    else:
                        hint = path.stem.rsplit("_", 1)[1]
                        hint = {"Maj7": "maj7", "m7": "min7"}.get(hint, hint)
                        if hint not in PATTERNS:
                            raise Reject("unsupported_file_chord_quality")
                        segments = simultaneous_segments(notes, hint)
                        y = load_audio(path)
                        if not segments:
                            raise Reject("no_simultaneous_target_chord")
                        for index, (start, end, raw) in enumerate(segments):
                            if end - start < 0.6 - 1e-8:
                                self.reject(source, path, "segment_shorter_than_0.6s", segment=index, raw_label=raw)
                                continue
                            # Sertakan 200 ms sebelum nada terakhir masuk agar onset strum tersedia.
                            # Batas akhir tetap pada akhir overlap chord untuk mencegah label bocor.
                            self.emit(self.base(source, path, segment=index, raw_label=raw, label_origin="simultaneous_jams_with_quality_hint"),
                                      y, max(0.0, start - 0.2), end, onset=True)
                self.file_task(source, path, work)
        for excluded in ("guitarset", "egfxset"):
            for path in sorted((folder / "clips" / excluded).glob("**/*.wav")):
                self.reject(source, path, "excluded_duplicate_guitarset" if excluded == "guitarset" else "excluded_single_note_egfxset")

    def idmt(self, folder):
        source = "idmt"
        for subset in ("dataset1", "dataset2", "dataset3"):
            for path in sorted((folder / subset).rglob("*.xml")):
                def work():
                    tree = ET.parse(path)
                    notes = [(float(e.findtext("onsetSec")), float(e.findtext("offsetSec")), int(e.findtext("pitch")))
                             for e in tree.findall(".//event") if e.findtext("expressionStyle") not in {"DN", "HA"}]
                    segments = simultaneous_segments(notes)
                    if not segments:
                        raise Reject("no_simultaneous_target_chord")
                    # Beberapa audioFileName XML salah; pasangan stem lokal menjadi sumber utama.
                    wav = path.parent.parent / "audio" / (path.stem + ".wav")
                    if not wav.exists():
                        name = tree.findtext(".//audioFileName", "").replace("\\", "/").split("/")[-1]
                        wav = path.parent.parent / "audio" / name
                    y = load_audio(wav)
                    for index, (start, end, raw) in enumerate(segments):
                        self.emit(self.base(source, wav, segment=index, raw_label=raw, label_origin="simultaneous_xml_midi", texture_evidence="at_least_3_simultaneous_pitch_classes"), y, start, end)
                self.file_task(source, path, work)
        for path in sorted((folder / "dataset4").rglob("*.csv")):
            if path.parent.name != "chords":
                continue
            def work():
                wav = idmt_audio_pair(path)
                y = load_audio(wav)
                segments = idmt_csv_segments(path, len(y) / SR)
                texture = path.parent.parent / "texture" / (path.stem + ".txt")
                for index, (start, end, raw) in enumerate(segments):
                    row = self.base(source, wav, segment=index, raw_label=raw, label_origin="idmt_chord_csv")
                    try:
                        parse_chord(raw)
                        end, evidence = texture_limit(texture, start, end)
                        row["texture_evidence"] = evidence
                        self.emit(row, y, start, end)
                    except Reject as exc:
                        row.update(status="skipped", reason=str(exc))
                        self.record(row)
            self.file_task(source, path, work)

    def finish(self):
        self.handle.close()
        summary = {source: {category: self.counts[source][category] for category in CLASSES} for source in SOURCES}
        report = {"completed_at": datetime.now(timezone.utc).isoformat(), "counts": summary,
                  "statuses": dict(self.statuses), "skip_and_error_reasons": dict(sorted(self.reasons.items())),
                  "specification": {"sample_rate": SR, "samples": SAMPLES, "channels": 1, "subtype": "PCM_16", "peak": 0.95},
                  "notes": ["Flat root dipertahankan; kategori # hanya root ber-ejaan #.",
                            "Sus tanpa angka ditolak sebagai ambigu.",
                            "Dataset4 tanpa texture memakai label chord CSV; status bukti dicatat per klip.",
                            "Duplikat PCM lintas sumber ditandai duplicate_of, belum digabung/dihapus."]}
        (self.reports / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        with (self.reports / "counts.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["source", *CLASSES, "total"])
            for source, counts in summary.items():
                writer.writerow([source, *counts.values(), sum(counts.values())])
        lines = ["| Sumber | " + " | ".join(CLASSES) + " | Total |", "|---|---:|---:|---:|---:|---:|---:|"]
        for source, counts in summary.items():
            lines.append("| " + " | ".join(map(str, [source, *counts.values(), sum(counts.values())])) + " |")
        totals = [sum(summary[s][c] for s in SOURCES) for c in CLASSES]
        lines.append("| TOTAL | " + " | ".join(map(str, [*totals, sum(totals)])) + " |")
        (self.reports / "summary.md").write_text("\n".join(lines) + "\n\n" + json.dumps(report, indent=2), encoding="utf-8")
        print("\n" + "\n".join(lines), flush=True)
        print("Status:", dict(self.statuses), flush=True)
        print("Laporan:", self.reports, flush=True)
        return 1 if self.statuses["error"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", default="TEMP_AUDIO_CLEANED")
    parser.add_argument("--reports", default="AUDIO_STAGE1_REPORTS")
    parser.add_argument("--resume", action="store_true", help="Verifikasi hasil identik sebelum menggunakan output yang sudah ada")
    args = parser.parse_args()
    root = args.project_root.resolve()
    output, reports = root / args.output, root / args.reports
    if not (reports / "audit_initial.json").exists():
        parser.error("Jalankan audit_audio_stage1.py dan baca laporannya terlebih dahulu.")
    if output.exists() and any(output.iterdir()) and not args.resume:
        parser.error("Output tidak kosong. Gunakan --resume untuk memverifikasi hasil yang sudah ada.")
    pipe = Pipeline(root, output, reports, args.resume)
    for source, directory in SOURCES.items():
        folder = root / directory
        print(f"Memproses {source}: {folder}", flush=True)
        if not folder.exists():
            print(f"PERINGATAN: {directory} tidak tersedia; dilewati.", flush=True)
            pipe.reject(source, folder, "source_missing")
            continue
        if source in {"mandiri", "mandiri_tambahan", "isolated_guitar_chords"}:
            pipe.singles(source, folder)
        elif source == "guitarset":
            pipe.guitarset(folder)
        elif source == "guitar_chord_mix":
            pipe.mix(folder)
        else:
            pipe.idmt(folder)
        print(f"  Selesai {source}: {dict(pipe.counts[source])}", flush=True)
    return pipe.finish()


if __name__ == "__main__":
    sys.exit(main())
