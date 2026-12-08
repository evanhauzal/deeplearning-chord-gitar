"""Augmentasi audio offline bebas pitch-shift untuk data latih akor gitar.

Menjalankan skrip ini akan membaca ``DATASET_GABUNGAN/split_audio.csv`` tanpa
mengubahnya, membuat salinan audio teraugmentasi (22.050 Hz, mono, PCM_16,
1 detik / 22.050 sampel) ke ``data/augmented_audio/`` khusus untuk klip
``split == 'train'`` yang ``is_multimodal_paired == True``, dan menyimpan
manifest baru ke ``DATASET_GABUNGAN/manifest_augmented_audio.csv``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_MANIFEST = ROOT / "DATASET_GABUNGAN" / "split_audio.csv"
DEFAULT_OUTPUT_MANIFEST = ROOT / "DATASET_GABUNGAN" / "manifest_augmented_audio.csv"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "augmented_audio"

SAMPLE_RATE = 22050
AUDIO_SAMPLES = SAMPLE_RATE  # tepat 1 detik
SEED = 42

MAJORITY_CATEGORIES = {"major", "minor"}
MINORITY_CATEGORIES = {"sus", "#", "7"}
AUG_COPIES_BY_CATEGORY = {
    "major": 2,
    "minor": 2,
    "sus": 4,
    "#": 4,
    "7": 4,
}
EXTRA_MANIFEST_COLUMNS = (
    "is_augmented",
    "parent_output",
    "augmentation_index",
    "augmentation_params",
)


def category_from_label(label: str) -> str:
    """Menentukan 5-kategori evaluasi tunggal dari ``chord_label_aligned``."""
    match = re.fullmatch(r"([A-G]s?)_(maj|min|sus|7)", label)
    if match is None:
        raise ValueError(f"Format chord_label_aligned tidak dikenali: {label}")
    root, quality = match.groups()
    if quality == "sus":
        return "sus"
    if quality == "min":
        return "minor"
    if quality == "7":
        return "7"
    return "#" if root.endswith("s") else "major"


def is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"true", "1", "yes"}


def is_eligible_for_augmentation(row: dict[str, str]) -> bool:
    """Hanya klip train asli yang berpasangan multimodal yang boleh diaugmentasi."""
    if row.get("split") != "train":
        return False
    if not is_truthy(row.get("is_multimodal_paired")):
        return False
    if row.get("source") == "offline_aug" or is_truthy(row.get("is_augmented")):
        return False
    return True


def augmentation_count(row: dict[str, str]) -> int:
    """Jumlah salinan augmentasi offline berdasarkan kategori akor."""
    if not is_eligible_for_augmentation(row):
        return 0
    category = category_from_label(row["chord_label_aligned"])
    if category not in AUG_COPIES_BY_CATEGORY:
        raise ValueError(f"Kategori tidak dikenal: {category}")
    return AUG_COPIES_BY_CATEGORY[category]


def deterministic_rng(parent_row: dict[str, str], aug_index: int, seed: int = SEED) -> np.random.Generator:
    """RNG deterministik berbasis SHA-256 agar parameter augmentasi reproducible."""
    key = "|".join([
        str(seed),
        parent_row.get("file_sha256", ""),
        parent_row.get("output", ""),
        parent_row.get("recording_group", ""),
        str(aug_index),
    ])
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed_int)


def sample_augmentation_params(rng: np.random.Generator) -> dict:
    """Mengambil kombinasi acak teknik augmentasi yang mempertahankan tinggi nada."""
    # Pilih kombinasi acak; pastikan minimal 3 teknik aktif per klip augmentasi.
    keys = ("time_stretch", "time_shift", "room_reverb", "background_noise", "random_gain")
    probs = (0.85, 0.85, 0.75, 0.85, 0.90)
    active = {k: bool(rng.random() < p) for k, p in zip(keys, probs)}
    while sum(active.values()) < 3:
        active[keys[int(rng.integers(0, len(keys)))]] = True

    stretch_rate = 1.0
    if active["time_stretch"]:
        # Hindari kisaran netral [0.99, 1.01] agar time stretching efektif.
        if rng.random() < 0.5:
            stretch_rate = float(rng.uniform(0.93, 0.985))
        else:
            stretch_rate = float(rng.uniform(1.015, 1.07))

    shift_ms = 0.0
    shift_direction = 1
    if active["time_shift"]:
        shift_ms = float(rng.uniform(100.0, 200.0))
        shift_direction = 1 if rng.random() < 0.6 else -1

    reverb_rt60 = 0.0
    reverb_predelay_ms = 0.0
    reverb_wet = 0.0
    if active["room_reverb"]:
        reverb_rt60 = float(rng.uniform(0.06, 0.16))
        reverb_predelay_ms = float(rng.uniform(10.0, 28.0))
        reverb_wet = float(rng.uniform(0.08, 0.22))

    noise_type = "none"
    noise_snr_db = 0.0
    if active["background_noise"]:
        noise_type = "pink" if rng.random() < 0.5 else "white"
        noise_snr_db = float(rng.uniform(22.0, 30.0))

    gain_db = 0.0
    if active["random_gain"]:
        gain_db = float(rng.uniform(-4.0, 4.0))

    return {
        "pitch_shift_semitones": 0.0,
        "apply_time_stretch": active["time_stretch"],
        "time_stretch_rate": round(stretch_rate, 4),
        "apply_time_shift": active["time_shift"],
        "time_shift_ms": round(shift_ms, 2),
        "time_shift_direction": shift_direction,
        "apply_room_reverb": active["room_reverb"],
        "reverb_rt60_s": round(reverb_rt60, 4),
        "reverb_predelay_ms": round(reverb_predelay_ms, 2),
        "reverb_wet_mix": round(reverb_wet, 4),
        "apply_background_noise": active["background_noise"],
        "noise_type": noise_type,
        "noise_snr_db": round(noise_snr_db, 2),
        "apply_random_gain": active["random_gain"],
        "gain_db": round(gain_db, 3),
    }


def apply_time_stretch(y: np.ndarray, rate: float) -> np.ndarray:
    """Time stretch pitch-preserving lalu pad/potong ke AUDIO_SAMPLES."""
    stretched = librosa.effects.time_stretch(y.astype(np.float32), rate=rate)
    return librosa.util.fix_length(stretched, size=AUDIO_SAMPLES).astype(np.float32)


def apply_time_shift(y: np.ndarray, shift_ms: float, direction: int, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Menggeser sinyal 100-200 ms dengan fade tepi 5 ms agar bebas klik."""
    shift_samples = int(round(shift_ms * sr / 1000.0))
    if shift_samples <= 0 or shift_samples >= len(y):
        return y.copy()
    out = np.zeros_like(y, dtype=np.float32)
    fade_len = min(int(0.005 * sr), len(y) - shift_samples)
    if direction >= 0:
        seg = y[: len(y) - shift_samples].copy()
        if fade_len > 1:
            seg[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        out[shift_samples:] = seg
    else:
        seg = y[shift_samples:].copy()
        if fade_len > 1:
            seg[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        out[: len(y) - shift_samples] = seg
    return out


def _pink_noise(rng: np.random.Generator, length: int) -> np.ndarray:
    """Membangkitkan pink noise (1/f spektrum daya) berdurasi ``length`` sampel."""
    white = rng.standard_normal(length)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length, d=1.0 / SAMPLE_RATE)
    scale = np.ones_like(freqs)
    nonzero = freqs > 0
    scale[nonzero] = 1.0 / np.sqrt(freqs[nonzero])
    scale[0] = 0.0
    pink = np.fft.irfft(spectrum * scale, n=length)
    return pink.astype(np.float32)


def apply_additive_noise(
    y: np.ndarray,
    noise_type: str,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Menambahkan white/pink Gaussian noise pada SNR target (22-30 dB)."""
    sig_rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))
    if sig_rms <= 1e-8:
        return y.copy()
    if noise_type == "pink":
        noise = _pink_noise(rng, len(y))
    else:
        noise = rng.standard_normal(len(y)).astype(np.float32)
    noise = noise - float(np.mean(noise))
    noise_rms = float(np.sqrt(np.mean(np.square(noise, dtype=np.float64))))
    if noise_rms <= 1e-8:
        return y.copy()
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise * np.float32(target_noise_rms / noise_rms)
    return (y + scaled_noise).astype(np.float32)


def apply_room_reverb(
    y: np.ndarray,
    rt60_s: float,
    predelay_ms: float,
    wet_mix: float,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Simulasi pantulan ruangan tipis dengan peluruhan pendek (tanpa mengubah pitch)."""
    ir_len = max(int(0.25 * sr), int(rt60_s * 1.6 * sr))
    ir = np.zeros(ir_len, dtype=np.float32)
    ir[0] = 1.0
    predelay_idx = max(1, int(round(predelay_ms * sr / 1000.0)))
    # Beberapa early reflection diskret antara predelay dan ~48 ms
    for offset_ms, amp in ((0.0, 0.35), (8.5, 0.24), (17.0, 0.16), (26.0, 0.10)):
        idx = predelay_idx + int(round(offset_ms * sr / 1000.0))
        if idx < ir_len:
            ir[idx] += amp * (1.0 if rng.random() > 0.3 else -1.0)
    # Tail difus eksponensial pendek
    t = np.arange(ir_len - predelay_idx, dtype=np.float32) / float(sr)
    decay = np.exp(-6.9078 * t / max(rt60_s, 1e-3)).astype(np.float32)
    tail = rng.standard_normal(len(t)).astype(np.float32) * decay * 0.15
    ir[predelay_idx:] += tail
    tail_norm = float(np.sqrt(np.sum(np.square(ir[1:], dtype=np.float64))))
    if tail_norm > 1e-8:
        ir[1:] /= np.float32(tail_norm)
    wet_only = fftconvolve(y, ir, mode="full")[: len(y)].astype(np.float32)
    mixed = ((1.0 - wet_mix) * y + wet_mix * wet_only).astype(np.float32)
    return mixed


def apply_gain(y: np.ndarray, gain_db: float) -> np.ndarray:
    factor = np.float32(10.0 ** (gain_db / 20.0))
    return (y * factor).astype(np.float32)


def normalize_prevent_clipping(y: np.ndarray, max_peak: float = 0.95, min_peak: float = 0.25) -> np.ndarray:
    """Normalisasi aman anti-clipping dengan mempertahankan variasi volume wajar."""
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > max_peak:
        y = (y * np.float32(max_peak / peak)).astype(np.float32)
    elif 1e-6 < peak < min_peak:
        y = (y * np.float32(0.50 / peak)).astype(np.float32)
    return np.clip(y, -max_peak, max_peak).astype(np.float32)


def augment_waveform(
    y: np.ndarray,
    params: dict,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Menerapkan rangkaian augmentasi pitch-preserving sesuai ``params``."""
    out = librosa.util.fix_length(y.astype(np.float32), size=AUDIO_SAMPLES)
    if params["apply_time_stretch"]:
        out = apply_time_stretch(out, params["time_stretch_rate"])
    if params["apply_time_shift"]:
        out = apply_time_shift(out, params["time_shift_ms"], params["time_shift_direction"], sr=sr)
    if params["apply_room_reverb"]:
        out = apply_room_reverb(
            out,
            rt60_s=params["reverb_rt60_s"],
            predelay_ms=params["reverb_predelay_ms"],
            wet_mix=params["reverb_wet_mix"],
            rng=rng,
            sr=sr,
        )
    if params["apply_background_noise"]:
        out = apply_additive_noise(out, params["noise_type"], params["noise_snr_db"], rng)
    if params["apply_random_gain"]:
        out = apply_gain(out, params["gain_db"])
    out = librosa.util.fix_length(out, size=AUDIO_SAMPLES)
    return normalize_prevent_clipping(out)


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_recording_group_isolation(rows: list[dict[str, str]]) -> None:
    """Memastikan nol irisan ``recording_group`` antara train, val, dan test."""
    groups_by_split = {s: set() for s in ("train", "val", "test")}
    for row in rows:
        split = row.get("split", "")
        group = row.get("recording_group", "").strip()
        if split in groups_by_split:
            if not group:
                raise ValueError(f"recording_group kosong pada baris: {row.get('output')}")
            groups_by_split[split].add(group)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = groups_by_split[a] & groups_by_split[b]
        if overlap:
            raise RuntimeError(
                f"Data leakage terdeteksi: {len(overlap)} recording_group muncul di {a} dan {b}"
            )


def run_offline_audio_augmentation(
    input_manifest: Path = DEFAULT_INPUT_MANIFEST,
    output_manifest: Path = DEFAULT_OUTPUT_MANIFEST,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = SEED,
) -> dict:
    """Menjalankan pipeline augmentasi audio offline dan menulis manifest baru."""
    with input_manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        base_fieldnames = list(reader.fieldnames or [])
        original_rows = list(reader)

    if not original_rows:
        raise ValueError(f"Manifest kosong: {input_manifest}")
    verify_recording_group_isolation(original_rows)

    fieldnames = list(base_fieldnames)
    for col in EXTRA_MANIFEST_COLUMNS:
        if col not in fieldnames:
            fieldnames.append(col)

    output_dir.mkdir(parents=True, exist_ok=True)
    new_rows: list[dict[str, str]] = []
    stats = Counter()

    for row in original_rows:
        orig_copy = dict(row)
        orig_copy["is_augmented"] = "False"
        orig_copy["parent_output"] = ""
        orig_copy["augmentation_index"] = ""
        orig_copy["augmentation_params"] = ""
        new_rows.append(orig_copy)
        stats[f"orig_{row['split']}"] += 1

        n_aug = augmentation_count(row)
        if n_aug <= 0:
            continue

        src_rel = Path(row["output"])
        src_path = src_rel if src_rel.is_absolute() else ROOT / src_rel
        y, sr = sf.read(str(src_path), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1).astype(np.float32)
        if sr != SAMPLE_RATE:
            y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
        y = librosa.util.fix_length(y, size=AUDIO_SAMPLES)

        cat = category_from_label(row["chord_label_aligned"])
        chord = row["chord_label_aligned"]
        dest_folder = output_dir / cat / chord
        dest_folder.mkdir(parents=True, exist_ok=True)
        stem = src_path.stem

        for aug_idx in range(1, n_aug + 1):
            rng = deterministic_rng(row, aug_idx, seed=seed)
            params = sample_augmentation_params(rng)
            aug_y = augment_waveform(y, params, rng, sr=SAMPLE_RATE)

            dest_file = dest_folder / f"{stem}__aug_{aug_idx:02d}.wav"
            sf.write(str(dest_file), aug_y, SAMPLE_RATE, subtype="PCM_16")
            try:
                rel_output = dest_file.relative_to(ROOT).as_posix()
            except ValueError:
                rel_output = dest_file.as_posix()

            aug_row = dict(row)
            aug_row["source"] = "offline_aug"
            aug_row["output"] = rel_output
            aug_row["output_peak"] = f"{float(np.max(np.abs(aug_y))):.6f}"
            aug_row["padded_samples"] = "0"
            aug_row["file_sha256"] = _sha256_file(dest_file)
            aug_row["sha256"] = aug_row["file_sha256"]
            aug_row["split"] = "train"
            aug_row["recording_group"] = row["recording_group"]
            aug_row["chord_label_aligned"] = row["chord_label_aligned"]
            aug_row["kategori_5"] = row["kategori_5"]
            aug_row["is_multimodal_paired"] = row["is_multimodal_paired"]
            aug_row["is_augmented"] = "True"
            aug_row["parent_output"] = row["output"]
            aug_row["augmentation_index"] = str(aug_idx)
            aug_row["augmentation_params"] = json.dumps(params, sort_keys=True)
            new_rows.append(aug_row)

            stats["aug_created"] += 1
            stats[f"aug_cat_{cat}"] += 1

    verify_recording_group_isolation(new_rows)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(new_rows)

    summary = {
        "input_manifest": str(input_manifest),
        "output_manifest": str(output_manifest),
        "output_dir": str(output_dir),
        "original_total": len(original_rows),
        "augmented_created": stats["aug_created"],
        "new_total": len(new_rows),
        "split_counts_new": dict(Counter(r["split"] for r in new_rows)),
        "paired_train_new": sum(
            1 for r in new_rows if r["split"] == "train" and is_truthy(r["is_multimodal_paired"])
        ),
        "augmented_by_category": {k: stats[f"aug_cat_{k}"] for k in ("major", "minor", "sus", "#", "7")},
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline pitch-preserving audio augmentation for guitar chords")
    parser.add_argument("--input-manifest", type=Path, default=DEFAULT_INPUT_MANIFEST)
    parser.add_argument("--output-manifest", type=Path, default=DEFAULT_OUTPUT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    summary = run_offline_audio_augmentation(
        input_manifest=args.input_manifest,
        output_manifest=args.output_manifest,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
