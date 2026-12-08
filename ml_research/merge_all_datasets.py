"""Tahap 2: audit gambar, perbaikan audio, lalu gabungkan AUDIO dan GAMBAR.

python -m ml_research.merge_all_datasets --audit-images-only
python -m ml_research.merge_all_datasets
Dependensi Tahap 1 ditambah Pillow. Tidak membuat pembagian train/test baru.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import warnings

from ml_research import process_audio_stage1 as stage1
import librosa
import numpy as np
from PIL import Image
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "AUDIO_STAGE2_REPORTS"
FINAL = ROOT / "DATASET_GABUNGAN"
CATEGORIES = stage1.CLASSES
IMAGE_SOURCES = ("guitar-chords-dataset", "Chord_Labeled", "INDOOR_labeled")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
CHROMA_RULE = "chroma_cqt_norm_none_temporal_mean_gt_0.40_max_min_3_v1"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def image_label(path, source):
    raw = path.parent.name if source == "guitar-chords-dataset" else re.sub(r"_\d+$", "", path.stem)
    category, chord = stage1.parse_chord(raw)
    return raw, category, chord


def image_paths(folder):
    return sorted(p for p in folder.rglob("*") if p.is_file()
                  and not any(part.startswith(".") for part in p.relative_to(folder).parts)
                  and p.suffix.lower() in IMAGE_EXTENSIONS)


def audit_images():
    REPORTS.mkdir(exist_ok=True)
    inventory, audits = [], {}
    for source in IMAGE_SOURCES:
        folder = ROOT / source
        paths = image_paths(folder) if folder.exists() else []
        raw_counts, split_counts, errors = Counter(), Counter(), []
        for path in paths:
            relative = path.relative_to(folder)
            raw = path.parent.name if source == "guitar-chords-dataset" else re.sub(r"_\d+$", "", path.stem)
            split = relative.parts[0] if len(relative.parts) > 1 else "unspecified"
            row = {"source": source, "input_path": path.relative_to(ROOT).as_posix(),
                   "original_split": split, "raw_label": raw, "status": "ok"}
            raw_counts[raw] += 1
            split_counts[split] += 1
            try:
                _, category, chord = image_label(path, source)
                row.update(category=category, chord=chord)
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    image.load()
                    row.update(width=image.width, height=image.height, image_mode=image.mode, image_format=image.format)
                    rgb = image.convert("RGB")
                    fingerprint = f"{image.width}x{image.height}:RGB:".encode() + rgb.tobytes()
                    row["pixel_sha256"] = hashlib.sha256(fingerprint).hexdigest()
                row["file_sha256"] = file_hash(path)
            except Exception as exc:
                row.update(status="excluded", reason=f"{type(exc).__name__}: {exc}")
                errors.append({"input": row["input_path"], "reason": row["reason"]})
            inventory.append(row)
        missing_splits = [s for s in ("train", "valid", "test") if not (folder / s).exists()] if source == "guitar-chords-dataset" else []
        audits[source] = {"present": folder.exists(), "image_count": len(paths),
                          "extensions": dict(Counter(p.suffix.lower() for p in paths)),
                          "raw_labels": dict(sorted(raw_counts.items())), "original_splits": dict(split_counts),
                          "missing_splits": missing_splits, "excluded_images": errors}
    write_csv(REPORTS / "image_inventory.csv", inventory)
    save_json(REPORTS / "image_audit.json", audits)
    lines = ["# Audit gambar sebelum penyalinan", ""]
    for source, audit in audits.items():
        lines += [f"## {source}", f"Jumlah: {audit['image_count']}; split: {audit['original_splits']}",
                  "Label mentah: " + ", ".join(f"{label} ({n})" for label, n in audit["raw_labels"].items()),
                  f"Split tidak tersedia: {audit['missing_splits']}; gambar ditolak: {len(audit['excluded_images'])}", ""]
    (REPORTS / "image_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    return inventory


def validate_audio(path, expected_hash=None):
    info = sf.info(path)
    if (info.format, info.subtype, info.samplerate, info.channels, info.frames) != ("WAV", "PCM_16", 22050, 1, 22050):
        raise ValueError(f"Format audio tidak sesuai: {path}")
    pcm, _ = sf.read(path, dtype="int16")
    peak = float(np.max(np.abs(pcm.astype(np.float64))) / 32768)
    if abs(peak - 0.95) > 1 / 32768:
        raise ValueError(f"Peak tidak sesuai: {path}")
    digest = hashlib.sha256(pcm.tobytes()).hexdigest()
    if expected_hash and digest != expected_hash:
        raise ValueError(f"Hash PCM berbeda: {path}")
    return digest, peak


def recover_sus(stage1_rows):
    rows = []
    candidates = [r for r in stage1_rows if r["source"] == "mandiri_tambahan"
                  and r["reason"] == "ambiguous_sus2_or_sus4"]
    for original in candidates:
        path = ROOT / original["input"]
        raw = stage1.manual_label(path, additional=True)
        match = re.fullmatch(r"([A-G])\s*[Ss][Uu][Ss]", raw)
        if not match:
            raise ValueError(f"Label Sus tidak dikenali: {raw}")
        chord = match[1] + "_sus"
        y = stage1.load_audio(path)
        offset, evidence = stage1.select_onset(y)
        clip = y[offset:offset + 22050].astype(np.float64)
        peak = float(np.max(np.abs(clip)))
        if peak < 1e-4:
            raise ValueError(f"Rekaman Sus hening: {path}")
        padding = 22050 - len(clip)
        pcm = np.rint(np.pad(clip * (0.95 / peak), (0, padding)) * 32768).astype(np.int16)
        identifier = hashlib.sha256(original["input"].encode()).hexdigest()[:12]
        destination = ROOT / "TEMP_AUDIO_CLEANED" / "mandiri_tambahan" / "sus" / chord / f"{chord}_{identifier}.wav"
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(pcm.tobytes()).hexdigest()
        if destination.exists():
            validate_audio(destination, digest)
        else:
            with destination.open("xb") as handle:
                sf.write(handle, pcm, 22050, format="WAV", subtype="PCM_16")
        digest, output_peak = validate_audio(destination, digest)
        row = {key: "" for key in stage1.FIELDS}
        row.update(source="mandiri_tambahan", input=original["input"], raw_label=raw,
                   label_origin="stage2_user_authorized_unspecified_sus", category="sus", chord=chord,
                   status="ok", output=destination.relative_to(ROOT).as_posix(), segment_start=0,
                   segment_end=len(y) / 22050, crop_start=offset / 22050, padded_samples=padding,
                   pre_normalization_peak=peak, output_peak=output_peak, sha256=digest, **evidence)
        rows.append(row)
    write_csv(REPORTS / "recovered_sus.csv", rows, stage1.FIELDS)
    print(f"Sus dipulihkan: {len(rows)}", flush=True)
    return rows


def isolated_duplicate_plan(rows):
    mapping = json.loads((ROOT / "AUDIO_STAGE1_REPORTS/shared_recording_identities.json").read_text(encoding="utf-8"))
    counterpart = {r["mix_input"]: r["isolated_input"] for r in mapping}
    by_input = {r["input"]: r for r in rows if r["source"] == "isolated_guitar_chords"}
    plan = {}
    for row in rows:
        if row["source"] != "guitar_chord_mix" or row["input"] not in counterpart:
            continue
        keeper = by_input.get(counterpart[row["input"]])
        if keeper is None:
            raise ValueError(f"Duplikat tidak memiliki salinan utama: {row['input']}")
        if (keeper["category"], keeper["chord"]) != (row["category"], row["chord"]):
            raise ValueError(f"Konflik label duplikat: {row['input']}")
        validate_audio(ROOT / keeper["output"], keeper["sha256"])
        plan[row["output"]] = {"reason": "duplicate_origin_isolated_chords", "kept_output": keeper["output"],
                               "matched_original_input": keeper["input"]}
    return plan


def chroma_profile(y, sr=22050):
    with warnings.catch_warnings():
        # CQT melakukan zero-padding pada oktaf bawah untuk klip 1 detik.
        warnings.filterwarnings("ignore", message=r"n_fft=.*is too large.*", category=UserWarning)
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512, n_chroma=12,
                                          n_octaves=7, bins_per_octave=36, norm=None, tuning=0.0)
    profile = np.mean(chroma, axis=1)
    if not np.isfinite(profile).all():
        raise ValueError("Profil chroma mengandung nilai non-finite")
    peak = float(np.max(profile))
    active = np.flatnonzero(profile > 0.4 * peak).tolist() if peak > 0 else []
    return profile.tolist(), active


def evaluate_chroma(row):
    path = ROOT / row["output"]
    validate_audio(path, row["sha256"])
    y, rate = sf.read(path, dtype="float32")
    profile, active = chroma_profile(y, rate)
    return {"output": row["output"], "sha256": row["sha256"], "rule": CHROMA_RULE,
            "profile": profile, "active_pitch_classes": active,
            "active_pitch_names": [stage1.PITCH_NAMES[i] for i in active],
            "active_count": len(active), "keep": len(active) >= 3}


def filter_idmt(rows, workers):
    targets = [r for r in rows if r["source"] == "idmt"
               and r["texture_evidence"] == "chord_csv_only_texture_unavailable"]
    cache_path = REPORTS / "idmt_chroma_decisions.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            decision = json.loads(line)
            cache[decision["output"]] = decision
    pending = [r for r in targets if r["output"] not in cache
               or cache[r["output"]].get("rule") != CHROMA_RULE
               or cache[r["output"]].get("sha256") != r["sha256"]]
    print(f"Filter chroma IDMT: {len(targets)} klip, {len(pending)} perlu dihitung", flush=True)
    with cache_path.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=workers) as pool:
        for index, decision in enumerate(pool.map(evaluate_chroma, pending), 1):
            handle.write(json.dumps(decision) + "\n")
            handle.flush()
            cache[decision["output"]] = decision
            if index % 250 == 0:
                print(f"  Chroma {index}/{len(pending)}", flush=True)
    decisions = {r["output"]: cache[r["output"]] for r in targets}
    print(f"  Lolos: {sum(d['keep'] for d in decisions.values())}; ditolak: {sum(not d['keep'] for d in decisions.values())}", flush=True)
    return decisions


def apply_removals(rows, removal_plan):
    """Hapus hanya WAV hasil Tahap 1 yang hash-nya terverifikasi; jurnal sebelum unlink."""
    journal_path = REPORTS / "removed_cleaned_audio.jsonl"
    previous = {}
    if journal_path.exists():
        previous = {r["output"]: r for r in map(json.loads, journal_path.read_text(encoding="utf-8").splitlines())}
    by_output = {r["output"]: r for r in rows}
    cleaned = (ROOT / "TEMP_AUDIO_CLEANED").resolve()
    with journal_path.open("a", encoding="utf-8") as journal:
        for output, reason in removal_plan.items():
            row = by_output[output]
            path = ROOT / output
            if not path.resolve().is_relative_to(cleaned) or path.suffix.lower() != ".wav":
                raise ValueError(f"Target hapus di luar hasil audio: {path}")
            if path.exists():
                validate_audio(path, row["sha256"])
                if output not in previous:
                    entry = {"output": output, "input": row["input"], "sha256": row["sha256"], **reason}
                    journal.write(json.dumps(entry) + "\n")
                    journal.flush()
                path.unlink()
            elif output not in previous or previous[output]["sha256"] != row["sha256"]:
                raise FileNotFoundError(f"Output hilang tanpa catatan penghapusan: {output}")
    write_csv(REPORTS / "excluded_audio.csv", [
        {"source": by_output[path]["source"], "input": by_output[path]["input"], "output": path, **reason}
        for path, reason in removal_plan.items()
    ])


def copy_verified(source, destination):
    digest = file_hash(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if file_hash(destination) != digest:
            raise ValueError(f"File tujuan sudah ada dengan isi berbeda: {destination}")
    else:
        with source.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    if file_hash(destination) != digest:
        raise ValueError(f"Verifikasi salinan gagal: {destination}")
    return digest


def source_split(row):
    parts = Path(row["input"]).parts
    if row["source"] == "isolated_guitar_chords":
        return parts[2]
    if row["source"] == "guitarset":
        return "train"
    return "unspecified"


def merge_audio(rows, decisions):
    metadata = []
    for row in rows:
        source = ROOT / row["output"]
        validate_audio(source, row["sha256"])
        token = hashlib.sha256(row["output"].encode()).hexdigest()[:16]
        destination = FINAL / "AUDIO" / row["category"] / row["chord"] / f"{row['source']}_{token}.wav"
        digest = copy_verified(source, destination)
        record = {**row, "cleaned_audio_path": row["output"], "output": destination.relative_to(ROOT).as_posix(),
                  "original_split": source_split(row), "file_sha256": digest,
                  "recording_group": hashlib.sha256((row["input"] + ("|" + row["segment"].rsplit("_seg", 1)[0] if row["source"] == "guitarset" else "")).encode()).hexdigest()}
        if row["output"] in decisions:
            decision = decisions[row["output"]]
            record.update(polyphony_rule=CHROMA_RULE, active_pitch_count=decision["active_count"],
                          active_pitch_names=" ".join(decision["active_pitch_names"]))
        metadata.append(record)
    write_csv(REPORTS / "metadata_audio.csv", metadata)
    write_csv(REPORTS / "active_cleaned_audio.csv", rows)
    return metadata


def merge_images(inventory):
    metadata = []
    for row in inventory:
        if row["status"] != "ok":
            continue
        source = ROOT / row["input_path"]
        token = hashlib.sha256(row["input_path"].encode()).hexdigest()[:16]
        destination = FINAL / "GAMBAR" / row["category"] / row["chord"] / f"{row['source']}_{token}{source.suffix.lower()}"
        if file_hash(source) != row["file_sha256"]:
            raise ValueError(f"Gambar berubah sejak audit: {source}")
        digest = copy_verified(source, destination)
        metadata.append({**row, "output": destination.relative_to(ROOT).as_posix(), "file_sha256": digest,
                         "recording_group": row["pixel_sha256"]})
    write_csv(REPORTS / "metadata_gambar.csv", metadata)
    return metadata


def verify_final(audio, images):
    expected = {r["output"] for r in audio + images}
    actual = {p.relative_to(ROOT).as_posix() for p in FINAL.rglob("*") if p.is_file()}
    if actual != expected or len(expected) != len(audio) + len(images):
        raise ValueError(f"Manifest/file akhir berbeda: missing={len(expected-actual)}, extra={len(actual-expected)}")
    cleaned_expected = {r["cleaned_audio_path"] for r in audio}
    cleaned_actual = {p.relative_to(ROOT).as_posix() for p in (ROOT / "TEMP_AUDIO_CLEANED").rglob("*.wav")}
    if cleaned_expected != cleaned_actual:
        raise ValueError("TEMP_AUDIO_CLEANED berbeda dari manifest audio aktif")
    for row in audio:
        validate_audio(ROOT / row["output"], row["sha256"])
    for row in images:
        if file_hash(ROOT / row["output"]) != row["file_sha256"]:
            raise ValueError(f"Gambar akhir tidak identik: {row['output']}")
    origins = [r["input"] for r in audio if "isolated" in r["source"] or "/isolated-chords/" in r["input"]]
    if any("/isolated-chords/" in value for value in origins):
        raise ValueError("Masih ada duplikat asal isolated-chords dari sumber mix")
    return {"passed": True, "verified_audio": len(audio), "verified_images": len(images),
            "verified_active_cleaned_audio": len(cleaned_actual), "errors": []}


def summarize(audio, images, removals, decisions, recovered, verification):
    counts = {}
    lines = ["| Jenis/sumber | " + " | ".join(CATEGORIES) + " | Total |", "|---|---:|---:|---:|---:|---:|---:|"]
    for kind, metadata in (("AUDIO", audio), ("GAMBAR", images)):
        counts[kind] = {}
        for source in sorted({r["source"] for r in metadata}):
            count = Counter(r["category"] for r in metadata if r["source"] == source)
            counts[kind][source] = {c: count[c] for c in CATEGORIES}
            lines.append(f"| {kind}/{source} | " + " | ".join(str(count[c]) for c in CATEGORIES) + f" | {sum(count.values())} |")
        total = Counter(r["category"] for r in metadata)
        lines.append(f"| **TOTAL {kind}** | " + " | ".join(str(total[c]) for c in CATEGORIES) + f" | **{len(metadata)}** |")
    summary = {"counts": counts, "audio_total": len(audio), "image_total": len(images), "recovered_sus": len(recovered),
               "removed_audio_reasons": dict(Counter(r["reason"] for r in removals.values())),
               "idmt_chroma": {"tested": len(decisions), "passed": sum(d["keep"] for d in decisions.values()),
                              "rejected": sum(not d["keep"] for d in decisions.values()), "rule": CHROMA_RULE},
               "verification": verification}
    save_json(REPORTS / "summary.json", summary)
    save_json(REPORTS / "verification.json", verification)
    (REPORTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "counts"}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-images-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.audit_images_only:
        audit_images()
        return 0
    audit_path = REPORTS / "image_inventory.csv"
    if not audit_path.exists():
        parser.error("Jalankan --audit-images-only dan baca laporan sebelum penggabungan.")
    if args.workers < 1:
        parser.error("--workers minimal 1")
    inventory = read_csv(audit_path)
    original = read_csv(ROOT / "AUDIO_STAGE1_REPORTS/manifest.csv")
    rows = [r for r in original if r["status"] == "ok"]
    recovered = recover_sus(original)
    rows.extend(recovered)
    removals = isolated_duplicate_plan(rows)
    print(f"Duplikat isolated-chords terkonfirmasi: {len(removals)}; salinan isolated_guitar_chords dipertahankan", flush=True)
    decisions = filter_idmt(rows, args.workers)
    for output, decision in decisions.items():
        if not decision["keep"]:
            removals[output] = {"reason": "idmt_fewer_than_3_active_pitch_classes", "active_pitch_count": decision["active_count"]}
    # Salinan persis dari rekaman mandiri juga disatukan bila labelnya sama.
    hashes = {}
    for row in rows:
        if row["output"] in removals:
            continue
        key = (row["sha256"], row["category"], row["chord"])
        if key in hashes:
            keeper = hashes[key]
            validate_audio(ROOT / keeper["output"], keeper["sha256"])
            removals[row["output"]] = {"reason": "exact_pcm_duplicate_same_label", "kept_output": keeper["output"]}
        else:
            hashes[key] = row
    apply_removals(rows, removals)
    active = [r for r in rows if r["output"] not in removals]
    for kind in ("AUDIO", "GAMBAR"):
        for category in CATEGORIES:
            (FINAL / kind / category).mkdir(parents=True, exist_ok=True)
    audio = merge_audio(active, decisions)
    images = merge_images(inventory)
    verification = verify_final(audio, images)
    summarize(audio, images, removals, decisions, recovered, verification)
    return 0


if __name__ == "__main__":
    sys.exit(main())
