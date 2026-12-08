"""Normalisasi label aktif: python -m ml_research.normalize_labels_stage2d --apply.

sus2 -> sus; maj7 -> 7 (data 7 tetap); hapus sus4 dan min7.
Berlaku pada AUDIO dan GAMBAR, termasuk kategori #. Tanpa --apply hanya audit.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "DATASET_GABUNGAN"
REPORTS = ROOT / "DATASET_STAGE2D_REPORTS"
CATEGORIES = ("major", "minor", "sus", "#", "7")
SOURCES = ("guitarset", "mandiri", "mandiri_tambahan")
RULE = "sus2_to_sus__maj7_to_7__remove_sus4_min7_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames)


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def inventory(folder):
    return {p.resolve() for p in folder.rglob("*") if p.is_file()}


def bounded(text, folder):
    path = (ROOT / text).resolve()
    require(path.is_relative_to(folder.resolve()), f"Path di luar folder: {text}")
    return path


def normalized_chord(chord):
    root, quality = chord.rsplit("_", 1)
    if quality in ("sus4", "min7"):
        return None
    return root + "_" + {"sus2": "sus", "maj7": "7"}.get(quality, quality)


def audit_inventory(modality, rows, normalized=False):
    folder = DATASET / modality
    paths = [bounded(r["output"], folder) for r in rows]
    require(len(paths) == len(set(paths)), f"Metadata duplikat: {modality}")
    require(set(paths) == inventory(folder), f"Path hilang/orphan: {modality}")
    for row, path in zip(rows, paths):
        require(path.relative_to(folder).parts[:2] == (row["category"], row["chord"]), f"Label/path berbeda: {path}")
        require(digest(path) == row["file_sha256"], f"Hash berubah: {path}")
        if modality == "AUDIO":
            require(row["source"] in SOURCES, f"Sumber audio tidak diizinkan: {row['source']}")
        if normalized:
            require(normalized_chord(row["chord"]) == row["chord"], f"Label lama masih aktif: {row['chord']}")
            require(row["chord_label"] == row["chord"] and row["stage2d_rule"] == RULE, "Metadata label tidak konsisten")
    return {"files": len(paths), "metadata_rows": len(rows), "missing_paths": 0,
            "orphan_files": 0, "duplicate_paths": 0, "file_hashes_verified": len(rows)}


def make_plan(modality, rows):
    folder = DATASET / modality
    kept, actions = [], []
    for original in rows:
        source = bounded(original["output"], folder)
        chord = normalized_chord(original["chord"])
        action = {"modality": modality, "action": "delete" if chord is None else "keep",
                  "original_output": original["output"], "output": "", "original_chord": original["chord"],
                  "chord_label": chord or "", "category": original["category"],
                  "source": original["source"], "file_sha256": original["file_sha256"]}
        if chord is not None:
            destination = folder / original["category"] / chord / source.name
            row = dict(original, output=relative(destination), chord=chord, chord_label=chord,
                       stage2d_original_chord=original["chord"], stage2d_rule=RULE)
            kept.append(row)
            action["output"] = row["output"]
            if source != destination:
                action["action"] = "move"
                require(not destination.exists(), f"Destination sudah ada: {destination}")
        actions.append(action)
    outputs = [r["output"] for r in kept]
    require(len(outputs) == len(set(outputs)), f"Tabrakan tujuan: {modality}")
    if modality == "AUDIO":
        for key in ("file_sha256", "sha256"):
            require(len({r[key] for r in kept}) == len(kept), f"Duplikasi hash audio: {key}")
    return kept, actions


def prune_empty(folder):
    removed = []
    for path in sorted((p for p in folder.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if not any(path.iterdir()):
            path.rmdir()
            removed.append(relative(path))
    return removed


def report(data, actions, verification):
    counts = Counter((r["source"], r["category"]) for r in data["AUDIO"])
    distribution = [{"source": s, **{c: counts[s, c] for c in CATEGORIES},
                     "total": sum(counts[s, c] for c in CATEGORIES)} for s in SOURCES]
    audio = Counter((r["category"], r["chord_label"]) for r in data["AUDIO"])
    images = Counter((r["category"], r["chord_label"]) for r in data["GAMBAR"])
    comparison = []
    for category, chord in sorted(set(audio) | set(images), key=lambda pair: (CATEGORIES.index(pair[0]), pair[1])):
        a, i = audio[category, chord], images[category, chord]
        comparison.append({"category": category, "chord_label": chord, "audio": a, "gambar": i,
                           "status": "berpasangan" if a and i else "audio saja" if a else "gambar saja"})
    summary = {"audio_total": len(data["AUDIO"]), "image_total": len(data["GAMBAR"]),
               "actions": {m: dict(Counter(a["action"] for a in actions if a["modality"] == m)) for m in data},
               "deleted_by_quality": {m: dict(Counter(a["original_chord"].rsplit("_", 1)[1] for a in actions
                                                       if a["modality"] == m and a["action"] == "delete")) for m in data},
               "audio_by_source_category": distribution,
               "pairing_classes": dict(Counter(r["status"] for r in comparison)), "verification": verification}
    save_json(REPORTS / "summary.json", summary)
    write_csv(REPORTS / "counts_by_source_category.csv", distribution)
    write_csv(REPORTS / "audio_vs_gambar.csv", comparison)
    lines = ["# Tahap 2D: normalisasi label", "",
             "Aturan pengguna: sus + sus2 -> sus; 7 + maj7 -> 7; hapus sus4 dan min7.",
             "Aturan berlaku untuk AUDIO dan GAMBAR, termasuk root sharp pada kategori #.",
             "Ini penggabungan kelas sesuai permintaan; raw_label dan stage2d_original_chord mempertahankan label asal.", "",
             f"Audio: **{len(data['AUDIO'])}**; gambar: **{len(data['GAMBAR'])}**.", "",
             "| Sumber | major | minor | sus | # | 7 | Total |", "|---|---:|---:|---:|---:|---:|---:|"]
    lines += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in distribution]
    lines += ["| **Total** | " + " | ".join(str(sum(r[c] for r in distribution)) for c in (*CATEGORIES, "total")) + " |",
              "", "## AUDIO vs GAMBAR", "",
              "| Kategori | chord_label | AUDIO | GAMBAR | Status |", "|---|---|---:|---:|---|"]
    lines += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in comparison]
    lines += ["", "## Metadata dan audit", "",
              "Metadata aktif: DATASET_GABUNGAN/metadata_audio.csv dan DATASET_GABUNGAN/metadata_gambar.csv.",
              "Kolom chord dan chord_label berisi label hasil penggabungan; output menunjuk lokasi aktif.",
              "Kolom raw_label, stage2d_original_chord, dan stage2b/stage2c mencatat provenance/riwayat.",
              "Snapshot metadata sebelum perubahan dan manifest semua tindakan tersedia di folder laporan ini.",
              "cleaned_audio_path tetap menunjuk salinan asal pada TEMP_AUDIO_CLEANED.",
              f"Verifikasi: {json.dumps(verification, ensure_ascii=False)}", ""]
    text = "\n".join(lines)
    (REPORTS / "summary.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    REPORTS.mkdir(exist_ok=True)
    require(not (REPORTS / "metadata_audio_before.csv").exists(), "Tahap 2D sudah dimulai; periksa laporan/jurnal sebelum menjalankan ulang")
    data, before, fields, actions = {}, {}, {}, []
    for modality, name in (("AUDIO", "audio"), ("GAMBAR", "gambar")):
        metadata = DATASET / f"metadata_{name}.csv"
        if not metadata.exists() and modality == "GAMBAR":
            metadata = ROOT / "AUDIO_STAGE2_REPORTS/metadata_gambar.csv"
        before[modality], fields[modality] = read_csv(metadata)
        audit_inventory(modality, before[modality])
        data[modality], planned = make_plan(modality, before[modality])
        actions.extend(planned)
    write_csv(REPORTS / "action_manifest.csv", actions)
    print(json.dumps({m: {"before": len(before[m]), "after": len(data[m]),
                          "actions": dict(Counter(a["action"] for a in actions if a["modality"] == m))}
                      for m in data}, indent=2), flush=True)
    if not args.apply:
        return
    for modality, name in (("AUDIO", "audio"), ("GAMBAR", "gambar")):
        write_csv(REPORTS / f"metadata_{name}_before.csv", before[modality], fields[modality])
    with (REPORTS / "operations.jsonl").open("a", encoding="utf-8") as journal:
        for item in actions:
            if item["action"] == "keep":
                continue
            source = bounded(item["original_output"], DATASET / item["modality"])
            require(digest(source) == item["file_sha256"], f"File berubah saat operasi: {source}")
            if item["action"] == "delete":
                source.unlink()
            else:
                destination = bounded(item["output"], DATASET / item["modality"])
                require(not destination.exists(), f"Tujuan sudah ada: {destination}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source), str(destination))
            journal.write(json.dumps(item) + "\n")
            journal.flush()
    removed = []
    for modality, name in (("AUDIO", "audio"), ("GAMBAR", "gambar")):
        removed.extend(prune_empty(DATASET / modality))
        output_fields = list(dict.fromkeys(fields[modality] + ["chord_label", "stage2d_original_chord", "stage2d_rule"]))
        write_csv(DATASET / f"metadata_{name}.csv", data[modality], output_fields)
        data[modality], _ = read_csv(DATASET / f"metadata_{name}.csv")
    save_json(REPORTS / "empty_directories_removed.json", removed)
    verification = {m: audit_inventory(m, data[m], normalized=True) for m in data}
    verification["passed"] = True
    for item in actions:
        if item["action"] != "keep":
            require(not (ROOT / item["original_output"]).exists(), f"File lama masih ada: {item['original_output']}")
    for row in data["AUDIO"]:
        require((ROOT / row["cleaned_audio_path"]).is_file(), f"Salinan asal hilang: {row['cleaned_audio_path']}")
    save_json(REPORTS / "verification.json", verification)
    report(data, actions, verification)


if __name__ == "__main__":
    main()
