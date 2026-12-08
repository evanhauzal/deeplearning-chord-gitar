"""Pindahkan gambar chord *_sus dari kategori # ke kategori sus."""

import csv
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "DATASET_GABUNGAN/GAMBAR"
METADATA = ROOT / "DATASET_GABUNGAN/metadata_gambar.csv"
REPORTS = ROOT / "DATASET_STAGE2E_REPORTS"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    with METADATA.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows, fields = list(reader), list(reader.fieldnames)
    paths = [(ROOT / row["output"]).resolve() for row in rows]
    actual = {p.resolve() for p in IMAGES.rglob("*") if p.is_file()}
    require(len(paths) == len(set(paths)) and set(paths) == actual, "Metadata gambar missing/orphan/duplikat")
    changes = []
    for row, source in zip(rows, paths):
        require(source.is_relative_to(IMAGES), f"Path di luar GAMBAR: {source}")
        require(digest(source) == row["file_sha256"], f"Hash berbeda: {source}")
        if row["chord"].endswith("_sus") and row["category"] != "sus":
            destination = IMAGES / "sus" / row["chord"] / source.name
            require(not destination.exists(), f"Tabrakan tujuan: {destination}")
            changes.append({"old_output": row["output"], "output": destination.relative_to(ROOT).as_posix(),
                            "old_category": row["category"], "category": "sus", "chord_label": row["chord"],
                            "file_sha256": row["file_sha256"]})
            row.update(category="sus", output=destination.relative_to(ROOT).as_posix())
    if not changes:
        print("Semua gambar sus sudah berada pada kategori sus.")
        return
    REPORTS.mkdir(exist_ok=True)
    backup = REPORTS / "metadata_gambar_before.csv"
    require(not backup.exists(), "Backup sudah ada; periksa jurnal sebelum melanjutkan")
    shutil.copy2(METADATA, backup)
    (REPORTS / "move_manifest.json").write_text(json.dumps(changes, indent=2), encoding="utf-8")
    with (REPORTS / "operations.jsonl").open("a", encoding="utf-8") as journal:
        for change in changes:
            source, destination = ROOT / change["old_output"], ROOT / change["output"]
            require(not destination.exists() and digest(source) == change["file_sha256"], "File berubah selama pemindahan")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
            journal.write(json.dumps(change) + "\n")
            journal.flush()
    for source_folder in {Path(ROOT / c["old_output"]).parent for c in changes}:
        if not any(source_folder.iterdir()):
            source_folder.rmdir()
    pending = METADATA.with_suffix(".csv.tmp")
    with pending.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(METADATA)
    with METADATA.open(encoding="utf-8", newline="") as handle:
        persisted = list(csv.DictReader(handle))
    expected = {(ROOT / row["output"]).resolve() for row in persisted}
    require(expected == {p.resolve() for p in IMAGES.rglob("*") if p.is_file()}, "Verifikasi missing/orphan gagal")
    for row in persisted:
        path = ROOT / row["output"]
        require(digest(path) == row["file_sha256"], f"Hash berubah: {path}")
        require(path.relative_to(IMAGES).parts[:2] == (row["category"], row["chord"]), "Kategori/path berbeda")
        if row["chord"].endswith("_sus"):
            require(row["category"] == "sus", "Gambar sus masih di luar kategori sus")
    result = {"passed": True, "moved_images": len(changes), "image_total": len(persisted),
              "sus_images": sum(r["category"] == "sus" for r in persisted),
              "missing_paths": 0, "orphan_files": 0, "file_hashes_verified": len(persisted)}
    (REPORTS / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
