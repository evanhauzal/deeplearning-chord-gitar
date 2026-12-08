"""Evaluasi rekaman sendiri berdasarkan manifest_stem.csv."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from tuner import SR, cek_file, label_cent

REQUIRED_COLUMNS = {
    "file",
    "senar",
    "f_target_hz",
    "selisih_cent_acuan",
    "alat_acuan",
    "gitar",
    "ruangan",
    "kondisi_noise",
    "jarak_mikrofon_cm",
    "tanggal",
}


def evaluate_manifest(manifest_path: str, tol: float = 5.0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest_path_obj = Path(manifest_path).resolve()
    base_dir = manifest_path_obj.parent
    df = pd.read_csv(manifest_path_obj)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError("Kolom manifest kurang: " + ", ".join(sorted(missing)))

    rows = []
    for r in df.itertuples(index=False):
        audio_path = Path(str(r.file))
        if not audio_path.is_absolute():
            audio_path = base_dir / audio_path

        acuan = float(r.selisih_cent_acuan)
        label_acuan = label_cent(acuan, tol)

        if not audio_path.exists():
            rows.append({
                "file": str(r.file),
                "senar": r.senar,
                "noise": r.kondisi_noise,
                "acuan_cent": acuan,
                "ukur_cent": np.nan,
                "galat_abs_cent": np.nan,
                "label_acuan": label_acuan,
                "label_ukur": "gagal",
                "arah_benar": False,
                "terdeteksi": False,
                "keterangan": "file tidak ditemukan",
            })
            continue

        result = cek_file(str(audio_path), str(r.senar), sr=SR, tol=tol)
        if result is None:
            rows.append({
                "file": str(r.file),
                "senar": r.senar,
                "noise": r.kondisi_noise,
                "acuan_cent": acuan,
                "ukur_cent": np.nan,
                "galat_abs_cent": np.nan,
                "label_acuan": label_acuan,
                "label_ukur": "gagal",
                "arah_benar": False,
                "terdeteksi": False,
                "keterangan": "nada tidak terdeteksi",
            })
            continue

        label_ukur = label_cent(result.selisih_cent, tol)
        rows.append({
            "file": str(r.file),
            "senar": r.senar,
            "noise": r.kondisi_noise,
            "acuan_cent": acuan,
            "ukur_cent": result.selisih_cent,
            "galat_abs_cent": abs(result.selisih_cent - acuan),
            "label_acuan": label_acuan,
            "label_ukur": label_ukur,
            "arah_benar": label_ukur == label_acuan,
            "terdeteksi": True,
            "keterangan": result.pesan,
        })

    hasil = pd.DataFrame(rows)

    detected = hasil[hasil["terdeteksi"]].copy()
    if detected.empty:
        summary = pd.DataFrame(columns=["senar", "jumlah", "mae_cent", "akurasi_arah"])
    else:
        summary = (
            detected.groupby("senar", as_index=False)
            .agg(
                jumlah=("file", "count"),
                mae_cent=("galat_abs_cent", "mean"),
                akurasi_arah=("arah_benar", "mean"),
            )
        )
        summary["akurasi_arah"] *= 100.0

    labels = ["rendah", "pas", "tinggi"]
    valid_cm = hasil[hasil["terdeteksi"] & hasil["label_acuan"].isin(labels) & hasil["label_ukur"].isin(labels)]
    if valid_cm.empty:
        cm_df = pd.DataFrame(0, index=labels, columns=labels)
    else:
        cm = confusion_matrix(valid_cm["label_acuan"], valid_cm["label_ukur"], labels=labels)
        cm_df = pd.DataFrame(cm, index=[f"aktual_{x}" for x in labels], columns=[f"pred_{x}" for x in labels])

    return hasil, summary, cm_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluasi rekaman stem GuitarVision")
    parser.add_argument("manifest", nargs="?", default="manifest_stem.csv")
    parser.add_argument("--tol", type=float, default=5.0)
    parser.add_argument("--output", default="hasil_evaluasi_rekaman.csv")
    args = parser.parse_args()

    hasil, summary, cm = evaluate_manifest(args.manifest, tol=args.tol)
    hasil.to_csv(args.output, index=False)
    summary.to_csv("ringkasan_per_senar.csv", index=False)
    cm.to_csv("confusion_matrix.csv")

    print("=== Ringkasan per senar ===")
    print(summary.to_string(index=False) if not summary.empty else "Belum ada audio yang berhasil dievaluasi.")
    print("\n=== Confusion matrix ===")
    print(cm.to_string())
    print("\n=== Ringkasan keseluruhan ===")
    print(f"Total klip             : {len(hasil)}")
    print(f"Berhasil terdeteksi    : {int(hasil['terdeteksi'].sum())}")
    print(f"Gagal terdeteksi/file  : {int((~hasil['terdeteksi']).sum())}")
    if hasil["terdeteksi"].any():
        h = hasil[hasil["terdeteksi"]]
        print(f"MAE cent               : {h['galat_abs_cent'].mean():.3f}")
        print(f"Ketepatan arah         : {h['arah_benar'].mean() * 100:.2f}%")
    print(f"Detail CSV             : {Path(args.output).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
