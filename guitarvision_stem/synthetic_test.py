"""Uji modul stem memakai nada sintetis dengan offset cent yang diketahui."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tuner import SR, STRINGS, cek_stem, label_cent


def nada(f: float, dur: float = 3.0, sr: int = SR) -> np.ndarray:
    """Membuat nada sintetis dengan harmonik dan peluruhan seperti petikan gitar."""
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    amplitudes = (1.0, 0.5, 0.3, 0.2)
    y = sum(a * np.sin(2 * np.pi * f * k * t) for k, a in enumerate(amplitudes, start=1))
    y *= np.exp(-1.5 * t)
    y /= max(float(np.max(np.abs(y))), 1e-12)
    return y.astype(np.float32)


def expected_message(offset: float, tol: float) -> str:
    status = label_cent(offset, tol)
    return {"rendah": "terlalu rendah, kencangkan", "tinggi": "terlalu tinggi, kendurkan", "pas": "sudah pas"}[status]


def run_synthetic_test(
    offsets=(-50, -25, -10, 0, 10, 25, 50),
    tol: float = 5.0,
) -> pd.DataFrame:
    rows = []
    for senar, f_target in STRINGS.items():
        for offset in offsets:
            f = f_target * 2 ** (offset / 1200.0)
            result = cek_stem(nada(f), senar, tol=tol)
            if result is None:
                rows.append(
                    {
                        "senar": senar,
                        "offset_acuan_cent": offset,
                        "cent_terukur": np.nan,
                        "galat_abs_cent": np.nan,
                        "pesan": "gagal terdeteksi",
                        "pesan_diharapkan": expected_message(offset, tol),
                        "arah_benar": False,
                    }
                )
                continue

            exp = expected_message(offset, tol)
            rows.append(
                {
                    "senar": senar,
                    "offset_acuan_cent": offset,
                    "cent_terukur": result.selisih_cent,
                    "galat_abs_cent": round(abs(result.selisih_cent - offset), 2),
                    "pesan": result.pesan,
                    "pesan_diharapkan": exp,
                    "arah_benar": result.pesan == exp,
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Uji sintetis modul koreksi stem GuitarVision")
    parser.add_argument("--tol", type=float, default=5.0, help="toleransi cent (default: 5)")
    parser.add_argument("--output", default="hasil_uji_sintetis.csv", help="file CSV keluaran")
    args = parser.parse_args()

    df = run_synthetic_test(tol=args.tol)
    df.to_csv(args.output, index=False)

    print(df.to_string(index=False))
    print("\nRingkasan:")
    print(f"Jumlah kasus        : {len(df)}")
    print(f"Arah benar          : {int(df['arah_benar'].sum())}/{len(df)}")
    print(f"Akurasi arah        : {df['arah_benar'].mean() * 100:.2f}%")
    print(f"MAE cent            : {df['galat_abs_cent'].mean():.3f}")
    print(f"CSV disimpan        : {Path(args.output).resolve()}")

    # Kriteria selesai README: semua arah harus benar pada data sintetis.
    return 0 if bool(df["arah_benar"].all()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
