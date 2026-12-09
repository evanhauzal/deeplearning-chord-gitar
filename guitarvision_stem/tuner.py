"""Modul pemeriksa stem GuitarVision.

Sesuai README_Koreksi_Stem.md:
- satu senar kosong per audio
- estimasi fundamental dengan librosa.pyin
- hitung selisih cent terhadap stem standar A4=440 Hz
- beri arahan: kencangkan / kendurkan / sudah pas
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import librosa
import numpy as np

SR = 16_000
STRINGS = {
    "E2": 82.41,
    "A2": 110.00,
    "D3": 146.83,
    "G3": 196.00,
    "B3": 246.94,
    "E4": 329.63,
}
STRING_ORDER = ("E2", "A2", "D3", "G3", "B3", "E4")
# Estimasi nada harus independen dari tombol target yang dipilih. Rentang ini
# mencakup seluruh senar kosong gitar standar beserta toleransi stem yang lebar.
GUITAR_FMIN = 55.0
GUITAR_FMAX = 440.0


@dataclass(frozen=True)
class StemResult:
    senar: str
    target_hz: float
    frekuensi_hz: float
    selisih_cent: float
    status: str
    pesan: str
    voiced_ratio: float


def cent(f: float, ref: float) -> float:
    """Mengubah rasio frekuensi menjadi selisih cent."""
    if f <= 0 or ref <= 0:
        raise ValueError("Frekuensi harus lebih besar dari 0 Hz.")
    return float(1200.0 * np.log2(f / ref))


def label_cent(c: float, tol: float = 5.0) -> str:
    """Kategori cent sesuai toleransi: rendah, tinggi, atau pas."""
    if tol < 0:
        raise ValueError("Toleransi tidak boleh negatif.")
    if c < -tol:
        return "rendah"
    if c > tol:
        return "tinggi"
    return "pas"


def arahan_dari_cent(c: float, tol: float = 5.0) -> tuple[str, str]:
    """Mengembalikan (status, pesan) berdasarkan selisih cent."""
    status = label_cent(c, tol)
    if status == "rendah":
        return status, "terlalu rendah, kencangkan"
    if status == "tinggi":
        return status, "terlalu tinggi, kendurkan"
    return status, "sudah pas"


def cek_stem(
    y: np.ndarray,
    senar: str,
    sr: int = SR,
    tol: float = 5.0,
    abaikan_awal: float = 0.3,
) -> Optional[StemResult]:
    """Memeriksa stem satu senar kosong.

    Parameters
    ----------
    y:
        Audio mono sebagai array NumPy.
    senar:
        Salah satu kunci STRINGS: E2, A2, D3, G3, B3, E4.
    sr:
        Sampling rate audio.
    tol:
        Toleransi dalam cent. Nilai awal mengikuti README: 5 cent.
    abaikan_awal:
        Bagian awal petikan yang dibuang karena pitch sering belum stabil.

    Returns
    -------
    StemResult atau None jika tidak ada nada yang cukup terdeteksi.
    """
    if senar not in STRINGS:
        raise ValueError(f"Senar tidak dikenal: {senar}. Pilih: {', '.join(STRING_ORDER)}")
    if sr <= 0:
        raise ValueError("Sampling rate harus positif.")
    if tol < 0:
        raise ValueError("Toleransi tidak boleh negatif.")
    if abaikan_awal < 0:
        raise ValueError("abaikan_awal tidak boleh negatif.")

    y = np.asarray(y, dtype=np.float32)
    if y.ndim != 1:
        y = np.mean(y, axis=-1).astype(np.float32)
    if y.size == 0:
        return None

    start = int(round(abaikan_awal * sr))
    if start >= y.size:
        return None
    y = y[start:]

    # Hilangkan DC offset dan normalisasi ringan agar lebih stabil.
    y = y - float(np.mean(y))
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak < 1e-6:
        return None
    y = y / peak

    target = STRINGS[senar]
    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=GUITAR_FMIN,
        fmax=GUITAR_FMAX,
        sr=sr,
        frame_length=4096,
        hop_length=256,
    )

    if f0 is None or voiced_flag is None:
        return None

    # pYIN provides robust voiced/unvoiced decisions, while YIN's continuous
    # parabolic estimate avoids tying the reported frequency to a target-aligned
    # pYIN pitch bin. Both use the exact same target-independent search range.
    precise = librosa.yin(y, fmin=GUITAR_FMIN, fmax=GUITAR_FMAX, sr=sr,
                          frame_length=4096, hop_length=256)
    valid = voiced_flag & np.isfinite(f0) & np.isfinite(precise)
    if not np.any(valid):
        return None

    f_median = float(np.median(precise[valid]))
    c = cent(f_median, target)
    status, pesan = arahan_dari_cent(c, tol)
    voiced_ratio = float(np.mean(valid))

    return StemResult(
        senar=senar,
        target_hz=target,
        frekuensi_hz=round(f_median, 3),
        selisih_cent=round(c, 1),
        status=status,
        pesan=pesan,
        voiced_ratio=round(voiced_ratio, 3),
    )


def cek_file(
    path: str,
    senar: str,
    sr: int = SR,
    tol: float = 5.0,
    abaikan_awal: float = 0.3,
) -> Optional[StemResult]:
    """Memuat WAV/audio dari file lalu menjalankan cek_stem."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    return cek_stem(y, senar, sr=sr, tol=tol, abaikan_awal=abaikan_awal)
