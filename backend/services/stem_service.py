"""Adapter tuner lama: satu senar kosong per pengukuran, bukan pengenal akor."""
import librosa
import numpy as np

from guitarvision_stem.tuner import SR, STRING_ORDER, STRINGS, cek_stem


def analyze(samples, string: str, sample_rate: int = SR, tolerance: float = 5.0) -> dict:
    if string not in STRINGS:
        raise ValueError("Senar harus salah satu: " + ", ".join(STRING_ORDER))
    if not 8000 <= sample_rate <= 96000 or not 0 <= tolerance <= 50:
        raise ValueError("Sample rate atau toleransi tidak valid")
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1 or audio.size > sample_rate * 6 or not np.isfinite(audio).all():
        raise ValueError("Audio harus mono, finite, maksimal 6 detik")
    if sample_rate != SR:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SR)
    result = cek_stem(audio, string, sr=SR, tol=tolerance)
    if result is None:
        return {"detected": False, "string": string, "target_hz": STRINGS[string],
                "frequency_hz": None, "cents": None, "status": "Menunggu nada",
                "instruction": "Petik hanya senar kosong yang dipilih."}
    status = {"rendah": "Flat / Terlalu Rendah", "pas": "In-Tune / Pas",
              "tinggi": "Sharp / Terlalu Tinggi"}[result.status]
    return {"detected": True, "string": string, "target_hz": result.target_hz,
            "frequency_hz": result.frekuensi_hz, "cents": result.selisih_cent,
            "status": status, "instruction": result.pesan, "voiced_ratio": result.voiced_ratio}
