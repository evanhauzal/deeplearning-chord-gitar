"""CLI berurutan untuk enam senar GuitarVision.

Bisa memakai file WAV yang sudah direkam, atau mikrofon jika paket sounddevice tersedia.
Versi ini sengaja sederhana karena README menyatakan UI belum menjadi bagian modul ini.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from tuner import SR, STRING_ORDER, STRINGS, cek_file, cek_stem


def record_microphone(duration: float = 3.5, sr: int = SR) -> np.ndarray:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "Mode mikrofon membutuhkan paket 'sounddevice'. Jalankan: pip install sounddevice"
        ) from exc

    print(f"Merekam {duration:.1f} detik...")
    y = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    return y[:, 0]


def print_result(result) -> None:
    if result is None:
        print("  -> Nada tidak terdeteksi. Pastikan hanya satu senar berbunyi lalu coba lagi.")
        return
    sign = "+" if result.selisih_cent > 0 else ""
    print(f"  -> {result.frekuensi_hz:.2f} Hz | {sign}{result.selisih_cent:.1f} cent | {result.pesan}")


def run_microphone(tol: float) -> None:
    print("\nGuitarVision - Koreksi Stem Berurutan")
    print("Mulai dari senar 6 (E2) sampai senar 1 (E4).")
    print("Tekan Ctrl+C untuk keluar.\n")

    for idx, senar in enumerate(STRING_ORDER, start=6):
        nomor = 7 - idx if False else None
        # nomor senar sebenarnya: 6,5,4,3,2,1
        nomor_senar = 6 - STRING_ORDER.index(senar)
        target = STRINGS[senar]
        while True:
            input(f"Senar {nomor_senar} {senar} target {target:.2f} Hz. Tekan Enter lalu petik senar...")
            y = record_microphone()
            result = cek_stem(y, senar, tol=tol)
            print_result(result)
            if result is not None and result.status == "pas":
                print("  Senar ini sudah pas. Lanjut.\n")
                break
            jawab = input("  Coba lagi? [Y/n]: ").strip().lower()
            if jawab == "n":
                print("  Dilewati.\n")
                break

    print("Selesai memeriksa enam senar.")


def run_files(files: list[str], tol: float) -> None:
    if len(files) != 6:
        raise ValueError("Mode --files membutuhkan tepat 6 file: E2 A2 D3 G3 B3 E4.")
    for senar, path in zip(STRING_ORDER, files):
        print(f"{senar} ({STRINGS[senar]:.2f} Hz) <- {path}")
        result = cek_file(path, senar, tol=tol)
        print_result(result)


def main() -> int:
    parser = argparse.ArgumentParser(description="Pemeriksa stem GuitarVision")
    parser.add_argument("--tol", type=float, default=5.0, help="toleransi dalam cent")
    parser.add_argument(
        "--files",
        nargs=6,
        metavar=("E2", "A2", "D3", "G3", "B3", "E4"),
        help="uji 6 file audio berurutan, tanpa mikrofon",
    )
    args = parser.parse_args()

    if args.files:
        run_files(args.files, args.tol)
    else:
        run_microphone(args.tol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
