"""Satu perintah untuk demo: menjalankan API dan web statis tanpa Node.js."""
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parent


def main():
    processes = []
    try:
        processes.append(subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.main:app",
                                         "--host", "127.0.0.1", "--port", "8000"], cwd=ROOT))
        processes.append(subprocess.Popen([sys.executable, "-m", "http.server", "5173",
                                         "--bind", "127.0.0.1", "--directory", "frontend"], cwd=ROOT))
        print("GuitarVision: http://localhost:5173 | API: http://localhost:8000/docs")
        print("Tekan Ctrl+C untuk menutup keduanya.")
        for _ in range(60):
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("Server gagal dijalankan; cek apakah port 8000/5173 sudah digunakan.")
            try:
                with urlopen("http://127.0.0.1:8000/api/health", timeout=1):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("Backend tidak siap setelah 60 detik; periksa paket/dependensi.")
        webbrowser.open("http://localhost:5173")
        while all(p.poll() is None for p in processes):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    main()
