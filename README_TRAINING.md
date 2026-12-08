# Tahap 4 — pelatihan dan inferensi chord multimodal

Jalankan semua perintah dari direktori proyek (folder yang berisi `DATASET_GABUNGAN/`).
Memerlukan Python 3.10+ dan bobot ImageNet MobileNetV3-Small (akan diunduh oleh torchvision pada pelatihan pertama).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# Untuk GPU NVIDIA: instal PyTorch + torchvision versi CUDA yang sesuai melalui
# perintah dari https://pytorch.org/get-started/locally/ terlebih dahulu.
python -m pip install -r requirements_training.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python train_and_evaluate.py
```

Skrip otomatis memilih CUDA jika tersedia, selain itu memakai CPU. Setelan default: 35 epoch, batch 16, seed 42, `num_workers=0`, AMP pada CUDA. Opsi pengujian singkat: `python train_and_evaluate.py --epochs 1` (akan mengganti checkpoint jika sudah ada; jangan gunakan jika ingin mempertahankan hasil 35 epoch). Bila VRAM mencukupi dapat mencoba `--batch-size 32`.

Keluaran dibuat saat pelatihan berjalan di `TRAINING_REPORTS/`: `best_multimodal_chord_model.pt`, `label_map_39.json`, `training_history.csv`, `training_curves.png`, `classification_report_test.csv`, `category_accuracy_test.csv`, `confusion_matrix_test.png`, `evaluation_test.json`, `pairing_coverage.json`.

Inferensi setelah pelatihan:

```powershell
python predict_chord.py "path\ke\audio.wav" "path\ke\gambar.jpg" --target A_maj
```

Atau dari Python:

```python
from predict_chord import predict_chord
hasil = predict_chord("path/ke/audio.wav", "path/ke/gambar.jpg", target_chord="A_maj")
print(hasil)
```

**Catatan data saat ini:** CSV yang memiliki `is_multimodal_paired=True` berisi **754 audio train** dan **3.117 gambar train**, bukan 896 audio train. Di val/test sebagian kelas audio tidak memiliki gambar di split yang sama. Tidak mungkin membuat pasangan multimodal untuk sampel tersebut tanpa melanggar batas split: skrip hanya mengevaluasi sampel yang memiliki kelas pasangannya, menampilkan peringatan, dan mencatat jumlah/kelas yang terlewat di `pairing_coverage.json`. Untuk evaluasi mencakup 100% sampel audio yang ditandai berpasangan, terlebih dahulu perbaiki penyusunan split gambar agar tiap kelas memiliki gambar val/test (tanpa memindahkan augmentasi train ke val/test).

## V2: cache RAM, CUDA AMP, dan 39 kelas

```powershell
python train_and_evaluate_v2.py                 # 30 epoch, batch 64 (fallback OOM ke 32)
python predict_chord.py "path\ke\audio.wav" "path\ke\gambar.jpg" --version v2 --target A_maj
```

Seluruh model, cache audio (<50 MB), riwayat epoch dan evaluasi V2 disimpan terpisah di `TRAINING_REPORTS_V2/`; hasil V1 tidak diubah. Ekstraksi harmonic + log-mel + chroma hanya sekali sebelum epoch pertama, lalu dibaca dari cache disk jika audio tidak berubah. Semua gambar aktif disimpan di RAM sebagai `uint8`, sedangkan normalisasi, konversi dan SpecAugment dilakukan per batch pada CUDA. Split test tetap 208 pasangan dari seed 42. Perbandingan dicetak setelah evaluasi; waktu total V1 ditandai *tidak tercatat* karena riwayat V1 tidak menyimpan durasi epoch.

## Tahap 5: benchmark tiga arsitektur

```powershell
python run_benchmark_3_models.py  # default 30 epoch, batch bersama 64/32/16 sesuai kapasitas GPU
python -B -m unittest discover -s tests -p test_benchmark_models.py
```

Benchmark menggunakan **cache audio V2 yang sudah ada** (jika fingerprint berbeda, berhenti tanpa menimpa cache), pasangan gambar yang sama, seed 42, sampling, optimisasi, dan evaluasi test 208 pasangan yang sama. Semua tiga model memakai *batch size bersama*, otomatis diuji dengan satu langkah training sebelum dijalankan. Keluaran baru hanya di `BENCHMARK_3_MODELS/`: checkpoint per model, riwayat per epoch, evaluasi per model, tabel CSV/Markdown, grafik 300 DPI, serta classification report/confusion matrix untuk model dengan skor validasi tertinggi. Latency adalah waktu *forward* batch=1 setelah transfer/preprocessing di GPU; bukan latency end-to-end dari file.
