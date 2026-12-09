# GuitarVision · Acoustic Studio

Aplikasi web dua tahap terpadu: **Koreksi Stem → Panduan Overlay v2 & Deteksi Akor Audio–Visual**. Browser menangkap perangkat, backend FastAPI memproses audio/gambar secara lokal. Pemrosesan tidak mengirim data ke layanan eksternal.

Di **Tahap 2**, kamera dan mikrofon bekerja bersama di satu layar latihan (`WS /ws/practice`). Mode otomatis memakai **Overlay v2** (`YOLO Pose v2` `full_s_adamw_base/weights/best.pt` + *taper-aware homography* `v2_all_de2_r4` dari `PANDUAN CHORD/scripts/v2/overlay_v2.py`, dengan fallback ONNX/manual 4 titik) untuk mendeteksi nut dan kawat fret, lalu optical flow mengikuti gerakan gitar. Secara default di mode latihan gabungan, titik panduan tetap tampil saat jari menyentuh fretboard agar dapat dipetik dan dideteksi model multimodal secara bersamaan (tersedia opsi toggle untuk menyembunyikannya saat sentuhan terdeteksi). Jika kondisi kamera belum dapat dideteksi, tekan **Kalibrasi 4 Titik** dan klik berurutan: nut senar 6, nut senar 1, fret 4 senar 6, fret 4 senar 1; tombol **Mode Otomatis** mengembalikan pencarian otomatis. Kamera tidak dicerminkan, dan frame yang masuk ke model multimodal selalu diambil bersih dari `<video>` tanpa overlay. Panduan menunjukkan target posisi, tetapi tidak mengklaim telah memverifikasi bahwa jari benar-benar menekan senar dengan benar. Diagram statis tetap tersedia sebagai referensi.

Pada Windows, backend memprioritaskan GPU melalui ONNX Runtime DirectML (`DmlExecutionProvider`), lalu otomatis memakai CPU jika provider GPU tidak tersedia. Pada sistem lain digunakan CUDA jika tersedia, dengan CPU sebagai fallback. Status panduan menampilkan jumlah kandidat nut/fret saat model belum dapat membentuk grid; arahkan kursor ke teks status untuk melihat provider ONNX dan waktu pemrosesan.

Deteksi otomatis juga mencoba normalisasi rotasi ±32° ketika pandangan biasa/mirror belum cukup kuat, sehingga leher gitar tidak harus benar-benar horizontal. Dua grid YOLO yang konsisten boleh menampilkan panduan walaupun tracker keyframe utama belum siap; tracker antarfame web menjembatani sampai deteksi ulang. Dalam mode kalibrasi manual, perpindahan tangan/tekstur tidak lagi mematikan marker, tetapi pemeriksaan framing, flip, geometri kolaps, gambar kosong, dan kehilangan tracking tetap berlaku.

Pada koreksi stem, frekuensi fundamental selalu diestimasi pada satu rentang gitar yang tetap (55–440 Hz), terlepas dari senar yang dipilih. Pilihan E2–E4 hanya menentukan frekuensi target untuk perhitungan cent dan arahan mengencangkan/mengendurkan; mengganti pilihan target tidak mengubah frekuensi yang diukur dari petikan yang sama.

## Struktur

Untuk penyusunan tugas akhir/presentasi, gunakan [draf laporan](docs/LAPORAN_PROYEK.md) dan [naskah slide PPT](docs/SLIDE_PRESENTASI.md). Keduanya merujuk pada angka evaluasi dan aset yang sudah ada; lengkapi identitas, sitasi primer, dan hasil uji perangkat nyata sebelum dikumpulkan.

| Lokasi | Fungsi |
| --- | --- |
| `backend/main.py` | REST `/api/strings`, `/api/tuner/analyze`, `/api/chords`, `/api/chords/{label}`, `/api/infer`, `/api/health`; WebSocket `/ws/tuner`, `/ws/fret-guide`, `/ws/recognize`, `/ws/practice` |
| `backend/services/` | Adapter tuner pYIN, peta posisi fret, inferensi checkpoint |
| `frontend/` | Web statis HTML/CSS/JS responsif; tidak butuh Node.js/build |
| `guitarvision_stem/`, `PANDUAN CHORD/` | Implementasi sumber, rekaman/uji dan katalog asli, **tidak dipindahkan** |
| `DATASET_GABUNGAN/`, `data/augmented_audio/` | Dataset/metadata penelitian, path tetap |
| `TRAINING_REPORTS_AUGMENTED_AUDIO/` | Checkpoint default `best_mobilenetv3_audiocnn_aug.pt` dan label map 39 kelas |
| `BENCHMARK_3_MODELS/`, `TRAINING_REPORTS*/` | Pembanding tiga model dan laporan evaluasi tetap di tempat |
| `ml_research/` | Skrip persiapan dataset, augmentasi, audit, dan aset presentasi; jalankan dengan `python -m ml_research.<nama>` dari root |
| `tests/` | Tes pipeline penelitian; tes lama dengan sumber yang hilang tetap disimpan |
| Skrip `train*.py` di root | Entry point training tetap dapat dijalankan dari root proyek |

## Menjalankan

Gunakan Python 3.10+ (disarankan environment tersendiri). Jalankan **dari root `PROJECT/`**:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
python start_app.py
```

Buka `http://localhost:5173` (otomatis terbuka). Alternatif, dua terminal:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
python -m http.server 5173 --bind 127.0.0.1 --directory frontend
```

### Menjalankan frontend Vercel dengan backend lokal

Frontend produksi tersedia di:

<https://frontend-sandy-beta-7v2o9yzsg8.vercel.app>

Karena backend tetap berjalan di komputer lokal, backend dan Cloudflare Tunnel harus dijalankan setiap kali aplikasi ingin digunakan.

1. Buka PowerShell di root folder `PROJECT/`, lalu aktifkan environment Python jika digunakan:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

2. Jalankan backend pada terminal pertama:

   ```powershell
   uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```

   Jangan tutup terminal ini. Endpoint pemeriksaan backend yang benar adalah <http://localhost:8000/api/health>. Respons `404` untuk `/health` aman karena endpoint tersebut memang tidak tersedia.

3. Buka terminal kedua di root `PROJECT/`, lalu jalankan Cloudflare Tunnel:

   ```powershell
   cloudflared tunnel --url http://localhost:8000
   ```

4. Salin URL HTTPS berakhiran `trycloudflare.com` yang ditampilkan Cloudflare. URL Quick Tunnel dapat berubah setiap kali tunnel dijalankan ulang.

5. Buka frontend Vercel. Masukkan URL tunnel tersebut pada kolom **Backend URL**, lalu klik **Hubungkan**. URL akan disimpan di browser sehingga frontend tidak perlu di-deploy ulang. Tombol **Reset** mengembalikan konfigurasi ke URL backend produksi bawaan.

6. Izinkan akses kamera dan mikrofon ketika diminta browser. Selama aplikasi digunakan, komputer harus tetap menyala serta terminal backend dan Cloudflare Tunnel harus tetap berjalan.

Untuk menghentikan aplikasi, tekan `Ctrl+C` pada terminal Cloudflare Tunnel dan terminal backend.

API Swagger: `http://localhost:8000/docs`. Browser meminta izin mikrofon pada tahap 1 dan kamera + mikrofon pada tahap 3. Gunakan **localhost atau HTTPS** untuk izin perangkat. Kamera **tidak dicerminkan**; arahkan leher gitar ke dalam garis bantu. Tutup aplikasi lain yang menggunakan kamera. Bila CPU lambat, tunggu beberapa detik setelah genjrengan.

### Kontrak REST / WebSocket

Audio pada REST dan WebSocket berupa base64 **PCM16 little-endian mono** dengan `sample_rate` asli perangkat. `POST /api/tuner/analyze`: `{ "audio": "...", "sample_rate": 48000, "string": "E2", "tolerance": 5 }`; hasil termasuk `frequency_hz`, `cents`, `status`, `instruction`. `POST /api/infer`: `{ "audio": "...", "sample_rate": 22050, "image": "<base64 JPEG>", "target": "A_maj" }`; audio harus 1 detik dan frame asli. Hasil termasuk Top-1, Top-3, `confidence`, `is_match`, `inference_ms`. WS tuner menerima pesan `type: "audio"` dengan payload sama. WS fret-guide menerima `type: "frame"`, `chord` label model, `image` base64 JPEG, serta `corners` opsional (empat koordinat ternormalisasi 0–1 sesuai urutan klik); mengirim `registered`, `status`, `corners`, dan `points` (`string`, `fret`, `finger`, `x`, `y`). WS recognition menerima `type: "target"`, `type: "frame"` (`image` base64 JPEG), dan chunk `type: "audio"`; mengirim `level`, `status`, `prediction` atau `error`. Koneksi recognition memiliki buffer tersendiri (2 detik) dan mendeteksi onset sebelum mengambil 1 detik. Input di bawah ambang RMS 0,012 ditolak; angka ini dapat disesuaikan pada `backend/services/multimodal_service.py` dan `backend/main.py` menurut ruangan/mikrofon.

### Preprocessing yang dipertahankan

Tuner: audio satu senar kosong diresample ke 16 kHz, pYIN, abaikan 0,3 detik awal, toleransi ±5 cent. Inferensi akor: 22.050 Hz, klip 1 detik, normalisasi puncak/PCM16 dan pemisahan harmonic, log-mel 128×44 (FFT 2048, hop 512, rentang 60–8000 Hz, z-score), chroma CQT 12×44; RGB bilinear 224×224 dengan mean/std ImageNet **tanpa flip**. `label_map_39.json` checkpoint tetap dimuat dengan 39 output untuk kompatibilitas bobot, namun `Bs_maj` (B#) dan `Es_maj` (E#) dihapus dari katalog UI dan di-mask saat inferensi. Enam senar E2/A2/D3/G3/B3/E4. Katalog menampilkan 6 akor `sus2` (`Asus2`, `Bsus2`, `C#sus2`, `D#sus2`, `F#sus2`, `G#sus2`) serta `sus4` (`Asus4`–`Gsus4`); `A_sus2` dan `B_sus2` memetakan target multimodal ke `A_sus` dan `B_sus` tanpa training ulang. Diagram adalah bentuk panduan, **bukan pemeriksaan posisi jari otomatis**; prediksi tetap bergantung pada domain data pelatihan dan cahaya/penempatan kamera.

Urutan indeks label checkpoint (0–38, jangan diurutkan ulang):

```text
A_7, A_maj, A_min, A_sus, As_maj, B_7, B_maj, B_min, B_sus, Bs_maj,
C_7, C_maj, C_min, C_sus, Cs_maj, Cs_sus, D_7, D_maj, D_min, D_sus,
Ds_maj, Ds_sus, E_7, E_maj, E_min, E_sus, Es_maj, F_7, F_maj, F_min,
F_sus, Fs_maj, Fs_sus, G_7, G_maj, G_min, G_sus, Gs_maj, Gs_sus
```

### Pengujian

```powershell
python -m pytest backend/tests -q
$env:PYTHONPATH="$PWD\guitarvision_stem;$PWD"
python -m pytest backend/tests guitarvision_stem/tests tests/test_augment_audio_offline.py tests/test_benchmark_models.py tests/test_merge_all_datasets.py tests/test_multimodal_dataset.py tests/test_multimodal_v2.py tests/test_process_audio_stage1.py -q
python realtime_demo.py --self-test --checkpoint TRAINING_REPORTS_AUGMENTED_AUDIO/best_mobilenetv3_audiocnn_aug.pt
```

Uji perangkat keras/browser perlu dilakukan manual: mulai dari tuner, lewati/lanjut ke panduan, pilih akor, aktifkan kamera dan petik. Periksa log browser jika izin perangkat ditolak. Checkpoint/laporan dan dataset sengaja tidak dihapus atau dipindahkan.

**Catatan baseline tes penelitian:** `python -m pytest -q` atas seluruh root belum dapat mengumpulkan empat tes lama di `tests/` karena modul sumber `align_and_split_dataset.py`, `clean_audio_stage2b.py`, `expand_train_images.py`, dan `ingest_new_mandiri_data.py` tidak ada sejak audit awal. Tes tuner lama di folder terpisah membutuhkan `PYTHONPATH` seperti contoh di atas. Modul penelitian yang hilang tidak dibuat ulang dengan implementasi dummy.
