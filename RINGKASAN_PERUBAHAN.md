# Ringkasan Perubahan · GuitarVision Acoustic Studio (Integrasi Overlay v2, Revisi Chord & Refinement UI)

Dokumen ini merangkum pembaruan yang telah diintegrasikan pada branch `main` untuk pengujian bersama, beserta panduan menjalankan aplikasi secara lokal setelah `git pull` / `git clone`.

---

## 1. Integrasi Overlay v2 + Deteksi Multimodal dalam Satu Layar

Aplikasi web disederhanakan dari 3 tahap menjadi **2 tahap terpadu**:
1. **Tahap 01 · Koreksi Stem:** Penyetelan enam senar standar `EADGBE` melalui `WS /ws/tuner`.
2. **Tahap 02 · Panduan & Deteksi Live (`WS /ws/practice`):** Panduan jari `Overlay v2` dan pengenalan akor audio–visual `MobileNetV3 + AudioCNN` berjalan bersamaan pada satu layar latihan.

### Pembaruan Backend & Deteksi Fretboard
- **Integrasi `OverlayV2` ([backend/services/guide_service.py](backend/services/guide_service.py)):**
  - Memuat runtime `PANDUAN CHORD/scripts/v2/overlay_v2.py` dengan konfigurasi `PANDUAN CHORD/outputs/v2_scientific/phase2/best_v2_config.json` (`v2_all_de2_r4`) dan bobot YOLO Pose v2 `PANDUAN CHORD/outputs/v2_scientific/phase4/runs_stage_b/full_s_adamw_base/weights/best.pt` (`imgsz=640`).
  - Menetapkan `nutless_fallback=False` dan verifikasi konsistensi 2 frame awal saat baru mengunci untuk mengurangi salah deteksi (*halusinasi*) pada kamera webcam.
  - Membungkus detektor dengan `_WebSafeDetector`: filter anti-nut palsu (`_filter_false_nuts`) dan fallback rotasi `±26°` untuk posisi leher gitar yang sedikit miring.
  - Menyediakan `_WebFrameBridge` (optical flow LK) untuk menjaga kelancaran pelacakan antarframe web serta mode cadangan **Kalibrasi 4 Titik** (`nut senar 6 → nut senar 1 → fret 4 senar 6 → fret 4 senar 1`).
- **Sinkronisasi Frame Bersih:**
  - Frame `640×480` selalu diambil langsung dari elemen `<video id="guide-video">` tanpa menyertakan gambar canvas titik overlay atau HUD batasan visual, sehingga input ke `Overlay v2` maupun `MobileNetV3 + AudioCNN` tetap frame kamera asli.
- **Dependensi ([backend/requirements.txt](backend/requirements.txt)):**
  - Menambahkan `ultralytics>=8.3` (serta `onnxruntime-directml` di Windows / `onnxruntime` di OS lain) agar bobot `.pt` Overlay v2 langsung berjalan.

---

## 2. Revisi Katalog Akor & Masking Inferensi Tanpa Training Ulang

- **Penghapusan `B#` (`Bs_maj`) & `E#` (`Es_maj`):**
  - Dihilangkan dari katalog API `/api/chords` dan UI ([backend/services/fret_service.py](backend/services/fret_service.py)).
  - Bobot `best_mobilenetv3_audiocnn_aug.pt` (39 kelas) tetap dimuat utuh tanpa melatih ulang; logits `Bs_maj` dan `Es_maj` di-mask (`-inf`) saat inferensi multimodal ([backend/services/multimodal_service.py](backend/services/multimodal_service.py)).
- **Pembaruan 6 Akor `sus2` ([PANDUAN CHORD/scripts/benchmark_overlay/chord_shapes.py](PANDUAN%20CHORD/scripts/benchmark_overlay/chord_shapes.py), [PANDUAN CHORD/datasets/data teman/chord_catalog.json](PANDUAN%20CHORD/datasets/data%20teman/chord_catalog.json)):**
  - `Asus2` (`x02200`): `(5,0) (4,2) (3,2) (2,0) (1,0)`, Senar 6 `X`
  - `Bsus2` (`x24422`): `(5,2) (4,4) (3,4) (2,2) (1,2)`, Senar 6 `X`
  - `C#sus2` (`x46644`): `(5,4) (4,6) (3,6) (2,4) (1,4)`, Senar 6 `X`
  - `D#sus2` (`x68866`): `(5,6) (4,8) (3,8) (2,6) (1,6)`, Senar 6 `X`
  - `F#sus2` (`x9 11 11 9 9`): `(5,9) (4,11) (3,11) (2,9) (1,9)`, Senar 6 `X`
  - `G#sus2` (`x11 13 13 11 11`): `(5,11) (4,13) (3,13) (2,11) (1,11)`, Senar 6 `X`
  - `A_sus2` dan `B_sus2` dipetakan ke target multimodal `A_sus` dan `B_sus` melalui `resolve_model_target()` tanpa melatih ulang model; total katalog menjadi **39 bentuk akor**.

---

## 3. Refinement UI/UX & Petunjuk Kamera ([frontend/](frontend/))

- **Tema & Hierarki Visual ([frontend/style.css](frontend/style.css), [frontend/guide.css](frontend/guide.css)):**
  - Penyelarasan palet dark charcoal & emerald (`#111918`, `#1B2624`, `#293532`), aksen emas (`#DDB36F`), serta teks kontras tinggi (`#E6EBE8`, `#96A69E`).
  - Tata letak 3 kolom Tahap 02 dibuat proporsional (`Katalog & Diagram` | `Kamera & Overlay` | `Target & Prediksi Model`) agar seluruh komponen utama tampil sejajar dalam satu layar penuh desktop/laptop dengan area kamera rasio `4:3` tetap terjaga presisi.
- **Diagram Fretboard Horizontal ([frontend/app.js](frontend/app.js), [frontend/index.html](frontend/index.html)):**
  - Mengubah diagram referensi dari vertikal menjadi **horizontal** (senar `S6` atas → `S1` bawah, nut & fret berurutan kiri → kanan) agar searah dengan posisi gitar fisik dan arah genjrengan.
- **Overlay Titik Jari & Batasan Visual Kamera ([frontend/guide.js](frontend/guide.js), [frontend/index.html](frontend/index.html)):**
  - Titik overlay jari pada fretboard digambar proporsional (radius `7–12 px`) dengan warna berbeda per jari (`1` cyan, `2` kuning, `3` merah muda, `4` ungu) dan angka jari jelas, tanpa kotak hijau pembungkus berlebih maupun garis putus-putus lama di tengah layar.
  - Menambahkan **HUD batasan visual kamera (`#cam-reticle`)** dengan 4 batas sudut aman, zona panduan `AREA FRET 1–7` + kantong `NUT + sedikit headstock`, serta telemetri langsung `Nut 0/1 · Fret 0/4` dari respons backend:
    - Saat **belum terkunci:** menampilkan zona batas & petunjuk alasan jika nut/fret belum terlihat.
    - Saat **sudah terkunci:** zona panduan tengah memudar hilang otomatis agar titik jari `1–4` terbaca bersih, dan tersisa batas sudut hijau tipis untuk menjaga posisi gitar tetap terbaca.
- **Panel Target & Prediksi Model ([frontend/app.js](frontend/app.js)):**
  - Penanda status target (`STANDBY`, `MENDENGARKAN`, `MEREKAM 1S`, `SESUAI TARGET`, `KOREKSI`), bar tingkat keyakinan adaptif berdasarkan skor model (`>=70%` hijau, `40–69%` emas, `<40%` merah), daftar Top-3, dan durasi inferensi (`ms`).

---

## 4. Cara Menjalankan di Komputer Teman (Setelah `git pull`)

Prasyarat: **Python 3.10+** (pengujian terbaru memakai Python 3.12).

1. **Pull perubahan terbaru (beserta bobot Git LFS `.pt` / `.onnx`):**
   ```powershell
   git pull origin main
   git lfs pull
   ```
   *(Pastikan [Git LFS](https://git-lfs.com/) terpasang di komputer teman agar file `.pt`/`.onnx` terunduh utuh, bukan pointer teks.)*
2. **Buat / aktifkan virtual environment & install dependensi:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r backend/requirements.txt
   ```
   *(Di Linux/macOS: `source .venv/bin/activate` lalu `pip install -r backend/requirements.txt`.)*
3. **Jalankan aplikasi (backend FastAPI + frontend statis sekaligus):**
   ```powershell
   python start_app.py
   ```
   Lalu buka browser ke **http://localhost:5173** *(lakukan `Ctrl + F5` jika sebelumnya sudah pernah membuka versi lama agar cache CSS/JS ter-refresh)*.
4. **Menjalankan tes otomatis backend:**
   ```powershell
   python -m pytest backend/tests -v
   ```
   Semua aset model yang dibutuhkan sudah berada di dalam repository (`PANDUAN CHORD/outputs/v2_scientific/.../best.pt` dan `TRAINING_REPORTS_AUGMENTED_AUDIO/best_mobilenetv3_audiocnn_aug.pt`). Folder mentah `GuitarVision_v2_web_ready/` diabaikan via `.gitignore` karena file runtime yang diperlukan sudah diintegrasikan langsung ke `PANDUAN CHORD/`.
