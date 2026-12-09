# Naskah Slide PPT — GuitarVision

> **Siap disalin ke PowerPoint/Canva/Marp.** Satu bagian `Slide` = satu salindia; pindahkan teks **Catatan presenter** ke *speaker notes*, bukan ke layar. Tujuh gambar untuk slide 5, 6, 7, 8, 9, 10, dan 13 tersedia sebagai PNG **langsung di folder `docs/`**, berdampingan dengan naskah ini; tidak perlu ZIP atau instalasi. Visual tambahan berada di `PPT_ASSETS/`. Sesuaikan durasi dengan ketentuan dosen. Draf laporan lengkap: [LAPORAN_PROYEK.md](LAPORAN_PROYEK.md). Bahan grafik tambahan: [PANDUAN_ISI_PPT.md](../PPT_ASSETS/PANDUAN_ISI_PPT.md).

## Slide 1 — Judul

**GuitarVision: Penyeteman, Panduan Fret Berkamera, dan Deteksi Akor Gitar Audio–Visual**

Nama: [ISI NAMA] · NIM: [ISI NIM] · Program studi/institusi: [ISI] · Pembimbing: [ISI]

**Visual:** [SISIPKAN SCREENSHOT APLIKASI SENDIRI ATAU LOGO PROYEK].

**Catatan presenter:** Sampaikan bahwa ini proyek aplikasi yang mengintegrasikan tiga kemampuan, sedangkan metrik utama yang dilaporkan mengukur *klasifikasi akor pada dataset*, bukan akurasi keseluruhan pengalaman belajar.

## Slide 2 — Masalah dan motivasi

- Pemula harus menyetem senar, mencari posisi jari, lalu memeriksa akor yang dimainkan.
- Audio berisi informasi nada; kamera menyediakan konteks visual.
- Target: satu alur pembelajaran yang menyatukan stem, panduan fret, dan deteksi akor.

**Catatan presenter:** Jangan mengklaim audio dan gambar dataset direkam pada waktu yang sama; proyek memasangkan contoh berdasarkan label akor.

## Slide 3 — Tujuan dan ruang lingkup

1. Menyiapkan dataset audio–gambar untuk **39 kelas akor**.
2. Membandingkan model V1, V2, dan tiga arsitektur benchmark.
3. Mengintegrasikan model terlatih ke aplikasi web tiga tahap.

**Batasan singkat:** panduan kamera menyediakan deteksi nut/fret otomatis dan kalibrasi manual sebagai fallback, tetapi belum ada angka uji pengguna/perangkat nyata.

**Catatan presenter:** Metrik yang dibahas setelah ini adalah hasil pengujian pada 208 pasangan uji berdasarkan kelas.

## Slide 4 — Alur sistem

```text
Browser: mikrofon + kamera
     ↓
FastAPI / WebSocket
     ├─ Tahap 1: pYIN → selisih cent → arahan penyeteman
     ├─ Tahap 2: katalog akor → kalibrasi 4 titik → panduan jari di kamera
     └─ Tahap 3: audio + frame → preprocessing → model 39 kelas → Top-3 / cocok target
```

**Visual:** buat diagram 3 kotak berdasarkan alur di atas; [SISIPKAN SCREENSHOT TAHAP 1/2/3 MILIK SENDIRI].

**Catatan presenter:** Model aplikasi memuat `TRAINING_REPORTS_AUGMENTED_AUDIO/best_mobilenetv3_audiocnn_aug.pt`. Panduan fret memakai YOLO Pose untuk nut/fret, optical flow untuk tracking, dan model tangan untuk menjaga overlay; fitur ini **bukan** deteksi jari yang memvalidasi cara bermain.

## Slide 5 — Dataset: jumlah dan kelas

**39 kelas audio–gambar berpasangan; lima kategori sumber (`major`, `minor`, `sus`, `#`, `7`).**

| Data asli | Jumlah |
| --- | ---: |
| Seluruh audio | 1.282 |
| Audio dalam 39 kelas berpasangan | 1.082 |
| Gambar asli | 639 |
| Gambar setelah ekspansi | 3.325 |

![Distribusi dataset](slide_05_distribusi_dataset_5kategori.png)

**Catatan presenter:** 200 audio berasal dari 10 kelas yang tidak mempunyai pasangan gambar. Kategori pada grafik adalah kategori **asal CSV**, bukan kategori hasil prediksi untuk metrik lima kategori. Sumber: `PPT_ASSETS/PANDUAN_ISI_PPT.md`, `PPT_ASSETS/DAFTAR_39_KELAS_CHORD.md`.

## Slide 6 — Split dan anti-leakage

| Split | Audio semua | Audio 39 kelas | Gambar setelah ekspansi |
| --- | ---: | ---: | ---: |
| Train | 896 | 754 | 3.117 |
| Validasi | 193 | 164 | 104 |
| Test | 193 | 164 | 104 |

**`recording_group` antarsplit: irisan 0; test efektif: 208 pasangan.**

![Pembagian dataset](slide_06_distribusi_split_anti_leakage.png)

**Catatan presenter:** Pasangan per kelas dibuat di dalam split yang sama; jumlah 208 pasangan **tidak sama** dengan jumlah berkas audio atau gambar unik. Pada split test terdapat 5 audio tanpa gambar untuk kelas terkait. Sumber: `TRAINING_REPORTS_V2/pairing_coverage.json`.

## Slide 7 — Contoh masukan dan preprocessing

- **Audio:** 22.050 Hz, mono, 1 detik → pemisahan harmonik → log-mel 128 koefisien + chroma CQT 12 nada.
- **Gambar:** RGB → 224×224 → normalisasi ImageNet; **tanpa horizontal flip**.
- Pasangan gambar/audio pada contoh adalah **kelas sama**, bukan pengambilan serentak.

![Contoh multimodal C_maj](slide_07_visual_input_multimodal_C_maj.png)

**Catatan presenter:** Jelaskan bahwa log-mel menunjukkan pola spektral, sedangkan chroma merangkum energi per kelas nada. Contoh alternatif: `../PPT_ASSETS/01_DATASET/contoh_sampel_multimodal/visual_input_multimodal_A_min.png`.

## Slide 8 — Model dan strategi pelatihan

- Cabang visual dan cabang audio → fusi → probabilitas **39 kelas**.
- Benchmark: MobileNetV3_AudioCNN, ResNet18_Symmetric_Multimodal, EfficientNetB0_GatedAttention_Multimodal.
- Protokol benchmark: seed **42**, **30 epoch**, batch **64**; pemenang dipilih lewat skor validasi `0,6 × macro F1 + 0,4 × Top-1`.

![Kartu arsitektur](slide_08_card_kode_2_arsitektur_multimodal.png)

**Catatan presenter:** Kartu menjelaskan arsitektur MobileNetV3_AudioCNN; model lain adalah pembanding, bukan tiga model yang dipakai bersama pada satu prediksi. Detail protokol: `BENCHMARK_3_MODELS/benchmark_comparison.md`.

## Slide 9 — Evaluasi V1 dan V2

| Test 208 pasangan | V1 | V2 |
| --- | ---: | ---: |
| Top-1 | 57,69% | **84,62%** |
| Top-3 | 70,67% | **94,71%** |
| Macro F1 (39 kelas) | 0,2515 | **0,4799** |
| Akurasi 5 kategori | **90,38%** | 87,02% |

![Perbandingan V1 V2](slide_09_perbandingan_v1_vs_v2.png)

**Catatan presenter:** Kenaikan Top-1 = **26,93 poin persentase**; akurasi lima kategori V1 justru lebih tinggi. Jangan menyebut macro F1 sebagai persentase akurasi. Sumber: `TRAINING_REPORTS/evaluation_test.json`, `TRAINING_REPORTS_V2/evaluation_test.json`.

## Slide 10 — Benchmark tiga model

| Model | Top-1 | Macro F1 | Parameter | Forward batch=1 |
| --- | ---: | ---: | ---: | ---: |
| MobileNetV3_AudioCNN | **86,54%** | **0,4965** | **1,734 juta** | 11,348 ms |
| ResNet18_Symmetric | 69,23% | 0,3112 | 22,815 juta | **7,050 ms** |
| EfficientNetB0_Gated | 69,23% | 0,2998 | 5,126 juta | 15,212 ms |

![Grafik benchmark](slide_10_model_comparison_chart.png)

**Catatan presenter:** MobileNetV3_AudioCNN dipilih **berdasarkan validasi**; pada test ia unggul di Top-1/macro F1, namun ResNet18 tercepat untuk forward saja. Jangan menyebut 11,348 ms sebagai latensi total aplikasi. Sumber: `BENCHMARK_3_MODELS/benchmark_comparison.csv`.

## Slide 11 — Augmentasi audio dan model aplikasi

**Audio train 39 kelas: 754 asli → 2.934 termasuk augmentasi; val/test tidak berubah.**

| Test 208 pasangan | Benchmark MobileNetV3 | Model aplikasi + aug. audio |
| --- | ---: | ---: |
| Top-1 | **86,54%** | 86,06% |
| Top-3 | 95,19% | **97,12%** |
| Macro F1 | 0,4965 | **0,5122** |

**Visual:** `../PPT_ASSETS/02_PREPROCESSING_AUGMENTATION/perbandingan_augmentasi_offline.png` menggambarkan **augmentasi gambar**; untuk membahas augmentasi **audio**, gunakan skema time stretch / shift / reverb / noise / gain buatan sendiri—**jangan** salah memberi label grafik gambar tersebut sebagai bukti augmentasi audio.

**Catatan presenter:** Model augmentasi yang dipakai aplikasi memperbaiki Top-3 dan macro F1, tetapi tidak Top-1 test. Ini dua eksperimen training berbeda; jangan mengklaim penyebab tunggal peningkatan. Sumber: `TRAINING_REPORTS_AUGMENTED_AUDIO/evaluation_test.json` dan `BENCHMARK_3_MODELS/benchmark_comparison.csv`.

## Slide 12 — Antarmuka dan panduan fret

1. Pilih akor dan aktifkan kamera; YOLO Pose mencari nut/fret secara otomatis.
2. Optical flow mengikuti gitar dan model tangan menyembunyikan overlay saat area tertutup.
3. Jika otomatis belum terkunci, klik 4 titik: nut S6, nut S1, fret 4 S6, fret 4 S1.

**Visual:** [SISIPKAN SCREENSHOT ASLI TAHAP 2 SAAT TITIK TAMPIL DI LEHER GITAR].

**Catatan presenter:** Kamera tidak dicerminkan. Deteksi otomatis menentukan geometri nut/fret, bukan memverifikasi bahwa penempatan jari pemain benar. Lihat `backend/services/guide_service.py`.

## Slide 13 — Hasil akhir, kesalahan, dan keterbatasan

- Model aplikasi: Top-1 **86,06%**, macro F1 **0,5122** pada 208 pasangan test.
- Per kategori (model aplikasi): `major` **99/100**, `sus` **1/4**, `7` **10/24**.
- Kelas minoritas dan perbedaan kondisi kamera/mikrofon nyata adalah tantangan.
- Belum ada angka hasil uji kegunaan/pengguna ataupun latensi end-to-end aplikasi.

![Confusion matrix model aplikasi](slide_13_confusion_matrix_test_AUGMENTED_AUDIO.png)

**Visual:** gunakan gambar di atas **untuk model aplikasi**; sumbernya `../TRAINING_REPORTS_AUGMENTED_AUDIO/confusion_matrix_test.png`. Matriks `../PPT_ASSETS/04_EVALUASI_BENCHMARK_3_MODEL/confusion_matrix_best.png` adalah **untuk model benchmark**, jangan tertukar.

**Catatan presenter:** Empat contoh `sus` terlalu sedikit untuk menggeneralisasi keberhasilan kategori tersebut. Test dataset tidak mengukur panduan fret pada gitar sebenarnya.

## Slide 14 — Demo (opsional jika perangkat tersedia)

- Tahap 1: petik satu senar kosong → tampil status dan arahan stem.
- Tahap 2: pilih akor → kalibrasi kamera → lihat titik panduan pada leher gitar.
- Tahap 3: petik akor → bandingkan Top-1 dengan target; lihat Top-3.

**Visual:** [SISIPKAN SCREENSHOT/REKAMAN DEMO PRIBADI].

**Catatan presenter:** Demo langsung bersifat ilustrasi; jangan menyebut satu contoh berhasil sebagai akurasi 86,06%. Siapkan rekaman cadangan bila browser menolak izin kamera/mikrofon. Jalankan dengan `python start_app.py` dari root, buka `http://localhost:5173`.

## Slide 15 — Kesimpulan dan pengembangan

**Kesimpulan:** alur tiga tahap telah dibuat; pada test dataset 208 pasangan, model aplikasi menghasilkan **86,06% Top-1** dan **0,5122 macro F1**. Benchmark MobileNetV3_AudioCNN dipilih dengan validasi dan mencapai **86,54% Top-1** pada test.

**Selanjutnya:** data serentak audio–video yang lebih beragam, coverage kelas/split lebih merata, pengujian panduan kamera pada gitar nyata, dan pengukuran latensi end-to-end.

**Catatan presenter:** Tegaskan perbedaan angka model benchmark dan angka checkpoint yang dipakai web.

## Slide 16 — Sumber data dan tanya jawab

- CSV split: `DATASET_GABUNGAN/split_audio.csv`, `split_gambar.csv`.
- Metrik: `TRAINING_REPORTS*/evaluation_test.json`; benchmark: `BENCHMARK_3_MODELS/benchmark_comparison.md`.
- Rancangan dan hasil lengkap: [LAPORAN_PROYEK.md](LAPORAN_PROYEK.md).
- Literatur primer untuk bibliografi: [ISI DAFTAR PUSTAKA SESUAI FORMAT KAMPUS].

**Tanya jawab yang perlu disiapkan:** Mengapa 1.282 audio tetapi hanya 1.082 pada 39 kelas? Mengapa ada 208 pasangan uji padahal 164 audio/104 gambar? Mengapa varian augmentasi dipakai meski Top-1 test lebih rendah? Apakah panduan mendeteksi jari? Apa arti 7,050 ms pada benchmark? Jawaban ringkas tersedia pada slide 5–13 dan laporan.

---

### Checklist sebelum ekspor PPT

- [ ] Identitas, judul, tahun, dan aturan jumlah slide sesuai institusi.
- [ ] Salin setiap bagian menjadi satu slide; tempatkan gambar resolusi asli dari `PPT_ASSETS/`.
- [ ] Ambil screenshot aplikasi nyata untuk slide 1/4/12/14; jangan menampilkan foto dataset sebagai bukti uji kamera langsung.
- [ ] Bedakan angka **benchmark**, **V2**, dan **model aplikasi augmentasi**; jangan gunakan confusion matrix benchmark untuk klaim model aplikasi.
- [ ] Tulis sumber singkat pada kaki slide berbasis angka dan daftar pustaka primer di slide akhir/lampiran.
- [ ] Cek tampilan proyektor, font, satuan (%) vs nilai F1 (0–1), serta keterbacaan tabel.
