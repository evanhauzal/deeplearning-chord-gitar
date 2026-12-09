# Draf Laporan Proyek — GuitarVision: Pengenalan Akor Gitar Audio–Visual dan Panduan Bermain

> **Cara pakai:** ini draf isi laporan, bukan klaim bahwa uji pengguna telah dilakukan. Ganti semua `[ISI ...]` dengan data pribadi/ketentuan kampus. Angka eksperimen di bawah berasal dari artefak proyek, bukan hasil uji kamera atau mikrofon di lingkungan nyata. Jika dataset/model dilatih ulang, perbarui tabel dari berkas sumber sebelum menyerahkan laporan. Naskah slide ada di [SLIDE_PRESENTASI.md](SLIDE_PRESENTASI.md).

**Nama:** [ISI NAMA] · **NIM:** [ISI NIM] · **Program studi:** [ISI] · **Pembimbing:** [ISI] · **Institusi/tahun:** [ISI]

## Abstrak

GuitarVision dikembangkan sebagai aplikasi web untuk membantu pengguna menyetem gitar, mempelajari posisi jari akor pada leher gitar melalui panduan kamera, dan mengenali akor berdasarkan audio serta gambar. Penelitian menggunakan dataset audio dan gambar gitar dengan 39 kelas akor berpasangan. Audio diproses menjadi representasi log-mel dan chroma, sedangkan gambar diproses menjadi masukan RGB untuk model multimodal. Dataset dibagi menurut kelompok rekaman untuk mengurangi kebocoran data dan pasangan audio–gambar dibuat berdasarkan **kesamaan kelas**, bukan rekaman yang berlangsung serentak. Pada evaluasi 208 pasangan uji, model V2 memperoleh akurasi Top-1 **84,62%** dan macro F1 **0,4799**. Benchmark tiga arsitektur memilih MobileNetV3_AudioCNN berdasarkan validasi; model tersebut mencapai Top-1 **86,54%** dan macro F1 **0,4965** pada test. Varian dengan augmentasi audio offline, yang digunakan aplikasi web, mencapai Top-1 **86,06%**, Top-3 **97,12%**, dan macro F1 **0,5122** pada test yang sama. Kinerja pada pasangan uji per kelas tidak otomatis menggambarkan kinerja pada petikan dan kamera pengguna sebenarnya; pengujian lapangan masih diperlukan.

**Kata kunci:** gitar, klasifikasi akor, multimodal, audio, citra, panduan fret.

## BAB I — Pendahuluan

### 1.1 Latar belakang

Pemain gitar pemula perlu memastikan keenam senar berada pada nada standar, mengetahui posisi jari, dan mengecek akor yang dimainkan. Informasi audio menggambarkan nada yang terdengar, sedangkan gambar menyediakan konteks visual dari kamera. Proyek ini menggabungkan keduanya dalam satu alur belajar. Akor yang berbeda dapat menghasilkan bunyi atau bentuk jari yang mirip; karena itu evaluasi dilakukan pada kelas akor, bukan hanya kategori mayor/minor.

### 1.2 Rumusan masalah

1. Bagaimana membangun dataset audio dan gambar yang dapat dipasangkan per kelas tanpa mencampur kelompok rekaman antar split?
2. Bagaimana memproses audio dan gambar agar dapat digunakan oleh model klasifikasi 39 kelas?
3. Bagaimana kinerja V1, V2, tiga arsitektur benchmark, serta varian augmentasi audio pada pasangan uji yang sama?
4. Bagaimana hasil model dan panduan posisi akor disajikan dalam aplikasi web tiga tahap?

### 1.3 Tujuan dan batasan

- Mengimplementasikan alur **stem → panduan fret → deteksi akor audio–visual**.
- Mengukur Top-1, Top-3, macro F1, akurasi lima kategori, dan coverage pasangan pada data uji.
- Membandingkan arsitektur dengan protokol benchmark yang tercatat di `BENCHMARK_3_MODELS/benchmark_comparison.md`.
- **Batasan:** foto dan audio dipasangkan berdasarkan label kelas; bukan pasangan kejadian yang direkam bersamaan. Panduan fret memakai YOLO Pose untuk deteksi nut/fret, optical flow untuk pelacakan, dan kalibrasi empat titik sebagai fallback; fitur ini tetap **tidak** memeriksa apakah jari benar-benar menekan senar dengan benar. Aplikasi belum mempunyai hasil pengukuran akurasi perangkat nyata atau studi pengguna yang dapat dikutip di sini.

## BAB II — Dasar Teori dan Rancangan

### 2.1 Komponen teknis

| Komponen | Peran | Rujukan implementasi |
| --- | --- | --- |
| Estimasi nada pYIN | Estimasi frekuensi dasar satu senar kosong dan selisih cent | `guitarvision_stem/tuner.py`, `backend/services/stem_service.py` |
| Fitur audio | Harmonic, log-mel spectrogram, chroma CQT | `multimodal_dataset.py`, `realtime_demo.py` |
| Fitur gambar | RGB 224×224 dan normalisasi ImageNet tanpa pembalikan horizontal | `multimodal_dataset.py`, `backend/services/multimodal_service.py` |
| Klasifikasi multimodal | Cabang citra dan audio, fusi, keluaran 39 kelas | `multimodal_model.py`, `benchmark_models.py` |
| Panduan fret | Diagram posisi akor; proyeksi posisi jari dan pelacakan perspektif setelah kalibrasi | `backend/services/fret_service.py`, `backend/services/guide_service.py`, `PANDUAN CHORD/scripts/benchmark_overlay/` |
| Aplikasi web | HTML/CSS/JavaScript; FastAPI REST dan WebSocket | `frontend/`, `backend/main.py` |

### 2.2 Definisi metrik

- **Top-1 accuracy:** proporsi pasangan uji dengan label prediksi pertama sama dengan label sebenarnya.
- **Top-3 accuracy:** proporsi pasangan uji dengan label sebenarnya di antara tiga prediksi teratas.
- **Macro F1:** rata-rata F1 seluruh **39 kelas**, termasuk kelas dengan sedikit sampel; bukan akurasi lima kategori.
- **Akurasi lima kategori:** proporsi prediksi yang kategori turunannya sama dengan kategori label sebenarnya (`major`, `minor`, `sus`, `#`, `7`). Pemetaan ini berasal dari `category_from_label()` dalam `multimodal_dataset.py`, **bukan** penghitungan `kategori_5` asal pada CSV distribusi dataset.
- **Latensi benchmark:** hanya forward model batch=1 pada perangkat benchmark, bukan waktu end-to-end termasuk perangkat, transfer, dan preprocessing.

### 2.3 Rujukan pustaka yang perlu dilengkapi

Arsitektur benchmark merujuk pada MobileNetV3 (Howard dkk., 2019), ResNet (He dkk., 2016), EfficientNet (Tan dan Le, 2019), serta Gated Multimodal Units (Arevalo dkk., 2017); rujukan ini menjelaskan arsitektur, **bukan** penelitian tentang akor gitar pada dataset proyek ini. Tambahkan sumber akademik terverifikasi tentang pYIN, log-mel, chroma, dan evaluasi klasifikasi sesuai format sitasi institusi. Jangan menjadikan nama di `benchmark_comparison.md` sebagai sitasi bibliografis lengkap tanpa melengkapi judul, venue, tahun, dan tautan sumber primer.

## BAB III — Metodologi

### 3.1 Dataset dan pembagian

Sumber data proyek disatukan menjadi `DATASET_GABUNGAN/`; metadata aktif berada pada `split_audio.csv` dan `split_gambar.csv`. Terdapat **39 kelas** yang mempunyai audio dan gambar pada dataset secara keseluruhan. Kategori berikut mengikuti **kategori sumber CSV**; jangan samakan dengan kategori turunan label pada metrik model. Angka dari `PPT_ASSETS/PANDUAN_ISI_PPT.md`:

| Kategori sumber | Audio asli | Gambar asli | Gambar setelah ekspansi |
| --- | ---: | ---: | ---: |
| major | 429 | 422 | 2.186 |
| minor | 168 | 164 | 836 |
| sus | 31 | 17 | 127 |
| # | 490 | 17 | 87 |
| 7 | 164 | 19 | 89 |
| **Total** | **1.282** | **639** | **3.325** |

| Cakupan | Train | Val | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Semua audio asli (`split_audio.csv`) | 896 | 193 | 193 | 1.282 |
| Audio asli pada 39 kelas berpasangan | 754 | 164 | 164 | 1.082 |
| Gambar asli | 431 | 104 | 104 | 639 |
| Gambar setelah ekspansi | 3.117 | 104 | 104 | 3.325 |

Perbedaan audio seluruh dataset dan audio pada 39 kelas berpasangan adalah **200 file audio dari 10 kelas audio-only**. Berdasarkan audit pada `PPT_ASSETS/PANDUAN_ISI_PPT.md`, irisan `recording_group` antarsplit adalah **0** untuk audio dan gambar. Namun pasangan multimodal dihasilkan dengan pencocokan **label dalam split yang sama** dan penjadwalan berulang sampel kelas kecil (`multimodal_dataset.py`), bukan sinkronisasi frame dengan rekaman. Pada split test, 5 audio di 5 kelas tidak memiliki gambar kelas yang sama; evaluasi aktual menggunakan **208 pasangan**, bukan jumlah sederhana 164 audio atau 104 gambar. Lihat `TRAINING_REPORTS_V2/pairing_coverage.json`.

![Distribusi kategori dataset](../PPT_ASSETS/01_DATASET/distribusi_dataset_5kategori.png)

*Gambar 3.1. Distribusi kategori berdasarkan CSV sumber (`PPT_ASSETS/01_DATASET/distribusi_dataset_5kategori.png`).*

### 3.2 Persiapan data dan fitur

1. Audio akor yang digunakan model diseragamkan ke **22.050 Hz, mono, 1 detik**. Jalur V2 mengekstraksi komponen harmonik, log-mel (128 mel, FFT 2.048, hop 512, rentang 60–8.000 Hz), dan chroma CQT 12 nada; lihat `multimodal_dataset.py` dan `realtime_demo.py`.
2. Gambar RGB diubah ke **224×224** dan dinormalisasi seperti ImageNet; pembalikan horizontal tidak dipakai agar orientasi senar/posisi jari tidak tertukar.
3. Augmentasi audio **offline hanya pada train** menambah variasi tanpa mengubah tinggi nada melalui kombinasi time stretch, time shift, reverberasi, noise, dan gain. Manifest berada di `DATASET_GABUNGAN/manifest_augmented_audio.csv`; audio berpasangan train bertambah dari **754 menjadi 2.934** (termasuk audio asli), sedangkan val/test tidak diaugmentasi. Sumber: `ml_research/augment_audio_offline.py` dan `TRAINING_REPORTS_AUGMENTED_AUDIO/pairing_coverage.json`.
4. Kelas dipasangkan per label di tiap split. Sebelum augmentasi audio, pasangan train per epoch berjumlah **3.326**; setelah augmentasi audio **4.988** karena ada perulangan/pemasangan per kelas. Angka pasangan per epoch **bukan** jumlah berkas unik.

![Split dataset](../PPT_ASSETS/02_PREPROCESSING_AUGMENTATION/distribusi_split_anti_leakage.png)

*Gambar 3.2. Pembagian split dan pemeriksaan anti-leakage. Contoh input multimodal: [C_maj](../PPT_ASSETS/01_DATASET/contoh_sampel_multimodal/visual_input_multimodal_C_maj.png) dan [A_min](../PPT_ASSETS/01_DATASET/contoh_sampel_multimodal/visual_input_multimodal_A_min.png).*

### 3.3 Pelatihan, seleksi model, dan evaluasi

V1 menggunakan implementasi `train_and_evaluate.py`; V2 memakai cache fitur serta proses training pada `train_and_evaluate_v2.py`. Benchmark tiga arsitektur memakai seed **42**, **30 epoch**, batch bersama **64**, cache audio V2 dan protokol sampling/optimisasi yang dijelaskan di `BENCHMARK_3_MODELS/benchmark_comparison.md`. Skor validasi benchmark adalah **0,6 × macro F1 + 0,4 × Top-1**; checkpoint/pemenang dipilih pada validasi dan test dibaca setelah seleksi. Varian augmentasi audio dilatih dengan `train_mobilenetv3_augmented.py` dan artefaknya di `TRAINING_REPORTS_AUGMENTED_AUDIO/`. **Jangan menganggap perbedaan benchmark dan varian augmentasi sebagai estimasi sebab-akibat tunggal:** data train dan lama pelatihan/hasil validasinya berbeda.

### 3.4 Rancangan aplikasi

1. **Koreksi stem:** browser mengirim audio dari satu senar kosong; backend mengestimasi frekuensi pYIN pada 16 kHz, mengabaikan 0,3 detik awal, lalu membandingkan dengan E2/A2/D3/G3/B3/E4 (toleransi awal ±5 cent).
2. **Panduan fret:** pengguna memilih akor dan menyalakan kamera. Model YOLO Pose ONNX mendeteksi nut/fret secara berkala, sedangkan optical flow mengikuti perubahan perspektif di antara deteksi. Jika mode otomatis belum menemukan posisi, pengguna dapat mengklik nut senar 6, nut senar 1, fret 4 senar 6, dan fret 4 senar 1 sebagai kalibrasi manual. Model telapak/tangan serta pemeriksaan perubahan permukaan menyembunyikan titik ketika fretboard tertutup atau belum stabil. Diagram statis tetap tersedia.
3. **Deteksi akor:** mikrofon dan kamera memasok audio serta frame ke WebSocket; sistem menunggu onset petikan, memeriksa kualitas input, menghasilkan Top-1/Top-3 dan mencocokkan Top-1 dengan akor target. Model aplikasi memuat `TRAINING_REPORTS_AUGMENTED_AUDIO/best_mobilenetv3_audiocnn_aug.pt` (`backend/services/multimodal_service.py`).

**Diagram alur yang dapat digambar untuk laporan:** `Browser (mikrofon + kamera) → FastAPI/WebSocket → [tuner pYIN | panduan fret terkalibrasi | preprocessing audio + citra → model 39 kelas] → hasil di UI`. Untuk menggambar screenshot antarmuka, **[SISIPKAN TANGKAPAN LAYAR TAHAP 1/2/3 DARI PERANGKAT SENDIRI]**; jangan gunakan contoh foto dataset sebagai bukti demo kamera langsung.

## BAB IV — Hasil dan Pembahasan

### 4.1 V1 dan V2 pada test 208 pasangan

| Eksperimen | Top-1 | Top-3 | Macro F1 | Akurasi 5 kategori |
| --- | ---: | ---: | ---: | ---: |
| V1 | 57,69% | 70,67% | 0,2515 | 90,38% |
| V2 | 84,62% | 94,71% | 0,4799 | 87,02% |

Sumber: `TRAINING_REPORTS/evaluation_test.json` dan `TRAINING_REPORTS_V2/evaluation_test.json`. Dibanding V1, Top-1 V2 naik **26,93 poin persentase**, tetapi akurasi lima kategori turun; dua metrik tersebut menguji tingkat ketelitian label yang berbeda. Macro F1 V2 tetap di bawah 0,5: hasil pada kelas kecil belum merata.

![V1 vs V2](../PPT_ASSETS/03_ARSITEKTUR_TRAINING_V1_V2/perbandingan_v1_vs_v2.png)

### 4.2 Benchmark tiga arsitektur

| Arsitektur | Parameter (juta) | Waktu epoch total (s) | Forward batch=1 (ms) | Top-1 | Top-3 | Macro F1 | 5 kategori |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV3_AudioCNN | 1,734 | 68,01 | 11,348 | **86,54%** | **95,19%** | **0,4965** | **87,98%** |
| ResNet18_Symmetric_Multimodal | 22,815 | 138,43 | **7,050** | 69,23% | 81,25% | 0,3112 | 79,81% |
| EfficientNetB0_GatedAttention_Multimodal | 5,126 | 163,80 | 15,212 | 69,23% | 85,58% | 0,2998 | 79,81% |

Sumber: `BENCHMARK_3_MODELS/benchmark_comparison.csv`. MobileNetV3_AudioCNN dipilih melalui **validasi**, bukan karena melihat nilai test; ia unggul pada Top-1, Top-3, dan macro F1 test di benchmark, **tetapi bukan yang tercepat per forward**. Waktu epoch total tidak mencakup preload/preflight. Angka latensi merupakan pengukuran pada perangkat saat benchmark; **bukan jaminan performa web real-time**.

![Perbandingan model](../PPT_ASSETS/04_EVALUASI_BENCHMARK_3_MODEL/model_comparison_chart.png)

### 4.3 Model augmentasi audio yang dipakai aplikasi

| Model/test 208 pasangan | Top-1 | Top-3 | Macro F1 | 5 kategori |
| --- | ---: | ---: | ---: | ---: |
| Benchmark MobileNetV3_AudioCNN (tanpa augmentasi audio offline) | 86,54% | 95,19% | 0,4965 | 87,98% |
| MobileNetV3_AudioCNN + augmentasi audio offline | **86,06%** | **97,12%** | **0,5122** | **87,50%** |

Sumber: `BENCHMARK_3_MODELS/MobileNetV3_AudioCNN_evaluation.json` dan `TRAINING_REPORTS_AUGMENTED_AUDIO/evaluation_test.json`. Varian augmentasi menaikkan Top-3 dan macro F1, tetapi **tidak menaikkan Top-1** maupun akurasi lima kategori pada test ini. Hasil kategori model augmentasi: `major` **99/100**, `minor` **32/38**, `sus` **1/4**, `#` **40/42**, `7` **10/24**. Kelas `sus` dan `7` perlu perhatian khusus; angka support yang kecil membuat kesimpulan per kategori tidak stabil.

![Matriks kebingungan benchmark terbaik](../PPT_ASSETS/04_EVALUASI_BENCHMARK_3_MODEL/confusion_matrix_best.png)

*Perhatian: gambar di atas milik **model pemenang benchmark**, bukan varian augmentasi. Jika membahas kesalahan model yang dipakai aplikasi, gunakan `TRAINING_REPORTS_AUGMENTED_AUDIO/confusion_matrix_test.png`.*

### 4.4 Verifikasi perangkat lunak dan batas bukti

Tes otomatis yang sumber modulnya tersedia dilaporkan lulus **28 tes + 10 subtes** pada pemeriksaan proyek; ini menguji fungsi perangkat lunak, **bukan** tingkat keberhasilan pengguna bermain gitar. Empat tes lama belum dapat dikoleksi karena skrip sumber yang diuji tidak ada di workspace (`tests/test_align_and_split_dataset.py`, `test_clean_audio_stage2b.py`, `test_expand_train_images.py`, `test_ingest_new_mandiri_data.py`). Untuk laporan final, jalankan ulang perintah tes di `README.md`, simpan output bertanggal, dan isi hasil pengujian kamera/mikrofon sendiri: **[ISI JUMLAH PERANGKAT, SKENARIO, HASIL, FOTO/SCREENSHOT, TANGGAL]**.

## BAB V — Penutup

### 5.1 Kesimpulan

Sistem menyediakan satu alur web untuk penyeteman, panduan posisi akor dengan kamera terkalibrasi, dan pengenalan akor audio–visual. Pada test yang terdiri atas 208 pasangan berdasarkan kelas, benchmark MobileNetV3_AudioCNN mencapai Top-1 **86,54%** dan macro F1 **0,4965**; versi dengan augmentasi audio yang digunakan aplikasi mencapai Top-1 **86,06%** dan macro F1 **0,5122**. Angka tersebut berlaku pada protokol pengujian dataset, bukan pengukuran ketepatan sistem di semua kondisi pengguna.

### 5.2 Saran

1. Tambah rekaman dan gambar nyata tersinkronisasi dengan perangkat/cahaya yang bervariasi; evaluasi pada subjek/perangkat yang tidak muncul di train.
2. Perbaiki coverage split per kelas, khususnya kelas yang audio uji tidak mempunyai gambar dalam split yang sama; kumpulkan lebih banyak contoh `sus` dan `7`.
3. Ukur latensi **end-to-end**, kegagalan izin perangkat, tingkat keberhasilan deteksi otomatis versus kalibrasi manual, serta keakuratan panduan fret menggunakan gitar nyata.

## Lampiran — Sumber angka dan pekerjaan akhir

| Kebutuhan | Berkas rujukan |
| --- | --- |
| Definisi kelas dan contoh data | `PPT_ASSETS/DAFTAR_39_KELAS_CHORD.md`, `DATASET_GABUNGAN/split_audio.csv`, `split_gambar.csv` |
| Distribusi dataset dan inventaris visual | `PPT_ASSETS/PANDUAN_ISI_PPT.md`, folder `PPT_ASSETS/` |
| Metrik V1/V2 | `TRAINING_REPORTS/evaluation_test.json`, `TRAINING_REPORTS_V2/evaluation_test.json` |
| Benchmark | `BENCHMARK_3_MODELS/benchmark_comparison.md`, `benchmark_comparison.csv` |
| Model aplikasi dan coverage | `TRAINING_REPORTS_AUGMENTED_AUDIO/evaluation_test.json`, `pairing_coverage.json` |
| Kode aplikasi/panduan | `backend/main.py`, `backend/services/guide_service.py`, `backend/services/multimodal_service.py`, `frontend/` |

**Sebelum dikumpulkan:** isi identitas dan metode penelitian sesuai panduan kampus; buat daftar pustaka primer (jangan mengarang DOI/venue); tambahkan screenshot aplikasi sendiri beserta deskripsi pengujian dan tanggal; cek ulang tabel jika artefak berubah; ekspor ke PDF/Word dan periksa nomor gambar, kutipan, serta persyaratan format institusi. **Jangan menjalankan ulang training hanya untuk membuat laporan** karena perintah training dapat menimpa checkpoint/hasil yang ada.
