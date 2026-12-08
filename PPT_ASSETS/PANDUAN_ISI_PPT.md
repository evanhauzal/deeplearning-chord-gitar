# Panduan isi PPT — klasifikasi chord gitar multimodal

Angka di bawah bersumber dari `DATASET_GABUNGAN/split_*.csv`,
`TRAINING_REPORTS*/evaluation_test.json`, dan `BENCHMARK_3_MODELS/benchmark_comparison.csv`.
Kategori mengikuti **`kategori_5` sumber CSV**, bukan turunan otomatis dari label chord.
Contoh gambar dan audio berlabel sama adalah **pasangan per kelas**, bukan rekaman
audio yang disinkronkan dengan foto pada saat pengambilan data.

## Tabel 1 — Distribusi dataset

| Kategori | Audio akustik | Gambar asli | Gambar ekspansi |
| --- | --- | --- | --- |
| major | 429 | 422 | 2186 |
| minor | 168 | 164 | 836 |
| sus | 31 | 17 | 127 |
| # | 490 | 17 | 87 |
| 7 | 164 | 19 | 89 |
| Total | 1282 | 639 | 3325 |

## Tabel 2 — Pembagian split dan anti-leakage

| Modalitas | Train | Val | Test | Total |
| --- | --- | --- | --- | --- |
| Audio akustik | 896 | 193 | 193 | 1282 |
| Gambar asli | 431 | 104 | 104 | 639 |
| Gambar ekspansi | 3117 | 104 | 104 | 3325 |

Irisan `recording_group` train–val, train–test, dan val–test: **0** pada
masing-masing modalitas (audio dan gambar). Augmentasi offline hanya pada train.
Jumlah file tidak sama dengan jumlah pasangan evaluasi; **test = 208 pasangan**.

## Tabel 3 — Perbandingan uji V1 dan V2

| Metrik uji (208 pasangan) | V1 | V2 |
| --- | --- | --- |
| Top-1 Accuracy | 57,69% | 84,62% |
| Top-3 Accuracy | 70,67% | 94,71% |
| Macro F1 | 25,15% | 47,99% |
| 5-Category Accuracy | 90,38% | 87,02% |

**Koreksi:** urutan Macro F1 pada permintaan tertukar: menurut laporan asli
V1 = **25,15%** dan V2 = **47,99%**. Grafik dan tabel mengikuti artefak asli.
Macro F1 adalah rerata F1 per kelas; akurasi 5 kategori metrik berbeda.

## Tabel 4 — Benchmark tiga model (uji 208 pasangan)

| Model | Parameter (M) | Training (detik) | Latensi (ms/sampel) | Top-1 | Top-3 | Macro F1 | 5-kategori |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MobileNetV3_AudioCNN | 1.734 | 68.01 | 11.348 | 86.54% | 95.19% | 0.4965 | 87.98% |
| ResNet18_Symmetric_Multimodal | 22.815 | 138.43 | 7.05 | 69.23% | 81.25% | 0.3112 | 79.81% |
| EfficientNetB0_GatedAttention_Multimodal | 5.126 | 163.8 | 15.212 | 69.23% | 85.58% | 0.2998 | 79.81% |

**Pemenang: MobileNetV3_AudioCNN**, dipilih berdasarkan skor **validasi**,
bukan data test. Latensi hanya forward batch=1, bukan preprocessing end-to-end;
waktu training tidak mencakup preload/preflight (lihat benchmark_comparison.md).
Laporan `classification_report_best.csv` dan `confusion_matrix_best.png`
merupakan artefak pemenang yang disalin dari folder benchmark.

## Susunan salindia dan peta semua gambar

| Urutan | Bagian | Gambar dari PPT_ASSETS/ | Isi utama |
| --- | --- | --- | --- |
| 1 | Latar Belakang | — | Masalah identifikasi akor gitar; dua modalitas saling melengkapi. |
| 2 | Dataset | `01_DATASET/distribusi_dataset_5kategori.png` | Tabel 1; 39 kelas chord, 5 kategori. |
| 3 | Dataset / Input | `01_DATASET/contoh_sampel_multimodal/visual_input_multimodal_C_maj.png` | Foto + waveform + Log-Mel dan Chroma untuk C_maj. |
| 4 | Dataset / Input | `01_DATASET/contoh_sampel_multimodal/visual_input_multimodal_A_min.png` | Ulangi untuk A_min; file .jpg/.wav tersedia di subfolder yang sama. |
| 5 | Preprocessing / Anti-Leakage | `02_PREPROCESSING_AUGMENTATION/distribusi_split_anti_leakage.png` | Tabel 2; irisannya 0 per modalitas. |
| 6 | Augmentasi | `02_PREPROCESSING_AUGMENTATION/perbandingan_augmentasi_offline.png` | Foto asli + 3 variasi tanpa horizontal flip; 4 .jpg tersedia di subfolder contoh. |
| 7 | Fitur audio | `05_SNIPPET_KODE/card_kode_1_fitur_audio.png` | Pemisahan harmonik, Log-Mel, Chroma CQT. |
| 8 | Arsitektur | `05_SNIPPET_KODE/card_kode_2_arsitektur_multimodal.png` | MobileNetV3 + audio CNN + modality dropout + fusi. |
| 9 | Training V1 vs V2 | `03_ARSITEKTUR_TRAINING_V1_V2/kurva_training_v2.png` | Kurva training V2 dan pencegahan overfitting. |
| 10 | Hasil V1 vs V2 | `03_ARSITEKTUR_TRAINING_V1_V2/perbandingan_v1_vs_v2.png` | Tabel 3; tekankan Top-1 dan Macro F1. |
| 11 | Evaluasi 3 Model | `04_EVALUASI_BENCHMARK_3_MODEL/model_comparison_chart.png` | Tabel 4; perbandingan metrik. |
| 12 | Efisiensi Benchmark | `04_EVALUASI_BENCHMARK_3_MODEL/tradeoff_akurasi_vs_parameter.png` | Ukuran gelembung = total parameter (M). |
| 13 | Analisis Kesalahan | `04_EVALUASI_BENCHMARK_3_MODEL/confusion_matrix_best.png` | Confusion matrix pemenang; `classification_report_best.csv` untuk detail. |
| 14 | Demo inferensi | `05_SNIPPET_KODE/card_kode_3_inferensi_prediksi.png` | Cocokkan chord target dengan hasil dari audio + foto. |

Tiga snippet `.py` tersedia berdampingan dengan gambar kartu di `05_SNIPPET_KODE/`.
Snippet arsitektur merujuk subclass `benchmark_models.py` dan induknya
`multimodal_model.py`; snippet inferensi merangkum jalur V2 dengan model sudah dimuat.
Semua grafik baru dan kartu kode diekspor sebagai PNG **300 DPI**; grafik laporan
yang disalin dipertahankan identik dengan berkas sumbernya.
