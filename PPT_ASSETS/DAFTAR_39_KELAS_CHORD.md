# Daftar 39 Kelas Chord Multimodal (Audio + Gambar)

Dokumen ini dihasilkan otomatis oleh `inspect_39_classes.py` dari `DATASET_GABUNGAN/split_audio.csv`, `DATASET_GABUNGAN/split_gambar.csv`, dan `load_metadata()` pada `multimodal_dataset.py`.

## 1. Matriks 12 Nada Dasar × 4 Tipe Akor (48 Kombinasi Teoretis)

Pemetaan 12 nada dasar (`C`, `Cs`, `D`, `Ds`, `E`, `F`, `Fs`, `G`, `Gs`, `A`, `As`, `B`) terhadap 4 tipe akor (`maj`, `min`, `7`, `sus`):

- `[✓]` = Lolos berpasangan (`is_multimodal_paired == True`, masuk ke 39 kelas model)
- `[✗]` = Tidak masuk (tidak berpasangan / kosong di salah satu atau kedua modalitas)

| Nada Dasar | `maj` | `min` | `7` | `sus` |
| :--- | :---: | :---: | :---: | :---: |
| **C** | [✓] `C_maj` (#11) | [✓] `C_min` (#12) | [✓] `C_7` (#10) | [✓] `C_sus` (#13) |
| **Cs** | [✓] `Cs_maj` (#14) | [✗] `Cs_min` (hanya audio) | [✗] `Cs_7` (hanya audio) | [✓] `Cs_sus` (#15) |
| **D** | [✓] `D_maj` (#17) | [✓] `D_min` (#18) | [✓] `D_7` (#16) | [✓] `D_sus` (#19) |
| **Ds** | [✓] `Ds_maj` (#20) | [✗] `Ds_min` (hanya audio) | [✗] `Ds_7` (hanya audio) | [✓] `Ds_sus` (#21) |
| **E** | [✓] `E_maj` (#23) | [✓] `E_min` (#24) | [✓] `E_7` (#22) | [✓] `E_sus` (#25) |
| **F** | [✓] `F_maj` (#28) | [✓] `F_min` (#29) | [✓] `F_7` (#27) | [✓] `F_sus` (#30) |
| **Fs** | [✓] `Fs_maj` (#31) | [✗] `Fs_min` (hanya audio) | [✗] `Fs_7` (hanya audio) | [✓] `Fs_sus` (#32) |
| **G** | [✓] `G_maj` (#34) | [✓] `G_min` (#35) | [✓] `G_7` (#33) | [✓] `G_sus` (#36) |
| **Gs** | [✓] `Gs_maj` (#37) | [✗] `Gs_min` (hanya audio) | [✗] `Gs_7` (hanya audio) | [✓] `Gs_sus` (#38) |
| **A** | [✓] `A_maj` (#1) | [✓] `A_min` (#2) | [✓] `A_7` (#0) | [✓] `A_sus` (#3) |
| **As** | [✓] `As_maj` (#4) | [✗] `As_min` (hanya audio) | [✗] `As_7` (hanya audio) | [✗] `As_sus` (kosong di keduanya) |
| **B** | [✓] `B_maj` (#6) | [✓] `B_min` (#7) | [✓] `B_7` (#5) | [✓] `B_sus` (#8) |

**Ringkasan Matriks:** 37 kombinasi dari matriks 48 lolos (`is_multimodal_paired == True`), ditambah 2 kelas enharmonis (`Bs_maj` #9 dan `Es_maj` #26) sehingga total menjadi **39 kelas berpasangan**, sementara 11 kombinasi pada matriks 48 tidak masuk.

### Daftar 11 Kombinasi Matriks 48 yang Tidak Masuk & Penyebabnya

| No | Kombinasi | Jumlah Audio (CSV) | Jumlah Gambar (CSV) | Penyebab |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `Cs_min` | 19 | 0 | Hanya ada di audio (19 file audio, 0 gambar) |
| 2 | `Cs_7` | 17 | 0 | Hanya ada di audio (17 file audio, 0 gambar) |
| 3 | `Ds_min` | 4 | 0 | Hanya ada di audio (4 file audio, 0 gambar) |
| 4 | `Ds_7` | 35 | 0 | Hanya ada di audio (35 file audio, 0 gambar) |
| 5 | `Fs_min` | 6 | 0 | Hanya ada di audio (6 file audio, 0 gambar) |
| 6 | `Fs_7` | 32 | 0 | Hanya ada di audio (32 file audio, 0 gambar) |
| 7 | `Gs_min` | 17 | 0 | Hanya ada di audio (17 file audio, 0 gambar) |
| 8 | `Gs_7` | 30 | 0 | Hanya ada di audio (30 file audio, 0 gambar) |
| 9 | `As_min` | 23 | 0 | Hanya ada di audio (23 file audio, 0 gambar) |
| 10 | `As_7` | 17 | 0 | Hanya ada di audio (17 file audio, 0 gambar) |
| 11 | `As_sus` | 0 | 0 | Kosong di keduanya (0 audio, 0 gambar) |

## 2. Tabel Rincian 39 Kelas Berpasangan (Indeks 0–38)

| Indeks | Label Kelas (`chord_label_aligned`) | Kategori | Audio (Train / Val / Test / Total) | Gambar Asli (Train / Val / Test) | Gambar Setelah Augmentasi (Train / Val / Test) | Pasangan Uji (`max(Audio Test, Gambar Test)`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | `A_7` | `7` | 21 / 5 / 5 / 31 | 1 / 1 / 1 | 11 / 1 / 1 | 5 |
| 1 | `A_maj` | `major` | 41 / 9 / 9 / 59 | 152 / 33 / 33 | 1064 / 33 / 33 | 33 |
| 2 | `A_min` | `minor` | 17 / 4 / 4 / 25 | 80 / 17 / 17 | 560 / 17 / 17 | 17 |
| 3 | `A_sus` | `sus` | 3 / 1 / 1 / 5 | 1 / 1 / 1 | 11 / 1 / 1 | 1 |
| 4 | `As_maj` | `#` | 45 / 9 / 10 / 64 | 1 / 1 / 1 | 11 / 1 / 1 | 10 |
| 5 | `B_7` | `7` | 14 / 3 / 3 / 20 | 1 / 1 / 1 | 11 / 1 / 1 | 3 |
| 6 | `B_maj` | `major` | 26 / 6 / 6 / 38 | 82 / 18 / 17 | 574 / 18 / 17 | 17 |
| 7 | `B_min` | `minor` | 9 / 2 / 1 / 12 | 11 / 2 / 2 | 77 / 2 / 2 | 2 |
| 8 | `B_sus` | `sus` | 1 / 0 / 1 / 2 | 1 / 1 / 1 | 11 / 1 / 1 | 1 |
| 9 | `Bs_maj` | `#` | 1 / 0 / 1 / 2 | 1 / 0 / 0 | 11 / 0 / 0 | 1 |
| 10 | `C_7` | `7` | 22 / 5 / 4 / 31 | 1 / 1 / 1 | 11 / 1 / 1 | 4 |
| 11 | `C_maj` | `major` | 51 / 11 / 11 / 73 | 12 / 3 / 2 | 84 / 3 / 2 | 11 |
| 12 | `C_min` | `minor` | 6 / 1 / 1 / 8 | 1 / 1 / 1 | 7 / 1 / 1 | 1 |
| 13 | `C_sus` | `sus` | 3 / 1 / 1 / 5 | 1 / 0 / 0 | 11 / 0 / 0 | 1 |
| 14 | `Cs_maj` | `#` | 37 / 8 / 8 / 53 | 1 / 1 / 1 | 11 / 1 / 1 | 8 |
| 15 | `Cs_sus` | `sus` | 1 / 0 / 1 / 2 | 1 / 0 / 1 | 11 / 0 / 1 | 1 |
| 16 | `D_7` | `7` | 9 / 2 / 2 / 13 | 1 / 0 / 1 | 11 / 0 / 1 | 2 |
| 17 | `D_maj` | `major` | 27 / 5 / 6 / 38 | 12 / 3 / 3 | 84 / 3 / 3 | 6 |
| 18 | `D_min` | `minor` | 22 / 5 / 5 / 32 | 9 / 2 / 2 | 63 / 2 / 2 | 5 |
| 19 | `D_sus` | `sus` | 7 / 2 / 1 / 10 | 1 / 0 / 0 | 11 / 0 / 0 | 1 |
| 20 | `Ds_maj` | `#` | 44 / 10 / 9 / 63 | 1 / 1 / 1 | 11 / 1 / 1 | 9 |
| 21 | `Ds_sus` | `sus` | 1 / 0 / 0 / 1 | 1 / 0 / 0 | 11 / 0 / 0 | 0 |
| 22 | `E_7` | `7` | 19 / 4 / 4 / 27 | 1 / 0 / 1 | 11 / 0 / 1 | 4 |
| 23 | `E_maj` | `major` | 38 / 8 / 8 / 54 | 12 / 3 / 3 | 84 / 3 / 3 | 8 |
| 24 | `E_min` | `minor` | 24 / 5 / 5 / 34 | 9 / 2 / 2 | 63 / 2 / 2 | 5 |
| 25 | `E_sus` | `sus` | 1 / 0 / 1 / 2 | 1 / 0 / 0 | 11 / 0 / 0 | 1 |
| 26 | `Es_maj` | `#` | 1 / 0 / 0 / 1 | 1 / 0 / 0 | 11 / 0 / 0 | 0 |
| 27 | `F_7` | `7` | 15 / 3 / 3 / 21 | 1 / 1 / 1 | 11 / 1 / 1 | 3 |
| 28 | `F_maj` | `major` | 68 / 15 / 15 / 98 | 12 / 3 / 2 | 84 / 3 / 2 | 15 |
| 29 | `F_min` | `minor` | 16 / 3 / 3 / 22 | 1 / 1 / 1 | 7 / 1 / 1 | 3 |
| 30 | `F_sus` | `sus` | 2 / 1 / 1 / 4 | 1 / 0 / 0 | 11 / 0 / 0 | 1 |
| 31 | `Fs_maj` | `#` | 37 / 8 / 8 / 53 | 1 / 1 / 1 | 11 / 1 / 1 | 8 |
| 32 | `Fs_sus` | `sus` | 1 / 0 / 0 / 1 | 1 / 0 / 0 | 11 / 0 / 0 | 0 |
| 33 | `G_7` | `7` | 15 / 3 / 3 / 21 | 1 / 1 / 1 | 11 / 1 / 1 | 3 |
| 34 | `G_maj` | `major` | 48 / 11 / 10 / 69 | 12 / 3 / 2 | 84 / 3 / 2 | 10 |
| 35 | `G_min` | `minor` | 25 / 5 / 5 / 35 | 1 / 1 / 1 | 7 / 1 / 1 | 5 |
| 36 | `G_sus` | `sus` | 1 / 1 / 1 / 3 | 1 / 0 / 1 | 11 / 0 / 1 | 1 |
| 37 | `Gs_maj` | `#` | 34 / 8 / 7 / 49 | 1 / 1 / 1 | 11 / 1 / 1 | 7 |
| 38 | `Gs_sus` | `sus` | 1 / 0 / 0 / 1 | 1 / 0 / 0 | 11 / 0 / 0 | 0 |
| **Total (39 Kelas Berpasangan)** | **39 Kelas** | **5 Kategori** | **754 / 164 / 164 / 1.082** | **431 / 104 / 104** | **3.117 / 104 / 104** | **213** (aktual dataset test: **208**) |

> **Catatan Rekonsiliasi Total:**
> - **Audio seluruh `split_audio.csv`** (termasuk 10 kelas *audio-only* / 200 file dengan `is_multimodal_paired == False`): **896 / 193 / 193 / 1.282**.
> - **Pasangan Uji:** Penjumlahan `max(Audio Test, Gambar Test)` di seluruh 39 kelas adalah **213**, sedangkan jumlah pasangan aktual pada `MultimodalChordDataset('test')` adalah **208** (selisih 5 berasal dari `Bs_maj`, `C_sus`, `D_sus`, `Es_maj`, dan `F_sus` yang hanya memiliki audio di split `test` tanpa gambar di split `test`).

## 3. Daftar Contoh Pasangan File per Kelas (Siap Tanya Jawab Presentasi)

Masing-masing 1 contoh file `.wav` (`DATASET_GABUNGAN/AUDIO/<kategori_asal>/<label>/`) dan 1 contoh file `.jpg` (`DATASET_GABUNGAN/GAMBAR/<kategori_asal>/<label>/`) untuk setiap kelas:

| Indeks | Label Kelas | Contoh File Audio (`.wav`) | Contoh File Gambar (`.jpg`) |
| :---: | :--- | :--- | :--- |
| 0 | `A_7` | `guitarset_08efd78092a3a050.wav` | `Chord_Labeled_b3ba4ac6f9c02b6c.jpg` |
| 1 | `A_maj` | `guitarset_032bcda60f695dd9.wav` | `guitar-chords-dataset_8224ddd10681aa1a.jpg` |
| 2 | `A_min` | `guitarset_045ac9f3e5a0ce45.wav` | `guitar-chords-dataset_bd2248838bd168b6.jpg` |
| 3 | `A_sus` | `guitarset_420f6020a49fccbe.wav` | `Chord_Labeled_4e8ae23969fcf23c.jpg` |
| 4 | `As_maj` | `guitarset_0b5943abb26d4d89.wav` | `Chord_Labeled_e2d25fd1b7881366.jpg` |
| 5 | `B_7` | `guitarset_08d839d8524f903b.wav` | `Chord_Labeled_6337340a555a7644.jpg` |
| 6 | `B_maj` | `guitarset_0c9811f63bca2af0.wav` | `guitar-chords-dataset_7d4bfccc38c396d8.jpg` |
| 7 | `B_min` | `guitarset_090248d5c8a80c6c.wav` | `guitar-chords-dataset_305cd819f97cd171.jpg` |
| 8 | `B_sus` | `mandiri_tambahan_89965baba70cc546.wav` | `Chord_Labeled_83719887bd033313.jpg` |
| 9 | `Bs_maj` | `mandiri_tambahan_19f069eecb14d46c.wav` | `gambar_ss__Bs_maj__0001.jpg` |
| 10 | `C_7` | `guitarset_02a65aa783f35b94.wav` | `Chord_Labeled_e11e3d2e7d59a6c0.jpg` |
| 11 | `C_maj` | `guitarset_061157a345616502.wav` | `guitar-chords-dataset_bb40d2b7b87d3f66.jpg` |
| 12 | `C_min` | `guitarset_3a5f76626d8827d1.wav` | `Chord_Labeled_89920c571ae1807d.jpg` |
| 13 | `C_sus` | `guitarset_171ed380772e2aa6.wav` | `gambar_ss__C_sus__0001.jpg` |
| 14 | `Cs_maj` | `guitarset_01b0f34b3326d738.wav` | `Chord_Labeled_5b5ca1b2888e7517.jpg` |
| 15 | `Cs_sus` | `guitarset_3696e4ec3dc4e7e9.wav` | `Chord_Labeled_cc6aa318d00bf7eb.jpg` |
| 16 | `D_7` | `guitarset_1fa177d872ad386a.wav` | `Chord_Labeled_68441afce4288e81.jpg` |
| 17 | `D_maj` | `guitarset_000f97bbf63f5b5f.wav` | `guitar-chords-dataset_c60892ef92f5d021.jpg` |
| 18 | `D_min` | `guitarset_00dc09e551fca6e4.wav` | `guitar-chords-dataset_9ac42ff8ecf6c97d.jpg` |
| 19 | `D_sus` | `guitarset_0972f7ab5571acb2.wav` | `gambar_ss__D_sus__0001.jpg` |
| 20 | `Ds_maj` | `guitarset_033ef01345d2af31.wav` | `Chord_Labeled_a901fc4312163fb3.jpg` |
| 21 | `Ds_sus` | `guitarset_603362a9feddacd6.wav` | `Chord_Labeled_a88e7eede681cafd.jpg` |
| 22 | `E_7` | `guitarset_266e0a661195a0bc.wav` | `Chord_Labeled_a71c14b016841f72.jpg` |
| 23 | `E_maj` | `guitarset_00c94a7d33b72326.wav` | `guitar-chords-dataset_e994433773bffd3e.jpg` |
| 24 | `E_min` | `guitarset_019a12f8b95e802b.wav` | `guitar-chords-dataset_73f0fc216d03806c.jpg` |
| 25 | `E_sus` | `mandiri_tambahan_23a7c7db9641b774.wav` | `gambar_ss__E_sus__0001.jpg` |
| 26 | `Es_maj` | `mandiri_2__Es_maj__0001.wav` | `gambar_ss__Es_maj__0001.jpg` |
| 27 | `F_7` | `guitarset_46439295db0fdaeb.wav` | `Chord_Labeled_d944656425fd68f1.jpg` |
| 28 | `F_maj` | `guitarset_02c3b635a9750c97.wav` | `guitar-chords-dataset_7144b973655d78f7.jpg` |
| 29 | `F_min` | `guitarset_007770cb03a2c310.wav` | `Chord_Labeled_75ed929c18812ddd.jpg` |
| 30 | `F_sus` | `guitarset_91085403665f9575.wav` | `gambar_ss__F_sus__0001.jpg` |
| 31 | `Fs_maj` | `guitarset_00303b5fddb3a537.wav` | `Chord_Labeled_d3c1d7e50c91b3ce.jpg` |
| 32 | `Fs_sus` | `guitarset_ef8f6b942d85b10d.wav` | `Chord_Labeled_68930c2fcd3dc5f5.jpg` |
| 33 | `G_7` | `guitarset_0a8731cf3562d6cd.wav` | `Chord_Labeled_5d957fbe1aceb919.jpg` |
| 34 | `G_maj` | `guitarset_040a5dbc138b300d.wav` | `guitar-chords-dataset_5155c03c13dbdbc7.jpg` |
| 35 | `G_min` | `guitarset_015f71518009f649.wav` | `Chord_Labeled_d1efedad0332a14a.jpg` |
| 36 | `G_sus` | `mandiri_de23a5ef76f632f4.wav` | `INDOOR_labeled_65d42f6540f77b6c.jpg` |
| 37 | `Gs_maj` | `guitarset_0b6cbf3fb663f28d.wav` | `Chord_Labeled_4b98bd298dd87417.jpg` |
| 38 | `Gs_sus` | `guitarset_300fac39ac85b975.wav` | `Chord_Labeled_925aff470043befc.jpg` |
