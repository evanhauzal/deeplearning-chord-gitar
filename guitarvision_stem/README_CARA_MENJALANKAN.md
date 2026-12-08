# Modul Koreksi Stem GuitarVision

Implementasi ini mengikuti `README_Koreksi_Stem.md`:
- pYIN (`librosa.pyin`) untuk satu nada/satu senar kosong;
- stem standar A4 = 440 Hz;
- urutan senar 6 sampai 1: E2, A2, D3, G3, B3, E4;
- toleransi awal 5 cent;
- arahan: **kencangkan**, **kendurkan**, atau **sudah pas**.

## Struktur

- `tuner.py` — fungsi utama pemeriksa stem.
- `synthetic_test.py` — uji 42 kasus sintetis (6 senar x 7 offset).
- `evaluate_recordings.py` — evaluasi rekaman sendiri dari `manifest_stem.csv`.
- `stem_cli.py` — alur lokal berurutan enam senar, tanpa UI grafis.
- `manifest_stem.csv` — contoh format manifest rekaman.
- `tests/test_tuner.py` — pengujian otomatis dengan pytest.

## 1. Instalasi

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

Linux/macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Jika hanya ingin uji file/sintetis, `sounddevice` tidak wajib. Paket itu hanya diperlukan untuk mode mikrofon `stem_cli.py`.

## 2. Uji sintetis

```bash
python synthetic_test.py
```

Hasil disimpan ke `hasil_uji_sintetis.csv`.

Kriteria dari README: semua offset negatif harus memberi arahan **kencangkan**, semua offset positif **kendurkan**, dan offset 0 **sudah pas**.

## 3. Rekam data sendiri

Untuk setiap senar, rekam satu senar kosong per klip selama 3–5 detik. Redam senar lain.

Kondisi yang disarankan:
- pas;
- sekitar -50, -25, -10 cent;
- sekitar +10, +25, +50 cent;
- ulangi beberapa kali;
- variasikan noise, ruangan, jarak mikrofon, dan bila ada jenis gitar.

Nilai `selisih_cent_acuan` harus dibaca dari tuner acuan saat rekaman, bukan diasumsikan.

Simpan WAV ke folder `rekaman/`, kemudian isi satu baris per file di `manifest_stem.csv`.

## 4. Evaluasi rekaman

```bash
python evaluate_recordings.py manifest_stem.csv
```

Keluaran:
- `hasil_evaluasi_rekaman.csv` — hasil setiap klip;
- `ringkasan_per_senar.csv` — MAE cent dan ketepatan arah per senar;
- `confusion_matrix.csv` — confusion matrix rendah/pas/tinggi.

Jumlah klip yang gagal dideteksi juga dicetak.

## 5. Coba lokal secara berurutan

### Dengan mikrofon

```bash
python stem_cli.py
```

Program meminta senar 6 → 1 secara berurutan. Setelah hasil **sudah pas**, program pindah ke senar berikutnya.

### Dengan enam file WAV

Urutan wajib: E2 A2 D3 G3 B3 E4.

```bash
python stem_cli.py --files e2.wav a2.wav d3.wav g3.wav b3.wav e4.wav
```

## 6. Mengubah toleransi

Toleransi awal mengikuti dokumen, yaitu 5 cent. Contoh 7 cent:

```bash
python synthetic_test.py --tol 7
python evaluate_recordings.py manifest_stem.csv --tol 7
python stem_cli.py --tol 7
```

Toleransi akhir sebaiknya dipilih setelah membandingkan hasil rekaman nyata dan dicatat alasannya di laporan.

## 7. Catatan batasan

- Hanya satu senar/nada pada satu waktu.
- Bukan model deep learning dan bukan bagian dari perbandingan minimal tiga model.
- 0,3 detik awal petikan dilewati secara default.
- Senar E2 (82,41 Hz) perlu diperhatikan khusus saat pengujian nyata.
- Arah putaran pasak tidak ditentukan karena berbeda antar gitar; program hanya mengatakan kencangkan/kendurkan.
- Data uji modul stem tidak dihitung sebagai dataset 3000 pasangan foto+audio proyek utama.
