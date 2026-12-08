# Koreksi Stem Gitar (Tuner) untuk GuitarVision

Dokumen tugas untuk anggota yang mengerjakan modul koreksi stem.
Terakhir diperbarui: 21 November 2026.

## 1. Tujuan

Fitur pertama di aplikasi: pengguna memetik **satu senar kosong**, sistem mengukur
frekuensinya, lalu memberi arahan **kencangkan**, **kendurkan**, atau **sudah pas**.
Dilakukan berurutan dari senar 6 sampai senar 1. Setelah semua senar pas, pengguna
lanjut ke panduan titik jari dan deteksi chord multimodal.

## 2. Ruang lingkup

**Dikerjakan**

- Estimasi frekuensi satu senar kosong dan perhitungan selisih dalam cent.
- Aturan arahan (kencangkan, kendurkan, pas) dengan toleransi yang bisa diatur.
- Pengujian memakai data sintetis dan rekaman sendiri.

**Tidak dikerjakan di modul ini**

- Pelatihan model. Fitur ini memakai pemrosesan sinyal (pYIN), bukan deep learning.
- Mengenali chord atau memetik banyak senar sekaligus (pYIN hanya untuk satu nada).
- Pembentukan dataset 3000 pasangan foto + audio. Data uji stem **tidak dihitung**
  sebagai bagian dari 3000 itu.

**Prioritas:** modul cepat, dikerjakan setelah dataset utama dan model chord berjalan.
Karena bukan deep learning, modul ini **tidak** masuk hitungan "minimal 3 model yang
dibandingkan". Laporkan sebagai modul pendukung.

## 3. Cara kerja

1. Aplikasi meminta pengguna memetik satu senar kosong, mulai dari senar 6.
2. Audio direkam, bagian awal petikan dilewati, lalu frekuensi diestimasi dengan pYIN.
3. Selisih terhadap frekuensi target dihitung dalam cent.
4. Pesan ditampilkan sesuai selisih. Lanjut ke senar berikutnya kalau sudah pas.

### Frekuensi target (stem standar, A4 = 440 Hz, tanpa capo)

| Senar | Nada | Frekuensi (Hz) |
|-------|------|----------------|
| 6 | E2 | 82,41 |
| 5 | A2 | 110,00 |
| 4 | D3 | 146,83 |
| 3 | G3 | 196,00 |
| 2 | B3 | 246,94 |
| 1 | E4 | 329,63 |

### Rumus dan aturan

- `cent = 1200 × log2(f_terukur / f_target)`
- `cent < −toleransi`: nada terlalu rendah, **kencangkan**
- `cent > +toleransi`: nada terlalu tinggi, **kendurkan**
- selain itu: **sudah pas**

Mengencangkan senar menaikkan nada, mengendurkan menurunkan nada. Arah putaran pasak
berbeda antar gitar, jadi aplikasi cukup menyebut "kencangkan" atau "kendurkan".
Toleransi `5` cent pada kode di bawah hanya titik awal. Tentukan bersama kelompok
lewat pengujian dan catat alasannya.

## 4. Data yang dibutuhkan

Tidak ada dataset latih. Yang dibutuhkan hanya **data uji**.

| Sumber | Isi | Kegunaan | Kekurangan |
|--------|-----|----------|------------|
| Nada sintetis (buat sendiri) | Nada pada frekuensi senar, digeser dengan selisih cent yang diketahui persis. | Menguji arah arahan dan galat estimasi. Kebenarannya pasti. | Tidak ada noise dan karakter suara gitar. |
| Rekaman sendiri | Tiap senar kosong, stem pas dan sengaja diturunkan atau dinaikkan. | Uji paling mewakili kondisi nyata. | Kebenaran hanya sebagus tuner acuan. |
| Dataset publik (opsional) | Rekaman gitar beranotasi pada stem standar. | Uji kewajaran: pada stem standar, hasil seharusnya sebagian besar "pas". | Bukan untuk uji arah koreksi. Lihat catatan di bawah. |

### Dataset publik (opsional, uji kewajaran saja)

| Dataset | Tautan | Info | Catatan |
|---------|--------|------|---------|
| GuitarSet (NYU MARL dan Queen Mary C4DM) | https://zenodo.org/record/3371780 | Gitar akustik dengan pickup heksafonik (tiap senar terekam terpisah), anotasi kontur pitch, string/fret, chord. Sekitar 8 GB. | Makalah ISMIR 2018 mencantumkan CC BY 4.0. Konfirmasi lisensi di halaman Zenodo. |
| IDMT-SMT-Guitar (Fraunhofer IDMT) | https://zenodo.org/records/7544110 | Tujuh gitar pada stem standar. Subset kedua berisi 400 kejadian nada, tiap nada satu file, anotasi XML. Sekitar 1,3 GB. | Cek lisensi dan nada apa saja yang ada. Ambil hanya subset nada tunggal. |

**Catatan penting:** keduanya direkam pada stem standar dan tidak memuat label
penyimpangan stem, jadi **tidak bisa** membuktikan bahwa arahan kencangkan atau
kendurkan sudah benar arahnya. Penyimpangan beberapa cent mungkin ada pada rekaman
itu. Jangan dijadikan kebenaran tingkat cent.

## 5. Prosedur rekaman sendiri

**Peralatan:** HP atau mikrofon, tuner acuan (klip-on atau aplikasi, catat modelnya),
gitar yang dipakai demo.

**Kondisi yang direkam untuk tiap senar:**

- Stem pas (menurut tuner acuan)
- Sengaja turun dan naik dengan beberapa tingkat selisih, misalnya sekitar −50, −25,
  −10, +10, +25, +50 cent. Nilai nyata dibaca dari tuner acuan lalu dicatat, jangan
  mengandalkan angka target.
- Ulangi tiap kondisi beberapa kali.
- Variasikan gitar, ruangan, jarak mikrofon, dan noise (sepi dan berisik).

Contoh: 6 senar × 7 kondisi × 3 pengulangan = 126 klip per gitar per lingkungan.
Jumlah akhir ditentukan lewat percobaan, ratusan klip cukup.

**Aturan rekaman:**

- Satu senar kosong per klip, durasi 3 sampai 5 detik.
- Jangan sampai senar lain ikut berbunyi (redam yang lain).
- Format WAV mono. Kode di bawah memuat dengan sampling rate 16 kHz.
- Satu klip, satu baris di berkas manifest.

**Kolom manifest (`manifest_stem.csv`):**

```csv
file,senar,f_target_hz,selisih_cent_acuan,alat_acuan,gitar,ruangan,kondisi_noise,jarak_mikrofon_cm,tanggal
rekaman/gitarA_E2_m25_01.wav,E2,82.41,-25,tuner_klip_xx,gitarA,kamar,sepi,20,2026-11-22
```

Isi `selisih_cent_acuan` dari pembacaan tuner pada saat merekam.

## 6. Kode

### 6.1 Pemeriksa stem

```python
import numpy as np, librosa

SR = 16000
STRINGS = {"E2": 82.41, "A2": 110.00, "D3": 146.83,
           "G3": 196.00, "B3": 246.94, "E4": 329.63}

def cent(f, ref):
    return 1200 * np.log2(f / ref)

def cek_stem(y, senar, sr=SR, tol=5.0, abaikan_awal=0.3):
    """y: audio satu senar kosong. senar: kunci STRINGS.
    tol: toleransi (cent), hanya titik awal.
    abaikan_awal: detik awal yang dilewati karena pitch belum stabil (sesuaikan)."""
    target = STRINGS[senar]
    y = y[int(abaikan_awal * sr):]
    f0, voiced, _ = librosa.pyin(y, fmin=target * 0.7, fmax=target * 1.4, sr=sr)
    if not np.any(voiced):
        return None                                  # tidak ada nada terdeteksi
    c = cent(np.nanmedian(f0[voiced]), target)
    if c < -tol:
        pesan = "terlalu rendah, kencangkan"
    elif c > tol:
        pesan = "terlalu tinggi, kendurkan"
    else:
        pesan = "sudah pas"
    return round(float(c), 1), pesan
```

Batas `fmin` dan `fmax` dipersempit di sekitar target agar tidak salah oktaf
(terutama senar E rendah).

### 6.2 Uji dengan nada sintetis

```python
def nada(f, dur=3.0, sr=SR):
    t = np.arange(int(sr * dur)) / sr
    y = sum(a * np.sin(2 * np.pi * f * k * t)
            for k, a in enumerate([1, .5, .3, .2], start=1))   # ada harmonik
    return (y * np.exp(-1.5 * t)).astype(np.float32)           # peluruhan seperti petikan

def uji_sintetis(offsets=(-50, -25, -10, 0, 10, 25, 50)):
    for senar, f0 in STRINGS.items():
        for off in offsets:
            hasil = cek_stem(nada(f0 * 2 ** (off / 1200)), senar)
            print(senar, off, hasil)     # bandingkan cent terukur dengan 'off'
```

Harapan: pada offset negatif, pesan "kencangkan". Pada offset positif, "kendurkan".
Pada offset 0, "sudah pas".

### 6.3 Evaluasi rekaman sendiri (kerangka)

```python
import pandas as pd

df = pd.read_csv("manifest_stem.csv")
tol = 5.0
label = lambda c: "rendah" if c < -tol else "tinggi" if c > tol else "pas"

baris = []
for r in df.itertuples():
    y, _ = librosa.load(r.file, sr=SR)
    hasil = cek_stem(y, r.senar, tol=tol)
    if hasil is None:
        continue
    c_ukur = hasil[0]
    baris.append((r.senar, r.kondisi_noise, r.selisih_cent_acuan, c_ukur,
                  abs(c_ukur - r.selisih_cent_acuan),
                  label(r.selisih_cent_acuan) == label(c_ukur)))

hasil_df = pd.DataFrame(baris, columns=["senar", "noise", "acuan", "ukur", "galat", "arah_benar"])
print(hasil_df.groupby("senar")[["galat", "arah_benar"]].mean())
```

Kode ini kerangka dan perlu disesuaikan pada struktur folder dan nama kolom.

## 7. Metrik evaluasi

- **Galat rata-rata dalam cent** (selisih mutlak antara cent terukur dan cent acuan)
  per senar dan per kondisi noise.
- **Ketepatan arah**: persentase klip di mana kategori (rendah, tinggi, pas) sama
  dengan kategori dari tuner acuan. Sertakan confusion matrix.
- Perhatikan khusus **senar E rendah** (82 Hz), paling rawan salah.
- Laporkan juga jumlah klip yang gagal terdeteksi (`None`).

## 8. Output yang diserahkan

- Skrip pemeriksa stem dan skrip evaluasi
- Folder rekaman uji dan `manifest_stem.csv`
- Tabel hasil (galat dan ketepatan arah) beserta contoh kasus gagal
- Catatan alat acuan yang dipakai, toleransi yang dipilih, dan alasannya

## 9. Kriteria selesai

- Pada nada sintetis, arah arahan benar untuk semua senar dan semua offset yang diuji.
- Pada rekaman sendiri, galat dan ketepatan arah dilaporkan jujur, termasuk kasus gagal.
- Fitur berjalan lokal dan memberi arahan secara berurutan untuk enam senar.

## 10. Batasan dan risiko

- pYIN hanya untuk **satu nada**. Memetik banyak senar sekaligus tidak didukung.
- Awal petikan sering masih bergeser pitch-nya, jadi bagian awal dilewati.
  Panjang pastinya ditentukan lewat percobaan.
- Noise ruangan menurunkan akurasi. Uji juga pada rekaman berisik.
- Senar yang sangat meleset dari target bisa membuat pemilihan senar otomatis salah.
  Pada versi awal, pengguna diminta memilih senar yang sedang distem.
- Acuan pitch diasumsikan A4 = 440 Hz.
- Kebenaran rekaman sendiri hanya sebagus tuner acuan.

## 11. Rujukan dan sitasi

- CREPE: A Convolutional Representation for Pitch Estimation (Kim dkk., 2018),
  https://arxiv.org/abs/1802.06182. Opsional sebagai pembanding, tidak wajib.
- Comparing Conventional Pitch Detection Algorithms with a Neural Network Approach
  (Kroon, 2022), https://arxiv.org/abs/2206.14357. Membandingkan pYIN, YAAPT, dan CREPE.
- GuitarSet: Xi, Bittner, Pauwels, Ye, Bello, "GuitarSet: A Dataset for Guitar
  Transcription", ISMIR 2018.
- IDMT-SMT-Guitar: Kehling, Abeßer, Dittmar, Schuller, DAFx 2014.

Sitasi dataset sesuai lisensi dan format yang tertera di halaman masing-masing,
dan catat kapan diakses.
