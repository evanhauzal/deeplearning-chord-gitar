# Skrip penelitian dan pemeliharaan

Jalankan dari **root `PROJECT/`**, bukan dengan `python ml_research/nama.py`, agar impor modul aplikasi dan path dataset tetap benar. Contoh:

```powershell
python -m ml_research.process_audio_stage1 --help
python -m ml_research.merge_all_datasets --help
python -m ml_research.augment_audio_offline --help
python -m ml_research.normalize_labels_stage2d --help
python -m ml_research.generate_ppt_assets
python -m ml_research.inspect_39_classes
```

Skrip lain: `repair_image_sus_categories.py` dan `verify_audio_stage1.py` juga dijalankan dengan `python -m ml_research.<nama>`. **Jangan menjalankan opsi yang memodifikasi dataset** (misalnya `--apply`) tanpa meninjau hasil audit dan cadangan data. Semua path data dan laporan tetap relatif terhadap root `PROJECT/`.
