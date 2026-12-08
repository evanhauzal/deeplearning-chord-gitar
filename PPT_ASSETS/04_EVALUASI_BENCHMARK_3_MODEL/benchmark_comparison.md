# Benchmark 3 arsitektur chord multimodal

| Model Name | Literature Reference | Total Params (M) | Training Time (s) | Inference Latency (ms/sample) | Test Top-1 Acc (%) | Test Top-3 Acc (%) | Test Macro F1 | 5-Category Acc (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MobileNetV3_AudioCNN | Howard et al. (2019), Searching for MobileNetV3 | 1.734 | 68.01 | 11.348 | 86.54 | 95.19 | 0.4965 | 87.98 |
| ResNet18_Symmetric_Multimodal | He et al. (2016), Deep Residual Learning for Image Recognition | 22.815 | 138.43 | 7.05 | 69.23 | 81.25 | 0.3112 | 79.81 |
| EfficientNetB0_GatedAttention_Multimodal | Tan & Le (2019), EfficientNet; Arevalo et al. (2017), Gated Multimodal Units | 5.126 | 163.8 | 15.212 | 69.23 | 85.58 | 0.2998 | 79.81 |

**Pemenang (validasi, bukan test): MobileNetV3_AudioCNN.**

Protokol: seed 42; 30 epoch; batch 64 untuk semua model; device cuda; fitur audio cache V2, gambar uint8 RAM, augmentasi/AMP/sampler identik V2; AdamW differential LR 8e-5 backbone gambar dan 4e-4 lainnya; weight decay 0.03; CosineAnnealingLR; skor validasi 0.6 macro F1 + 0.4 top-1 accuracy. Test 208 pasangan identik V2, hanya dinilai setelah seleksi checkpoint. Waktu training menjumlah durasi epoch (train + val), tidak termasuk preload dan preflight. Latency: forward batch=1 tanpa ekstraksi/transfer, 10 warmup + 50 pengulangan dengan sinkronisasi CUDA; angka pada perangkat lokal, bukan waktu inferensi end-to-end. Referensi menjelaskan backbone/gated fusion, bukan klaim bahwa paper tersebut meneliti chord gitar.
