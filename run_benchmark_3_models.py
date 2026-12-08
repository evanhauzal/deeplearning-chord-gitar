"""Benchmark 3 arsitektur: python run_benchmark_3_models.py (30 epoch, CUDA)."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import classification_report
from torch import nn

from benchmark_models import MODEL_SPECS
from multimodal_dataset import (
    REPORT_DIR_V2, ROOT, SEED, CachedMultimodalChordDataset, MultimodalChordDataset,
    load_metadata, prepare_batch_v2, preload_v2, save_label_map,
)
from train_and_evaluate import plot_confusion, write_csv
from train_and_evaluate_v2 import make_loaders, run_epoch, seed_everything


OUTPUT_DIR = ROOT / "BENCHMARK_3_MODELS"
FIELDS = ("Model Name", "Literature Reference", "Total Params (M)", "Training Time (s)",
          "Inference Latency (ms/sample)", "Test Top-1 Acc (%)", "Test Top-3 Acc (%)",
          "Test Macro F1", "5-Category Acc (%)")


def verify_audio_cache(base):
    """Gunakan cache V2 apa adanya; jangan pernah menimpa cache/hasil V2."""
    path = REPORT_DIR_V2 / "audio_features_cache.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Cache audio V2 wajib tersedia: {path}")
    paths = sorted({str(p) for data in base.values() for values in data.audio.values() for p in values})
    signature = [(p, Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in paths]
    fingerprint = hashlib.sha256(json.dumps(signature).encode("utf-8")).hexdigest()
    cache = torch.load(path, map_location="cpu", weights_only=True)
    if cache.get("version") != 2 or cache.get("fingerprint") != fingerprint:
        raise ValueError("Cache V2 tidak sesuai dengan dataset; benchmark dihentikan tanpa mengubahnya.")
    del cache
    print(f"Cache audio V2 terverifikasi ({len(paths)} klip): {path}", flush=True)


def build_model(factory, device):
    model = factory(num_classes=39, pretrained_image=True).to(device)
    model.image_branch.backbone.to(memory_format=torch.channels_last)
    return model


def optimizer_for(model, device, epochs):
    backbone = [p for p in model.image_branch.backbone.parameters() if p.requires_grad]
    other = [p for name, p in model.named_parameters()
             if p.requires_grad and not name.startswith("image_branch.backbone.")]
    groups = [{"params": backbone, "lr": 8e-5}, {"params": other, "lr": 4e-4}]
    try:
        optimizer = torch.optim.AdamW(groups, weight_decay=3e-2, fused=device.type == "cuda")
    except (RuntimeError, TypeError):
        optimizer = torch.optim.AdamW(groups, weight_decay=3e-2)
    return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)


def fits_batch(factory, size, device):
    """Satu langkah train sungguhan: pilih satu batch yang sama untuk semua model."""
    model = optimizer = mel = chroma = image = target = None
    try:
        seed_everything(SEED)
        model = build_model(factory, device)
        model.train()
        optimizer, _ = optimizer_for(model, device, 30)
        mel = torch.zeros(size, 1, 128, 44, dtype=torch.float16)
        chroma = torch.zeros(size, 12, 44, dtype=torch.float16)
        image = torch.zeros(size, 3, 224, 224, dtype=torch.uint8)
        mel, chroma, image = prepare_batch_v2(mel, chroma, image, device, training=True)
        target = torch.zeros(size, dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            loss = nn.functional.cross_entropy(model(mel, chroma, image), target)
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return True
    except torch.cuda.OutOfMemoryError:
        print(f"OOM preflight {factory.__name__} batch={size}", flush=True)
        return False
    finally:
        del model, optimizer, mel, chroma, image, target
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def choose_batch_size(device, requested):
    sizes = [requested]
    if requested > 32:
        sizes.append(32)
    if requested > 16:
        sizes.append(16)
    for size in dict.fromkeys(sizes):
        print(f"Preflight batch={size} untuk ketiga model...", flush=True)
        if all(fits_batch(factory, size, device) for _, factory, _, _ in MODEL_SPECS):
            print(f"Batch size bersama: {size}", flush=True)
            return size
    raise RuntimeError("Tidak ada batch size bersama yang muat di GPU; benchmark dibatalkan.")


def measure_latency(model, sample, device, warmups=10, repeats=50):
    """Latency forward batch=1, tanpa decoding/transfer, pada device & AMP yang sama."""
    mel, chroma, image, _ = sample
    inputs = prepare_batch_v2(mel.unsqueeze(0), chroma.unsqueeze(0), image.unsqueeze(0), device)
    model.eval()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16,
                                                     enabled=device.type == "cuda"):
        for _ in range(warmups):
            model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            model(*inputs)
            if device.type == "cuda":
                torch.cuda.synchronize()
        if device.type != "cuda":
            pass
    return (time.perf_counter() - start) * 1000 / repeats


def train_one(spec, datasets, labels, category_map, device, batch_size, epochs):
    name, factory, checkpoint_name, reference = spec
    seed_everything(SEED)
    sampler, train_loader, val_loader, test_loader = make_loaders(datasets, batch_size, device)
    model = build_model(factory, device)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    optimizer, scheduler = optimizer_for(model, device, epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    history, best_score = [], -1.0
    path = OUTPUT_DIR / checkpoint_name
    print(f"\n{name}: {params:.3f}M params", flush=True)
    for epoch in range(epochs):
        start = time.perf_counter()
        datasets["train"].set_epoch(epoch)
        counts = datasets["train"].class_counts()
        sampler.weights = torch.tensor([counts[label] ** -0.35 for _, _, label in datasets["train"].pairs],
                                       dtype=torch.double)
        train_metrics, _, _ = run_epoch(model, train_loader, device, criterion, category_map,
                                         labels, optimizer, scaler)
        val_metrics, _, _ = run_epoch(model, val_loader, device, criterion, category_map, labels)
        scheduler.step()
        seconds = time.perf_counter() - start
        score = 0.6 * val_metrics["macro_f1"] + 0.4 * val_metrics["top1_accuracy"]
        history.append({"epoch": epoch + 1, "seconds": seconds,
                        **{f"train_{key}": value for key, value in train_metrics.items()},
                        **{f"val_{key}": value for key, value in val_metrics.items()}})
        print(f"{name} epoch {epoch+1:02d}/{epochs} {seconds:.1f}s "
              f"val_acc={val_metrics['top1_accuracy']:.4f} "
              f"val_f1={val_metrics['macro_f1']:.4f} score={score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            torch.save({"model_state_dict": model.state_dict(), "label_map": datasets["train"].label_map,
                        "epoch": epoch + 1, "validation_score": score, "model_name": name,
                        "batch_size": batch_size, "seed": SEED}, path)
    write_csv(OUTPUT_DIR / f"{name}_history.csv", history, list(history[0]))
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics, targets, predictions = run_epoch(model, test_loader, device, criterion, category_map, labels)
    if len(targets) != 208:
        raise RuntimeError(f"Jumlah test berubah: {len(targets)}")
    latency = measure_latency(model, datasets["test"][0], device)
    summary = {"model": name, "best_epoch": checkpoint["epoch"], "best_validation_score": best_score,
               "test": metrics, "training_seconds": sum(row["seconds"] for row in history),
               "latency_ms_forward_batch1": latency, "parameters_millions": params, "batch_size": batch_size}
    (OUTPUT_DIR / f"{name}_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    row = {"Model Name": name, "Literature Reference": reference,
           "Total Params (M)": round(params, 3), "Training Time (s)": round(summary["training_seconds"], 2),
           "Inference Latency (ms/sample)": round(latency, 3),
           "Test Top-1 Acc (%)": round(100 * metrics["top1_accuracy"], 2),
           "Test Top-3 Acc (%)": round(100 * metrics["top3_accuracy"], 2),
           "Test Macro F1": round(metrics["macro_f1"], 4),
           "5-Category Acc (%)": round(100 * metrics["category_accuracy"], 2)}
    del model, optimizer, scheduler, scaler, checkpoint
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row, best_score, targets, predictions


def chart(rows):
    metrics = (("Test Top-1 Acc (%)", "Top-1"), ("Test Top-3 Acc (%)", "Top-3"),
               ("Test Macro F1", "Macro F1"), ("5-Category Acc (%)", "5-Category"))
    fig, ax = plt.subplots(figsize=(14, 7))
    positions = list(range(3))
    for index, (column, label) in enumerate(metrics):
        values = [float(row[column]) * (100 if column == "Test Macro F1" else 1) for row in rows]
        offset = (index - 1.5) * 0.2
        bars = ax.bar([x + offset for x in positions], values, width=0.19, label=label)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set(xticks=positions, xticklabels=["MobileNetV3 + AudioCNN", "ResNet18 symmetric",
                                           "EfficientNet-B0 + Gated"],
           ylabel="Skor (%)", ylim=(0, 110), title="Benchmark 3 Model Multimodal — Test 208 Pasangan")
    ax.legend(ncol=4, loc="upper center")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_comparison_chart.png", dpi=300)
    plt.close(fig)


def write_comparison(rows, winner, device, batch_size, epochs):
    write_csv(OUTPUT_DIR / "benchmark_comparison.csv", rows, FIELDS)
    header = "| " + " | ".join(FIELDS) + " |"
    separator = "| " + " | ".join("---" for _ in FIELDS) + " |"
    lines = ["# Benchmark 3 arsitektur chord multimodal", "", header, separator]
    lines += ["| " + " | ".join(str(row[key]) for key in FIELDS) + " |" for row in rows]
    lines += ["", f"**Pemenang (validasi, bukan test): {winner}.**", "",
              f"Protokol: seed {SEED}; {epochs} epoch; batch {batch_size} untuk semua model; "
              f"device {device}; fitur audio cache V2, gambar uint8 RAM, augmentasi/AMP/sampler identik V2; "
              "AdamW differential LR 8e-5 backbone gambar dan 4e-4 lainnya; weight decay 0.03; "
              "CosineAnnealingLR; skor validasi 0.6 macro F1 + 0.4 top-1 accuracy. "
              "Test 208 pasangan identik V2, hanya dinilai setelah seleksi checkpoint. "
              "Waktu training menjumlah durasi epoch (train + val), tidak termasuk preload dan preflight. "
              "Latency: forward batch=1 tanpa ekstraksi/transfer, 10 warmup + 50 pengulangan "
              "dengan sinkronisasi CUDA; angka pada perangkat lokal, bukan waktu inferensi end-to-end. "
              "Referensi menjelaskan backbone/gated fusion, bukan klaim bahwa paper tersebut meneliti chord gitar.", ""]
    (OUTPUT_DIR / "benchmark_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + header + "\n" + separator, flush=True)
    for row in rows:
        print("| " + " | ".join(str(row[key]) for key in FIELDS) + " |", flush=True)
    print(f"Pemenang berdasarkan validation score: {winner}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Benchmark tiga arsitektur multimodal 39 kelas")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs dan batch-size harus positif")
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}", flush=True)
    audio_rows, image_rows, label_map, category_map = load_metadata()
    base = {split: MultimodalChordDataset(split, audio_rows, image_rows, label_map)
            for split in ("train", "val", "test")}
    if len(label_map) != 39 or len(base["test"]) != 208:
        raise ValueError("Split/label berubah: benchmark memerlukan 39 kelas dan 208 pasangan test")
    verify_audio_cache(base)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audio_cache, image_cache = preload_v2(base, REPORT_DIR_V2)
    datasets = {split: CachedMultimodalChordDataset(split, audio_rows, image_rows, label_map,
                                                    audio_cache, image_cache) for split in base}
    save_label_map(label_map, OUTPUT_DIR)
    batch_size = choose_batch_size(device, args.batch_size)
    rows, winner, winning_score = [], None, -1.0
    labels = list(label_map)
    for spec in MODEL_SPECS:
        row, score, targets, predictions = train_one(spec, datasets, labels, category_map,
                                                      device, batch_size, args.epochs)
        rows.append(row)
        if score > winning_score:
            winner, winning_score = spec[0], score
            report = classification_report(targets, predictions, labels=list(range(len(labels))),
                                           target_names=labels, output_dict=True, zero_division=0)
            write_csv(OUTPUT_DIR / "classification_report_best.csv", [
                {"chord_label_aligned": label, "precision": report[label]["precision"],
                 "recall": report[label]["recall"], "f1_score": report[label]["f1-score"],
                 "support": report[label]["support"]} for label in labels
            ], ["chord_label_aligned", "precision", "recall", "f1_score", "support"])
            plot_confusion(targets, predictions, labels, OUTPUT_DIR / "confusion_matrix_best.png")
        # Hasil parsial tersedia jika proses selanjutnya gagal; tabel akhir setelah semua sukses.
    chart(rows)
    write_comparison(rows, winner, device, batch_size, args.epochs)
    print(f"Artefak: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
