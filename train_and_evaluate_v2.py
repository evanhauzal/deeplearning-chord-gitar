"""Pelatihan V2: python train_and_evaluate_v2.py (CUDA AMP, 30 epoch)."""

import argparse
import json
import random
import time

import numpy as np
import torch
from sklearn.metrics import classification_report
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from multimodal_dataset import (
    REPORT_DIR, REPORT_DIR_V2, SEED, CachedMultimodalChordDataset,
    MultimodalChordDataset, load_metadata, prepare_batch_v2, preload_v2, save_label_map,
)
from multimodal_model import MultimodalChordModelV2
from train_and_evaluate import (
    calculate_metrics, category_rows, plot_confusion, plot_history, write_csv,
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def run_epoch(model, loader, device, criterion, category_map, labels, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, targets, predictions, top3 = 0., [], [], []
    for mel, chroma, image, target in loader:
        mel, chroma, image = prepare_batch_v2(mel, chroma, image, device, training)
        target = target.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(mel, chroma, image)
                loss = criterion(logits, target)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        total_loss += loss.detach().item() * len(target)
        targets.extend(target.cpu().tolist())
        predictions.extend(logits.argmax(1).cpu().tolist())
        top3.extend(logits.topk(3, dim=1).indices.cpu().tolist())
    result = calculate_metrics(targets, predictions, top3, len(labels), category_map, labels)
    result["loss"] = total_loss / len(targets)
    return result, targets, predictions


def make_loaders(datasets, batch_size, device):
    sampler = WeightedRandomSampler(
        torch.ones(len(datasets["train"]), dtype=torch.double),
        len(datasets["train"]), replacement=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    def loader(split, sampler=None):
        return DataLoader(datasets[split], batch_size=batch_size, sampler=sampler,
                          shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    return sampler, loader("train", sampler), loader("val"), loader("test")


def model_and_optimizer(device, num_classes, epochs):
    model = MultimodalChordModelV2(num_classes, pretrained_image=True).to(device)
    model.image_branch.backbone = model.image_branch.backbone.to(memory_format=torch.channels_last)
    backbone = [p for p in model.image_branch.backbone.parameters() if p.requires_grad]
    other = [p for name, p in model.named_parameters()
             if p.requires_grad and not name.startswith("image_branch.backbone.")]
    groups = [{"params": backbone, "lr": 8e-5}, {"params": other, "lr": 4e-4}]
    try:
        optimizer = torch.optim.AdamW(groups, weight_decay=3e-2, fused=device.type == "cuda")
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(groups, weight_decay=3e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    return model, optimizer, scheduler, scaler


def train(datasets, batch_size, epochs, device, labels, category_map):
    seed_everything(SEED)
    sampler, train_loader, val_loader, test_loader = make_loaders(datasets, batch_size, device)
    model, optimizer, scheduler, scaler = model_and_optimizer(device, len(labels), epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    history, best_score = [], -1.0
    checkpoint_path = REPORT_DIR_V2 / "best_multimodal_chord_model_v2.pt"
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
        elapsed = time.perf_counter() - start
        score = 0.6 * val_metrics["macro_f1"] + 0.4 * val_metrics["top1_accuracy"]
        history.append({"epoch": epoch + 1, "seconds": elapsed,
                        **{f"train_{k}": v for k, v in train_metrics.items()},
                        **{f"val_{k}": v for k, v in val_metrics.items()}})
        print(f"Epoch {epoch+1:02d}/{epochs} {elapsed:.1f}s | train acc={train_metrics['top1_accuracy']:.4f} "
              f"| val acc={val_metrics['top1_accuracy']:.4f}, macro F1={val_metrics['macro_f1']:.4f} "
              f"| score={score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            torch.save({"model_state_dict": model.state_dict(), "label_map": datasets["train"].label_map,
                        "category_map": category_map, "epoch": epoch + 1,
                        "validation_score": score, "validation_macro_f1": val_metrics["macro_f1"],
                        "validation_accuracy": val_metrics["top1_accuracy"], "version": 2}, checkpoint_path)
    write_csv(REPORT_DIR_V2 / "training_history.csv", history, list(history[0]))
    plot_history(history, REPORT_DIR_V2 / "training_curves.png")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, targets, predictions = run_epoch(model, test_loader, device, criterion, category_map, labels)
    return history, checkpoint, test_metrics, targets, predictions


def compare(v2_metrics, v2_seconds):
    path = REPORT_DIR / "evaluation_test.json"
    if not path.is_file():
        print("Laporan V1 tidak ditemukan; tabel perbandingan tidak tersedia.", flush=True)
        return
    v1 = json.loads(path.read_text(encoding="utf-8"))["test"]
    v1_history = REPORT_DIR / "training_history.csv"
    v1_seconds = None
    if v1_history.is_file():
        import csv
        with v1_history.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if rows and "seconds" in rows[0]:
            v1_seconds = sum(float(row["seconds"]) for row in rows)
    print("\nPerbandingan test (split yang sama):")
    print(f"{'Metrik':<25} {'V1':>14} {'V2':>14}")
    for title, key in (("Top-1 Accuracy", "top1_accuracy"), ("Top-3 Accuracy", "top3_accuracy"),
                       ("Macro F1", "macro_f1"), ("5-Category Accuracy", "category_accuracy")):
        print(f"{title:<25} {v1[key]:>14.4f} {v2_metrics[key]:>14.4f}")
    print(f"{'Total waktu training (s)':<25} "
          f"{(f'{v1_seconds:.1f}' if v1_seconds is not None else 'tidak tercatat'):>14} {v2_seconds:>14.1f}")
    if v1_seconds is None:
        print("Durasi V1 tidak tercatat di training_history.csv; tidak dihitung ulang dari perkiraan.")


def main():
    parser = argparse.ArgumentParser(description="Latih model chord multimodal V2")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs dan --batch-size harus positif")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(SEED)
    print(f"Device: {device}; GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'tidak tersedia'}", flush=True)
    audio_rows, image_rows, label_map, category_map = load_metadata()
    labels = list(label_map)
    base = {split: MultimodalChordDataset(split, audio_rows, image_rows, label_map)
            for split in ("train", "val", "test")}
    if len(base["test"]) != 208:
        raise ValueError(f"Split test berubah: {len(base['test'])} pasangan, seharusnya 208")
    REPORT_DIR_V2.mkdir(parents=True, exist_ok=True)
    audio_cache, image_cache = preload_v2(base)
    datasets = {split: CachedMultimodalChordDataset(split, audio_rows, image_rows, label_map,
                                                    audio_cache, image_cache)
                for split in base}
    coverage = {split: data.coverage for split, data in datasets.items()}
    (REPORT_DIR_V2 / "pairing_coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    save_label_map(label_map, REPORT_DIR_V2)
    batch_size = args.batch_size
    while True:
        try:
            history, checkpoint, metrics, targets, predictions = train(
                datasets, batch_size, args.epochs, device, labels, category_map)
            break
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda" or batch_size <= 32:
                raise
            print("CUDA OOM: mengulang training dari awal dengan batch_size=32", flush=True)
            batch_size = 32
            torch.cuda.empty_cache()
    report = classification_report(targets, predictions, labels=list(range(len(labels))),
                                   target_names=labels, output_dict=True, zero_division=0)
    write_csv(REPORT_DIR_V2 / "classification_report_test.csv", [
        {"chord_label_aligned": label, "precision": report[label]["precision"],
         "recall": report[label]["recall"], "f1_score": report[label]["f1-score"],
         "support": report[label]["support"]} for label in labels
    ], ["chord_label_aligned", "precision", "recall", "f1_score", "support"])
    categories = category_rows(targets, predictions, labels, category_map)
    write_csv(REPORT_DIR_V2 / "category_accuracy_test.csv", categories,
              ["kategori_5", "accuracy", "correct", "support"])
    plot_confusion(targets, predictions, labels, REPORT_DIR_V2 / "confusion_matrix_test.png")
    total_seconds = sum(row["seconds"] for row in history)
    summary = {"best_epoch": checkpoint["epoch"], "best_validation_score": checkpoint["validation_score"],
               "test": metrics, "evaluated_pairs": len(datasets["test"]), "category_breakdown": categories,
               "coverage": coverage, "batch_size": batch_size, "training_seconds": total_seconds}
    (REPORT_DIR_V2 / "evaluation_test.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    compare(metrics, total_seconds)
    print(f"Hasil V2: {REPORT_DIR_V2}", flush=True)


if __name__ == "__main__":
    main()
