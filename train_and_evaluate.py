"""Jalankan: python train_and_evaluate.py (35 epoch, CUDA AMP jika tersedia)."""

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

from multimodal_dataset import REPORT_DIR, SEED, MultimodalChordDataset, load_metadata, save_label_map
from multimodal_model import MultimodalChordModel


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def loader(dataset, batch_size, shuffle, device, seed):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      pin_memory=device.type == "cuda", generator=generator)


def calculate_metrics(targets, predictions, top3, num_classes, category_map, labels):
    ids = list(range(num_classes))
    true_categories = [category_map[labels[i]] for i in targets]
    predicted_categories = [category_map[labels[i]] for i in predictions]
    return {
        "top1_accuracy": float(accuracy_score(targets, predictions)),
        "top3_accuracy": float(np.mean([t in row for t, row in zip(targets, top3)])),
        "macro_f1": float(f1_score(targets, predictions, labels=ids, average="macro", zero_division=0)),
        "category_accuracy": float(accuracy_score(true_categories, predicted_categories)),
        "samples": len(targets),
    }


def run_epoch(model, data_loader, device, criterion, category_map, labels, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, targets, predictions, top3 = 0.0, [], [], []
    for audio, image, target in data_loader:
        audio = audio.to(device, non_blocking=True)
        image = image.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(audio, image)
                loss = criterion(logits, target)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        total_loss += loss.item() * target.size(0)
        targets.extend(target.cpu().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        top3.extend(logits.topk(3, dim=1).indices.cpu().tolist())
    result = calculate_metrics(targets, predictions, top3, len(labels), category_map, labels)
    result["loss"] = total_loss / len(data_loader.dataset)
    return result, targets, predictions


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_history(history, destination):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    epochs = [row["epoch"] for row in history]
    for split in ("train", "val"):
        axes[0].plot(epochs, [row[f"{split}_loss"] for row in history], label=split)
        axes[1].plot(epochs, [row[f"{split}_top1_accuracy"] for row in history], label=f"{split} top-1")
        axes[1].plot(epochs, [row[f"{split}_macro_f1"] for row in history], linestyle="--", label=f"{split} macro F1")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross Entropy")
    axes[1].set(title="Akurasi dan Macro F1", xlabel="Epoch", ylabel="Skor", ylim=(0, 1))
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def plot_confusion(targets, predictions, labels, destination):
    matrix = confusion_matrix(targets, predictions, labels=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(21, 19))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)),
           xticklabels=labels, yticklabels=labels, xlabel="Prediksi", ylabel="Aktual",
           title="Confusion Matrix — Test (39 kelas)")
    plt.setp(ax.get_xticklabels(), rotation=90, ha="center", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def category_rows(targets, predictions, labels, category_map):
    """Akurasi bersyarat per kategori + support (kategori berprediksi benar)."""
    rows = []
    for category in ("major", "minor", "sus", "#", "7"):
        indices = [i for i, target in enumerate(targets) if category_map[labels[target]] == category]
        correct = sum(category_map[labels[predictions[i]]] == category for i in indices)
        rows.append({"kategori_5": category, "accuracy": correct / len(indices) if indices else 0.0,
                     "correct": correct, "support": len(indices)})
    return rows


def main():
    parser = argparse.ArgumentParser(description="Latih dan evaluasi chord multimodal 39 kelas")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs dan --batch-size harus positif")
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'tidak tersedia (CPU)'}", flush=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    audio_rows, image_rows, label_map, category_map = load_metadata()
    save_label_map(label_map)
    labels = list(label_map)  # urutan indeks dari JSON (alfabetis)
    datasets = {split: MultimodalChordDataset(split, audio_rows, image_rows, label_map)
                for split in ("train", "val", "test")}
    coverage = {split: data.coverage for split, data in datasets.items()}
    (REPORT_DIR / "pairing_coverage.json").write_text(
        json.dumps(coverage, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for split, data in datasets.items():
        print(f"{split}: audio={data.coverage['audio_total']}, gambar={data.coverage['gambar_total']}, "
              f"pasangan={len(data)}", flush=True)
        if data.coverage["audio_tidak_dapat_dipasangkan"] or data.coverage["gambar_tidak_dapat_dipasangkan"]:
            print(f"PERINGATAN: {split} memiliki kelas tanpa modalitas pasangannya. "
                  f"Sampel tersebut tidak bisa dievaluasi secara multimodal. "
                  f"Rincian: {REPORT_DIR / 'pairing_coverage.json'}", flush=True)

    train_loader = loader(datasets["train"], args.batch_size, True, device, SEED)
    val_loader = loader(datasets["val"], args.batch_size, False, device, SEED)
    test_loader = loader(datasets["test"], args.batch_size, False, device, SEED)
    # Frekuensi efektif = jumlah pasangan tiap kelas (kelas dengan lebih banyak audio
    # mengulang gambar). Akar invers + clipping menghindari bobot yang terlalu ekstrem.
    counts = datasets["train"].class_counts()
    frequencies = np.array([counts[i] for i in range(len(labels))], dtype=np.float32)
    weights = np.clip(np.sqrt(frequencies.mean() / frequencies), 0.5, 3.0)
    weights /= weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device), label_smoothing=0.05)
    try:
        model = MultimodalChordModel(num_classes=len(labels), pretrained_image=True).to(device)
    except Exception as exc:
        raise RuntimeError("Gagal memuat bobot ImageNet MobileNetV3-Small. Pastikan internet tersedia "
                           "untuk unduhan pertama atau bobot sudah ada di cache torchvision.") from exc
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    checkpoint_path = REPORT_DIR / "best_multimodal_chord_model.pt"
    history, best_f1 = [], -1.0

    for epoch in range(args.epochs):
        datasets["train"].set_epoch(epoch)
        train_metrics, _, _ = run_epoch(model, train_loader, device, criterion, category_map,
                                         labels, optimizer, scaler)
        val_metrics, _, _ = run_epoch(model, val_loader, device, criterion, category_map, labels)
        scheduler.step()
        history.append({"epoch": epoch + 1,
                        **{f"train_{key}": value for key, value in train_metrics.items()},
                        **{f"val_{key}": value for key, value in val_metrics.items()}})
        print(f"Epoch {epoch + 1:02d}/{args.epochs}: train loss={train_metrics['loss']:.4f}, "
              f"acc={train_metrics['top1_accuracy']:.4f} | val loss={val_metrics['loss']:.4f}, "
              f"acc={val_metrics['top1_accuracy']:.4f}, macro F1={val_metrics['macro_f1']:.4f}", flush=True)
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            torch.save({"model_state_dict": model.state_dict(), "label_map": label_map,
                        "category_map": category_map, "epoch": epoch + 1,
                        "validation_macro_f1": best_f1}, checkpoint_path)

    write_csv(REPORT_DIR / "training_history.csv", history, list(history[0]))
    plot_history(history, REPORT_DIR / "training_curves.png")
    # weights_only=True mencegah eksekusi pickle arbitrer pada checkpoint tidak terpercaya.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, targets, predictions = run_epoch(model, test_loader, device, criterion,
                                                   category_map, labels)
    report = classification_report(targets, predictions, labels=list(range(len(labels))),
                                   target_names=labels, output_dict=True, zero_division=0)
    write_csv(REPORT_DIR / "classification_report_test.csv", [
        {"chord_label_aligned": label, "precision": report[label]["precision"],
         "recall": report[label]["recall"], "f1_score": report[label]["f1-score"],
         "support": report[label]["support"]} for label in labels
    ], ["chord_label_aligned", "precision", "recall", "f1_score", "support"])
    categories = category_rows(targets, predictions, labels, category_map)
    write_csv(REPORT_DIR / "category_accuracy_test.csv", categories,
              ["kategori_5", "accuracy", "correct", "support"])
    plot_confusion(targets, predictions, labels, REPORT_DIR / "confusion_matrix_test.png")
    summary = {"best_epoch": checkpoint["epoch"], "best_validation_macro_f1": best_f1,
               "test": test_metrics, "evaluated_pairs": len(datasets["test"]),
               "category_breakdown": categories, "coverage": coverage}
    (REPORT_DIR / "evaluation_test.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nTEST (39 kelas):", json.dumps(test_metrics, indent=2), flush=True)
    print(f"Laporan tersimpan di {REPORT_DIR}", flush=True)


if __name__ == "__main__":
    main()
