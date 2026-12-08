"""Latih ulang MobileNetV3_AudioCNN dengan manifest audio teraugmentasi offline.

Jalankan setelah python -m ml_research.augment_audio_offline:
    python train_mobilenetv3_augmented.py
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from pathlib import Path

import torch
from sklearn.metrics import classification_report
from torch import nn

from ml_research.augment_audio_offline import DEFAULT_OUTPUT_MANIFEST, verify_recording_group_isolation
from benchmark_models import MobileNetV3_AudioCNN
from multimodal_dataset import (
    ROOT,
    SEED,
    CachedMultimodalChordDataset,
    MultimodalChordDataset,
    load_metadata,
    preload_v2,
    save_label_map,
)
from run_benchmark_3_models import build_model, measure_latency, optimizer_for
from train_and_evaluate import category_rows, plot_confusion, plot_history, write_csv
from train_and_evaluate_v2 import make_loaders, run_epoch, seed_everything


OUTPUT_DIR = ROOT / "TRAINING_REPORTS_AUGMENTED_AUDIO"
BASELINE_BENCHMARK_JSON = ROOT / "BENCHMARK_3_MODELS" / "MobileNetV3_AudioCNN_evaluation.json"
BASELINE_V2_JSON = ROOT / "TRAINING_REPORTS_V2" / "evaluation_test.json"


def verify_manifest_isolation(manifest_path: Path) -> None:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    verify_recording_group_isolation(rows)


def print_comparison(metrics: dict, training_seconds: float, latency_ms: float) -> dict:
    comparison = {}
    for label, path in (
        ("baseline_MobileNetV3_AudioCNN", BASELINE_BENCHMARK_JSON),
        ("baseline_V2", BASELINE_V2_JSON),
    ):
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            comparison[label] = {
                "test": data["test"],
                "best_validation_score": data.get("best_validation_score"),
                "best_epoch": data.get("best_epoch"),
            }
    if "baseline_MobileNetV3_AudioCNN" in comparison:
        base = comparison["baseline_MobileNetV3_AudioCNN"]["test"]
        print("\nPerbandingan Test (208 pasangan identik):")
        print(f"{'Metrik':<25} {'Baseline':>12} {'Aug Audio':>12} {'Delta':>10}")
        for title, key in (
            ("Top-1 Accuracy", "top1_accuracy"),
            ("Top-3 Accuracy", "top3_accuracy"),
            ("Macro F1", "macro_f1"),
            ("5-Category Accuracy", "category_accuracy"),
        ):
            b_val = float(base[key])
            n_val = float(metrics[key])
            print(f"{title:<25} {b_val:>12.4f} {n_val:>12.4f} {n_val - b_val:>+10.4f}")
        print(f"{'Training time (s)':<25} {'-':>12} {training_seconds:>12.2f}")
        print(f"{'Latency (ms/sample)':<25} {'-':>12} {latency_ms:>12.3f}")
    return comparison


def train_and_evaluate(
    audio_manifest: Path,
    output_dir: Path,
    epochs: int,
    batch_size: int,
) -> dict:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Device: {device}; GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'tidak tersedia'}",
        flush=True,
    )

    verify_manifest_isolation(audio_manifest)
    audio_rows, image_rows, label_map, category_map = load_metadata(audio_csv=audio_manifest)
    labels = list(label_map)
    base = {
        split: MultimodalChordDataset(split, audio_rows, image_rows, label_map)
        for split in ("train", "val", "test")
    }
    if len(label_map) != 39 or len(base["val"]) != 202 or len(base["test"]) != 208:
        raise ValueError(
            f"Split val/test berubah: classes={len(label_map)}, "
            f"val={len(base['val'])}, test={len(base['test'])}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    audio_cache, image_cache = preload_v2(base, directory=output_dir)
    datasets = {
        split: CachedMultimodalChordDataset(
            split, audio_rows, image_rows, label_map, audio_cache, image_cache
        )
        for split in base
    }
    coverage = {split: data.coverage for split, data in datasets.items()}
    (output_dir / "pairing_coverage.json").write_text(
        json.dumps(coverage, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_label_map(label_map, output_dir)

    while True:
        try:
            seed_everything(SEED)
            sampler, train_loader, val_loader, test_loader = make_loaders(datasets, batch_size, device)
            model = build_model(MobileNetV3_AudioCNN, device)
            params_m = sum(p.numel() for p in model.parameters()) / 1e6
            optimizer, scheduler = optimizer_for(model, device, epochs)
            scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
            criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

            history, best_score = [], -1.0
            checkpoint_path = output_dir / "best_mobilenetv3_audiocnn_aug.pt"
            print(
                f"\nMobileNetV3_AudioCNN (Audio Augmented): {params_m:.3f}M params | "
                f"train_audio={coverage['train']['audio_total']}, "
                f"train_pairs/epoch={coverage['train']['jumlah_pasangan_per_epoch']}, "
                f"batch={batch_size}, epochs={epochs}",
                flush=True,
            )

            for epoch in range(epochs):
                start = time.perf_counter()
                datasets["train"].set_epoch(epoch)
                counts = datasets["train"].class_counts()
                sampler.weights = torch.tensor(
                    [counts[label] ** -0.35 for _, _, label in datasets["train"].pairs],
                    dtype=torch.double,
                )
                train_metrics, _, _ = run_epoch(
                    model, train_loader, device, criterion, category_map, labels, optimizer, scaler
                )
                val_metrics, _, _ = run_epoch(
                    model, val_loader, device, criterion, category_map, labels
                )
                scheduler.step()
                seconds = time.perf_counter() - start
                score = 0.6 * val_metrics["macro_f1"] + 0.4 * val_metrics["top1_accuracy"]
                history.append(
                    {
                        "epoch": epoch + 1,
                        "seconds": seconds,
                        **{f"train_{k}": v for k, v in train_metrics.items()},
                        **{f"val_{k}": v for k, v in val_metrics.items()},
                    }
                )
                print(
                    f"Epoch {epoch+1:02d}/{epochs} {seconds:.1f}s | "
                    f"train acc={train_metrics['top1_accuracy']:.4f} | "
                    f"val acc={val_metrics['top1_accuracy']:.4f}, "
                    f"macro F1={val_metrics['macro_f1']:.4f} | score={score:.4f}",
                    flush=True,
                )
                if score > best_score:
                    best_score = score
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "label_map": datasets["train"].label_map,
                            "category_map": category_map,
                            "epoch": epoch + 1,
                            "validation_score": score,
                            "validation_macro_f1": val_metrics["macro_f1"],
                            "validation_accuracy": val_metrics["top1_accuracy"],
                            "model_name": "MobileNetV3_AudioCNN",
                            "batch_size": batch_size,
                            "seed": SEED,
                            "audio_manifest": str(audio_manifest),
                        },
                        checkpoint_path,
                    )
            break
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda" or batch_size <= 16:
                raise
            next_bs = 32 if batch_size > 32 else 16
            print(f"CUDA OOM: mengulang training dengan batch_size={next_bs}", flush=True)
            batch_size = next_bs
            gc.collect()
            torch.cuda.empty_cache()

    write_csv(output_dir / "training_history.csv", history, list(history[0]))
    plot_history(history, output_dir / "training_curves.png")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, targets, predictions = run_epoch(
        model, test_loader, device, criterion, category_map, labels
    )
    if len(targets) != 208:
        raise RuntimeError(f"Jumlah sampel test berubah: {len(targets)}")

    latency = measure_latency(model, datasets["test"][0], device)
    training_seconds = sum(row["seconds"] for row in history)

    report = classification_report(
        targets,
        predictions,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    write_csv(
        output_dir / "classification_report_test.csv",
        [
            {
                "chord_label_aligned": label,
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1_score": report[label]["f1-score"],
                "support": report[label]["support"],
            }
            for label in labels
        ],
        ["chord_label_aligned", "precision", "recall", "f1_score", "support"],
    )
    categories = category_rows(targets, predictions, labels, category_map)
    write_csv(
        output_dir / "category_accuracy_test.csv",
        categories,
        ["kategori_5", "accuracy", "correct", "support"],
    )
    plot_confusion(targets, predictions, labels, output_dir / "confusion_matrix_test.png")

    comparison = print_comparison(test_metrics, training_seconds, latency)
    summary = {
        "model": "MobileNetV3_AudioCNN",
        "audio_manifest": str(audio_manifest),
        "best_epoch": checkpoint["epoch"],
        "best_validation_score": best_score,
        "best_validation_accuracy": checkpoint["validation_accuracy"],
        "best_validation_macro_f1": checkpoint["validation_macro_f1"],
        "test": test_metrics,
        "category_breakdown": categories,
        "coverage": coverage,
        "training_seconds": training_seconds,
        "latency_ms_forward_batch1": latency,
        "parameters_millions": params_m,
        "batch_size": batch_size,
        "epochs": epochs,
        "seed": SEED,
        "baseline_comparison": comparison,
    }
    (output_dir / "evaluation_test.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nArtefak evaluasi tersimpan di: {output_dir}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih ulang MobileNetV3_AudioCNN dengan audio teraugmentasi")
    parser.add_argument("--audio-manifest", type=Path, default=DEFAULT_OUTPUT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs dan --batch-size harus positif")
    train_and_evaluate(
        audio_manifest=args.audio_manifest,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
