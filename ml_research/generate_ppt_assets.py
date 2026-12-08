"""Buat aset presentasi dari CSV, laporan, media, dan kode sumber proyek.

Jalankan dari root proyek: python -m ml_research.generate_ppt_assets
Memerlukan numpy, matplotlib, Pillow, librosa, dan soundfile (lihat requirements_training.txt).
"""

import ast
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "PPT_ASSETS"
DATA = ROOT / "DATASET_GABUNGAN"
BENCH = ROOT / "BENCHMARK_3_MODELS"
DPI = 300
CATEGORIES = ("major", "minor", "sus", "#", "7")
SPLITS = ("train", "val", "test")
COLORS = ("#3174b5", "#f09d49", "#50a890")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def copy(source, target):
    require(source.is_file() and source.stat().st_size > 0, f"Sumber hilang/kosong: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def media_path(row):
    path = Path(row["output"])
    path = path if path.is_absolute() else ROOT / path
    require(path.is_file() and path.stat().st_size > 0, f"Media hilang/kosong: {path}")
    return path


def save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def grouped_chart(path, labels, groups, title, ylabel, ymax=None, percent=False):
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    x = np.arange(len(labels))
    width = 0.8 / len(groups)
    maximum = max(max(values) for _, values in groups)
    ax.set_ylim(0, ymax or maximum * 1.2)
    for index, (name, values) in enumerate(groups):
        bars = ax.bar(x - 0.4 + width * (index + 0.5), values, width * 0.96,
                      label=name, color=COLORS[index])
        ax.bar_label(bars, labels=[f"{v:.2f}%".replace(".", ",") if percent else f"{v:,}".replace(",", ".")
                                   for v in values], padding=3, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_title(title, fontsize=15, weight="bold", pad=15)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    save(fig, path)


def assert_counts(audio, images, originals):
    require((len(audio), len(originals), len(images)) == (1282, 639, 3325),
            "Jumlah baris dataset berbeda dari protokol presentasi")
    for name, rows, expected in (
        ("audio", audio, (896, 193, 193)),
        ("gambar asli", originals, (431, 104, 104)),
        ("gambar ekspansi", images, (3117, 104, 104)),
    ):
        actual = tuple(sum(r["split"] == split for r in rows) for split in SPLITS)
        require(actual == expected, f"Split {name} berubah: {actual} != {expected}")
    for name, rows in (("audio", audio), ("gambar", images)):
        groups = {split: {r["recording_group"] for r in rows if r["split"] == split}
                  for split in SPLITS}
        require(all(r["recording_group"] for r in rows), f"recording_group kosong: {name}")
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            require(not (groups[left] & groups[right]),
                    f"Leakage {name}: recording_group {left}/{right} beririsan")


def make_dataset(audio, images, originals):
    folder = OUT / "01_DATASET"
    counts = [("Audio Akustik (1.282)", audio), ("Gambar Asli (639)", originals),
              ("Gambar Setelah Ekspansi (3.325)", images)]
    grouped_chart(folder / "distribusi_dataset_5kategori.png", CATEGORIES,
                  [(name, [Counter(r["kategori_5"] for r in rows)[key] for key in CATEGORIES])
                   for name, rows in counts], "Distribusi 5 kategori berdasarkan kategori_5 CSV", "Jumlah sampel")

    samples = folder / "contoh_sampel_multimodal"
    for chord in ("C_maj", "A_min"):
        image = next(r for r in originals if r["chord_label_aligned"] == chord and r["split"] == "train")
        wav = next(r for r in audio if r["chord_label_aligned"] == chord and r["split"] == "train")
        image_path, wav_path = media_path(image), media_path(wav)
        copy(image_path, samples / f"{chord}_{image_path.name}")
        copy(wav_path, samples / f"{chord}_{wav_path.name}")
        make_multimodal_panel(image_path, wav_path, chord,
                              samples / f"visual_input_multimodal_{chord}.png")


def make_multimodal_panel(image_path, wav_path, chord, target):
    # Parameter fitur sama dengan extract_audio_v2 di multimodal_dataset.py.
    y, _ = librosa.load(str(wav_path), sr=22050, mono=True, duration=1.0)
    y = librosa.util.fix_length(y, size=22050)
    harmonic = librosa.effects.harmonic(y)
    mel = librosa.feature.melspectrogram(y=harmonic, sr=22050, n_mels=128,
                                         n_fft=2048, hop_length=512, fmin=60, fmax=8000, power=2.0)
    logmel = librosa.power_to_db(mel, ref=1.0)
    logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-6)
    chroma = librosa.feature.chroma_cqt(y=harmonic, sr=22050, n_chroma=12, hop_length=512)
    chroma = np.nan_to_num(chroma, nan=0.0, posinf=0.0, neginf=0.0)

    fig = plt.figure(figsize=(15, 5.5), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.15, 1.45], height_ratios=[3, 1])
    ax_image = fig.add_subplot(grid[:, 0])
    with Image.open(image_path) as image:
        ax_image.imshow(image.convert("RGB"))
    ax_image.axis("off")
    ax_image.set_title("1. Foto posisi jari gitar", fontsize=12)
    ax_wave = fig.add_subplot(grid[:, 1])
    ax_wave.plot(np.arange(len(y)) / 22050, y, lw=0.65, color=COLORS[0])
    ax_wave.set_xlim(0, 1)
    ax_wave.set_xlabel("Waktu (detik)")
    ax_wave.set_ylabel("Amplitudo")
    ax_wave.set_title("2. Gelombang audio 1,0 detik", fontsize=12)
    ax_mel = fig.add_subplot(grid[0, 2])
    ax_mel.imshow(logmel, aspect="auto", origin="lower", extent=[0, 1, 0, 128], cmap="magma")
    ax_mel.set_ylabel("Bin Mel")
    ax_mel.set_title("3. Log-Mel (atas) + Chroma CQT (bawah)", fontsize=12)
    ax_chroma = fig.add_subplot(grid[1, 2], sharex=ax_mel)
    ax_chroma.imshow(chroma, aspect="auto", origin="lower", extent=[0, 1, 0, 12], cmap="viridis", vmin=0, vmax=1)
    ax_chroma.set_xlabel("Waktu (detik)")
    ax_chroma.set_ylabel("Pitch class")
    fig.suptitle(f"Contoh input multimodal: {chord} (sampel train asli)", fontsize=16, weight="bold")
    save(fig, target)


def make_preprocessing(audio, images, originals):
    folder = OUT / "02_PREPROCESSING_AUGMENTATION"
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    x = np.arange(3)
    for i, (name, rows) in enumerate((("Audio Akustik", audio), ("Gambar Asli", originals),
                                      ("Gambar Setelah Ekspansi", images))):
        bars = ax.bar(x - 0.27 + i * 0.27, [sum(r["split"] == s for r in rows) for s in SPLITS],
                      0.25, color=COLORS[i], label=name)
        ax.bar_label(bars, padding=4, fontsize=10)
    ax.set_xticks(x, ["Train", "Val", "Test"])
    ax.set_ylim(0, 3650)
    ax.set_ylabel("Jumlah file")
    ax.set_title("Pembagian data dan pencegahan leakage", weight="bold", fontsize=15)
    ax.legend()
    ax.text(0.99, 0.97, "Irisan recording_group lintas split = 0\n(audio & gambar; train/val/test)",
            transform=ax.transAxes, ha="right", va="top", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.7", fc="#e8f5ed", ec="#278259"))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    save(fig, folder / "distribusi_split_anti_leakage.png")

    # Pilih hanya induk train asli yang ketiga turunannya tercatat di CSV train.
    indexed = {(r["parent_output"], r["augmentation_index"]): r
               for r in images if r["parent_output"]}
    selected = None
    for row in originals:
        if row["split"] != "train":
            continue
        children = [indexed.get((row["output"], str(n))) for n in (1, 2, 3)]
        if all(child and child["is_augmented"].lower() == "true" and
               child["parent_output"] == row["output"] and child["split"] == "train" and
               child["output"].endswith(f"__aug_{n:02d}.jpg") and
               not json.loads(child["augmentation_params"]).get("horizontal_flip", False)
               for n, child in enumerate(children, 1)):
            selected = [row, *children]
            break
    require(selected is not None, "Induk train dengan tiga augmentasi offline tidak ditemukan")
    dest = folder / "contoh_file_augmentasi"
    for row in selected:
        source = media_path(row)
        copy(source, dest / source.name)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), layout="constrained")
    for ax, row, title in zip(axes, selected, ("Foto asli", "Variasi offline 01", "Variasi offline 02", "Variasi offline 03")):
        with Image.open(media_path(row)) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.suptitle("Augmentasi offline (tanpa horizontal flip)", fontsize=15, weight="bold")
    save(fig, folder / "perbandingan_augmentasi_offline.png")


def evaluation(version):
    folder = "TRAINING_REPORTS_V2" if version == "V2" else "TRAINING_REPORTS"
    return json.loads((ROOT / folder / "evaluation_test.json").read_text(encoding="utf-8"))["test"]


def make_training():
    folder = OUT / "03_ARSITEKTUR_TRAINING_V1_V2"
    metrics = (("Top-1 Accuracy", "top1_accuracy"), ("Top-3 Accuracy", "top3_accuracy"),
               ("Macro F1", "macro_f1"), ("5-Category Accuracy", "category_accuracy"))
    v1, v2 = evaluation("V1"), evaluation("V2")
    grouped_chart(folder / "perbandingan_v1_vs_v2.png", [name for name, _ in metrics],
                  [("Model V1", [v1[key] * 100 for _, key in metrics]),
                   ("Model V2", [v2[key] * 100 for _, key in metrics])],
                  "Performa uji V1 vs V2 (208 pasangan)", "Persentase (%)", ymax=110, percent=True)
    copy(ROOT / "TRAINING_REPORTS_V2" / "training_curves.png", folder / "kurva_training_v2.png")


def make_benchmark():
    folder = OUT / "04_EVALUASI_BENCHMARK_3_MODEL"
    for filename in ("model_comparison_chart.png", "benchmark_comparison.csv",
                     "benchmark_comparison.md", "confusion_matrix_best.png", "classification_report_best.csv"):
        copy(BENCH / filename, folder / filename)
    rows = read_csv(BENCH / "benchmark_comparison.csv")
    expected = ("MobileNetV3_AudioCNN", "ResNet18_Symmetric_Multimodal",
                "EfficientNetB0_GatedAttention_Multimodal")
    require({r["Model Name"] for r in rows} == set(expected) and len(rows) == 3,
            "Benchmark harus berisi tepat tiga model yang diminta")
    rows.sort(key=lambda r: expected.index(r["Model Name"]))
    # Ukuran marker proporsional terhadap luas, bukan diameter, agar skala parameter jujur.
    fig, ax = plt.subplots(figsize=(12, 7), layout="constrained")
    for i, row in enumerate(rows):
        x = float(row["Training Time (s)"])
        y = float(row["Test Top-1 Acc (%)"])
        params = float(row["Total Params (M)"])
        ax.scatter(x, y, s=params * 170, color=COLORS[i], alpha=0.65,
                   edgecolors="#1e293b", linewidths=1.2, label=row["Model Name"])
        offset = (12, 14) if i == 0 else ((-95, -32) if i == 1 else (-105, 14))
        ax.annotate(f"{row['Model Name'].split('_')[0]}\n{params:.3f} M | {y:.2f}%",
                    (x, y), xytext=offset, textcoords="offset points", fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85))
    ax.set_xlim(40, 190)
    ax.set_ylim(57, 96)
    ax.set_xlabel("Waktu Training (detik)")
    ax.set_ylabel("Test Top-1 Accuracy (%)")
    ax.set_title("Trade-off akurasi, waktu, dan jumlah parameter", fontsize=15, weight="bold")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower left", fontsize=9)
    save(fig, folder / "tradeoff_akurasi_vs_parameter.png")
    return rows


def source_lines(file, name):
    """Ambil fungsi/metode tertentu dari source via AST, bukan teks buatan."""
    source = (ROOT / file).read_text(encoding="utf-8").splitlines()
    tree = ast.parse("\n".join(source), filename=file)
    parts = name.split(".")
    nodes = tree.body
    for part in parts:
        node = next(n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part)
        nodes = getattr(node, "body", [])
    return source[node.lineno - 1:node.end_lineno]


def write_snippet(filename, text, title, source_note, card):
    lines = text.strip().splitlines()
    require(len(lines) <= 20, f"Snippet melebihi 20 baris: {filename}")
    compile(text, filename, "exec")
    folder = OUT / "05_SNIPPET_KODE"
    (folder / filename).write_text(text.rstrip() + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(13.5, 5.1), facecolor="#101826")
    ax.set_facecolor("#101826")
    ax.axis("off")
    ax.text(0.035, 0.955, title, transform=ax.transAxes, fontsize=19, color="#9bd4ff",
            fontweight="bold", va="top", family="DejaVu Sans")
    ax.text(0.035, 0.89, source_note, transform=ax.transAxes, fontsize=10, color="#96a9be", va="top")
    # Monospace cukup besar untuk keterbacaan pada layar proyektor.
    for n, line in enumerate(lines):
        color = "#9bd09f" if line.lstrip().startswith("#") else "#f3f6fa"
        ax.text(0.035, 0.81 - n * 0.0385, f"{n + 1:02d}  {line}", transform=ax.transAxes,
                fontsize=10 if max(map(len, lines)) > 95 else 11,
                family="DejaVu Sans Mono", color=color, va="top")
    save(fig, folder / card)


def make_snippets():
    # Fungsi fitur V2 adalah 16 baris asli; komentar sumber di luar file snippet.
    feature = "\n".join(source_lines("multimodal_dataset.py", "extract_audio_v2"))
    write_snippet("snippet_1_fitur_audio.py", feature, "01 / Ekstraksi fitur audio V2",
                  "Sumber: multimodal_dataset.py · extract_audio_v2",
                  "card_kode_1_fitur_audio.png")

    # Benchmark mendefinisikan model pemenang sebagai subclass; implementasi diwarisi
    # dari multimodal_model.py. Kutip baris sumber kunci tanpa mengubah semantiknya.
    benchmark = source_lines("benchmark_models.py", "MobileNetV3_AudioCNN")
    require("MultimodalChordModelV2" in benchmark[0], "Subclass benchmark berubah")
    model = (ROOT / "multimodal_model.py").read_text(encoding="utf-8")
    for token in ("self.audio_branch = AudioBranchV2()", "self.image_branch = ImageBranchV2(pretrained=pretrained_image)",
                  "self.modality_dropout = modality_dropout", "return self.fusion(torch.cat((audio, visual), dim=1))"):
        require(token in model, f"Implementasi arsitektur berubah: {token}")
    # Ringkasan fungsional dari subclass benchmark dan implementasi induk V2;
    # tidak mengklaim ini salinan literal kelas asli (detail train() dihilangkan).
    architecture = "\n".join([
        "import torch",
        "from torch import nn",
        "from multimodal_model import AudioBranchV2, ImageBranchV2",
        "class MobileNetV3_AudioCNN(nn.Module):",
        "    def __init__(self, num_classes=39, pretrained_image=True):",
        "        super().__init__()",
        "        self.audio_branch = AudioBranchV2()",
        "        self.image_branch = ImageBranchV2(pretrained=pretrained_image)",
        "        self.modality_dropout = 0.35",
        "        self.fusion = nn.Sequential(nn.LayerNorm(512), nn.Dropout(0.45),",
        "            nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.3),",
        "            nn.Linear(256, num_classes))",
        "    def forward(self, mel, chroma, image):",
        "        audio = self.audio_branch(mel, chroma)",
        "        visual = self.image_branch(image)",
        "        if self.training and self.modality_dropout:",
        "            drop = torch.rand(len(audio), device=audio.device)",
        "            audio = audio * (drop >= self.modality_dropout / 2).unsqueeze(1)",
        "            visual = visual * ((drop < self.modality_dropout / 2) | (drop >= self.modality_dropout)).unsqueeze(1)",
        "        return self.fusion(torch.cat((audio, visual), dim=1))",
    ])
    write_snippet("snippet_2_arsitektur_multimodal.py", architecture,
                  "02 / MobileNetV3 + Audio CNN + fusi",
                  "Ringkasan: benchmark_models.py → multimodal_model.py (train() tidak ditampilkan)",
                  "card_kode_2_arsitektur_multimodal.png")

    original = "\n".join(source_lines("predict_chord.py", "predict_chord"))
    for token in ("extract_audio_v2", "prepare_batch_v2", "top3_predictions", "is_match"):
        require(token in original, f"Alur inferensi berubah: {token}")
    # Pilih baris-baris inti dari fungsi asli; snippet mandiri memperlihatkan alur
    # inferensi V2 tanpa memuat setup checkpoint / peta label yang panjang.
    inference = "\n".join([
        "# Cuplikan predict_chord.py (V2); model, device, dan label_map sudah dimuat.",
        "from pathlib import Path",
        "import torch",
        "from multimodal_dataset import extract_audio_v2, prepare_batch_v2, preprocess_image_v2",
        "",
        "def predict_v2(audio_path, image_path, target_chord, model, device, label_map):",
        "    index_to_label = {index: label for label, index in label_map.items()}",
        "    if target_chord is not None and target_chord not in label_map:",
        "        raise ValueError(f'target_chord tidak terdaftar: {target_chord}')",
        "    mel, chroma = extract_audio_v2(Path(audio_path))",
        "    mel, chroma, image = prepare_batch_v2(mel.unsqueeze(0), chroma.unsqueeze(0),",
        "        preprocess_image_v2(Path(image_path)).unsqueeze(0), device)",
        "    with torch.inference_mode():",
        "        logits = model(mel, chroma, image)",
        "        probabilities = torch.softmax(logits.float(), dim=1)",
        "    scores, indices = probabilities.topk(3, dim=1)",
        "    top3 = [{'chord': index_to_label[int(i)], 'confidence': float(s)}",
        "            for s, i in zip(scores[0].cpu(), indices[0].cpu())]",
        "    return {'predicted_chord': top3[0]['chord'], 'top3_predictions': top3,",
        "            'is_match': top3[0]['chord'] == target_chord if target_chord else None}",
    ])
    write_snippet("snippet_3_inferensi_prediksi.py", inference, "03 / Deteksi vs chord target",
                  "Sumber: predict_chord.py · jalur V2 diringkas (setup model dihilangkan)",
                  "card_kode_3_inferensi_prediksi.png")


def markdown_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def pct(value):
    return f"{value * 100:.2f}%".replace(".", ",")


def make_guide(audio, images, originals, bench):
    count = lambda rows, category: sum(r["kategori_5"] == category for r in rows)
    datasets = markdown_table(("Kategori", "Audio akustik", "Gambar asli", "Gambar ekspansi"),
                              [(c, count(audio, c), count(originals, c), count(images, c)) for c in CATEGORIES]
                              + [("Total", len(audio), len(originals), len(images))])
    split = markdown_table(("Modalitas", "Train", "Val", "Test", "Total"),
                           [(name, *(sum(r["split"] == s for r in rows) for s in SPLITS), len(rows))
                            for name, rows in (("Audio akustik", audio), ("Gambar asli", originals),
                                               ("Gambar ekspansi", images))])
    metrics = (("Top-1 Accuracy", "top1_accuracy"), ("Top-3 Accuracy", "top3_accuracy"),
               ("Macro F1", "macro_f1"), ("5-Category Accuracy", "category_accuracy"))
    v1, v2 = evaluation("V1"), evaluation("V2")
    comparison = markdown_table(("Metrik uji (208 pasangan)", "V1", "V2"),
                                [(label, pct(v1[key]), pct(v2[key])) for label, key in metrics])
    benchmark = markdown_table(("Model", "Parameter (M)", "Training (detik)", "Latensi (ms/sampel)",
                                "Top-1", "Top-3", "Macro F1", "5-kategori"),
                               [(r["Model Name"], r["Total Params (M)"], r["Training Time (s)"],
                                 r["Inference Latency (ms/sample)"], r["Test Top-1 Acc (%)"] + "%",
                                 r["Test Top-3 Acc (%)"] + "%", r["Test Macro F1"],
                                 r["5-Category Acc (%)"] + "%") for r in bench])
    guide = f"""# Panduan isi PPT — klasifikasi chord gitar multimodal

Angka di bawah bersumber dari `DATASET_GABUNGAN/split_*.csv`,
`TRAINING_REPORTS*/evaluation_test.json`, dan `BENCHMARK_3_MODELS/benchmark_comparison.csv`.
Kategori mengikuti **`kategori_5` sumber CSV**, bukan turunan otomatis dari label chord.
Contoh gambar dan audio berlabel sama adalah **pasangan per kelas**, bukan rekaman
audio yang disinkronkan dengan foto pada saat pengambilan data.

## Tabel 1 — Distribusi dataset

{datasets}

## Tabel 2 — Pembagian split dan anti-leakage

{split}

Irisan `recording_group` train–val, train–test, dan val–test: **0** pada
masing-masing modalitas (audio dan gambar). Augmentasi offline hanya pada train.
Jumlah file tidak sama dengan jumlah pasangan evaluasi; **test = 208 pasangan**.

## Tabel 3 — Perbandingan uji V1 dan V2

{comparison}

**Koreksi:** urutan Macro F1 pada permintaan tertukar: menurut laporan asli
V1 = **25,15%** dan V2 = **47,99%**. Grafik dan tabel mengikuti artefak asli.
Macro F1 adalah rerata F1 per kelas; akurasi 5 kategori metrik berbeda.

## Tabel 4 — Benchmark tiga model (uji 208 pasangan)

{benchmark}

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
"""
    (OUT / "PANDUAN_ISI_PPT.md").write_text(guide, encoding="utf-8")


def verify():
    files = sorted(p for p in OUT.rglob("*") if p.is_file())
    for path in files:
        require(path.stat().st_size > 0, f"Aset kosong: {path}")
        if path.suffix.lower() in (".png", ".jpg"):
            with Image.open(path) as image:
                image.verify()
    print(f"\nBerhasil: {len(files)} file dalam {OUT}")
    for path in files:
        print(f"{path.relative_to(OUT)}  |  {path.stat().st_size:,} bytes")


def main():
    for subfolder in ("01_DATASET/contoh_sampel_multimodal",
                      "02_PREPROCESSING_AUGMENTATION/contoh_file_augmentasi",
                      "03_ARSITEKTUR_TRAINING_V1_V2", "04_EVALUASI_BENCHMARK_3_MODEL",
                      "05_SNIPPET_KODE"):
        (OUT / subfolder).mkdir(parents=True, exist_ok=True)
    audio = read_csv(DATA / "split_audio.csv")
    images = read_csv(DATA / "split_gambar.csv")
    originals = [r for r in images if r["is_augmented"].strip().lower() == "false"]
    assert_counts(audio, images, originals)
    make_dataset(audio, images, originals)
    make_preprocessing(audio, images, originals)
    make_training()
    bench = make_benchmark()
    make_snippets()
    make_guide(audio, images, originals, bench)
    verify()


if __name__ == "__main__":
    main()
