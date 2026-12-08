"""Inspeksi 39 kelas chord berpasangan dari DATASET_GABUNGAN dan multimodal_dataset.py."""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from multimodal_dataset import DATASET_DIR, MultimodalChordDataset, SPLITS, load_metadata

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_MD = ROOT / "PPT_ASSETS" / "DAFTAR_39_KELAS_CHORD.md"

ROOT_NOTES = ["C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B"]
CHORD_TYPES = ["maj", "min", "7", "sus"]


def _read_all_rows(csv_path: Path) -> list[dict]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _is_true(value: str) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def _fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def build_report() -> str:
    audio_paired, image_paired, label_map, category_map = load_metadata()
    all_audio_rows = _read_all_rows(DATASET_DIR / "split_audio.csv")
    all_image_rows = _read_all_rows(DATASET_DIR / "split_gambar.csv")

    all_audio_counts = Counter(r["chord_label_aligned"] for r in all_audio_rows if r.get("chord_label_aligned"))
    all_image_counts = Counter(r["chord_label_aligned"] for r in all_image_rows if r.get("chord_label_aligned"))

    paired_set = set(label_map.keys())

    # Hitung per kelas untuk data berpasangan
    audio_split_counts: dict[str, Counter] = defaultdict(Counter)
    audio_examples: dict[str, str] = {}
    for row in audio_paired:
        label = row["chord_label_aligned"]
        audio_split_counts[label][row["split"]] += 1
        if label not in audio_examples:
            audio_examples[label] = Path(row["output"]).name

    img_orig_split_counts: dict[str, Counter] = defaultdict(Counter)
    img_aug_split_counts: dict[str, Counter] = defaultdict(Counter)
    img_examples: dict[str, str] = {}
    for row in image_paired:
        label = row["chord_label_aligned"]
        split = row["split"]
        img_aug_split_counts[label][split] += 1
        is_aug = _is_true(row.get("is_augmented", ""))
        if not is_aug:
            img_orig_split_counts[label][split] += 1
            if label not in img_examples:
                img_examples[label] = Path(row["output"]).name

    for label in paired_set:
        if label not in img_examples:
            for row in image_paired:
                if row["chord_label_aligned"] == label:
                    img_examples[label] = Path(row["output"]).name
                    break

    lines: list[str] = []
    lines.append("# Daftar 39 Kelas Chord Multimodal (Audio + Gambar)")
    lines.append("")
    lines.append(
        "Dokumen ini dihasilkan otomatis oleh `ml_research/inspect_39_classes.py` dari "
        "`DATASET_GABUNGAN/split_audio.csv`, `DATASET_GABUNGAN/split_gambar.csv`, "
        "dan `load_metadata()` pada `multimodal_dataset.py`."
    )
    lines.append("")

    # 1. Matriks 12 x 4
    lines.append("## 1. Matriks 12 Nada Dasar × 4 Tipe Akor (48 Kombinasi Teoretis)")
    lines.append("")
    lines.append(
        "Pemetaan 12 nada dasar (`C`, `Cs`, `D`, `Ds`, `E`, `F`, `Fs`, `G`, `Gs`, `A`, `As`, `B`) "
        "terhadap 4 tipe akor (`maj`, `min`, `7`, `sus`):"
    )
    lines.append("")
    lines.append("- `[✓]` = Lolos berpasangan (`is_multimodal_paired == True`, masuk ke 39 kelas model)")
    lines.append("- `[✗]` = Tidak masuk (tidak berpasangan / kosong di salah satu atau kedua modalitas)")
    lines.append("")
    lines.append("| Nada Dasar | `maj` | `min` | `7` | `sus` |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")

    missing_combos: list[tuple[str, int, int, str]] = []
    passed_count = 0

    for root in ROOT_NOTES:
        cells = [f"**{root}**"]
        for ctype in CHORD_TYPES:
            combo = f"{root}_{ctype}"
            if combo in paired_set:
                idx = label_map[combo]
                cells.append(f"[✓] `{combo}` (#{idx})")
                passed_count += 1
            else:
                a_cnt = all_audio_counts.get(combo, 0)
                i_cnt = all_image_counts.get(combo, 0)
                if a_cnt > 0 and i_cnt == 0:
                    reason = f"Hanya ada di audio ({a_cnt} file audio, 0 gambar)"
                    tag = "hanya audio"
                elif i_cnt > 0 and a_cnt == 0:
                    reason = f"Hanya ada di gambar ({i_cnt} file gambar, 0 audio)"
                    tag = "hanya gambar"
                elif a_cnt == 0 and i_cnt == 0:
                    reason = "Kosong di keduanya (0 audio, 0 gambar)"
                    tag = "kosong di keduanya"
                else:
                    reason = f"Ada di keduanya ({a_cnt} audio, {i_cnt} gambar) namun tidak ditandai paired"
                    tag = "tidak paired"
                missing_combos.append((combo, a_cnt, i_cnt, reason))
                cells.append(f"[✗] `{combo}` ({tag})")
        lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    lines.append(
        f"**Ringkasan Matriks:** {passed_count} kombinasi dari matriks 48 lolos (`is_multimodal_paired == True`), "
        f"ditambah 2 kelas enharmonis (`Bs_maj` #9 dan `Es_maj` #26) sehingga total menjadi **{len(paired_set)} kelas berpasangan**, "
        f"sementara {len(missing_combos)} kombinasi pada matriks 48 tidak masuk."
    )
    lines.append("")
    lines.append(f"### Daftar {len(missing_combos)} Kombinasi Matriks 48 yang Tidak Masuk & Penyebabnya")
    lines.append("")
    lines.append("| No | Kombinasi | Jumlah Audio (CSV) | Jumlah Gambar (CSV) | Penyebab |")
    lines.append("| :---: | :--- | :---: | :---: | :--- |")
    for idx, (combo, a_cnt, i_cnt, reason) in enumerate(missing_combos, 1):
        lines.append(f"| {idx} | `{combo}` | {a_cnt} | {i_cnt} | {reason} |")
    lines.append("")

    # 2. Tabel Rincian 39 Kelas Berpasangan
    lines.append("## 2. Tabel Rincian 39 Kelas Berpasangan (Indeks 0–38)")
    lines.append("")
    lines.append(
        "| Indeks | Label Kelas (`chord_label_aligned`) | Kategori | "
        "Audio (Train / Val / Test / Total) | "
        "Gambar Asli (Train / Val / Test) | "
        "Gambar Setelah Augmentasi (Train / Val / Test) | "
        "Pasangan Uji (`max(Audio Test, Gambar Test)`) |"
    )
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")

    ordered_labels = sorted(label_map.keys(), key=lambda lbl: label_map[lbl])

    tot_a = Counter()
    tot_img_orig = Counter()
    tot_img_aug = Counter()
    tot_test_pairs = 0

    for label in ordered_labels:
        idx = label_map[label]
        cat = category_map[label]

        a_tr = audio_split_counts[label]["train"]
        a_va = audio_split_counts[label]["val"]
        a_te = audio_split_counts[label]["test"]
        a_tot = a_tr + a_va + a_te

        io_tr = img_orig_split_counts[label]["train"]
        io_va = img_orig_split_counts[label]["val"]
        io_te = img_orig_split_counts[label]["test"]

        ia_tr = img_aug_split_counts[label]["train"]
        ia_va = img_aug_split_counts[label]["val"]
        ia_te = img_aug_split_counts[label]["test"]

        test_pairs = max(a_te, ia_te)

        tot_a["train"] += a_tr
        tot_a["val"] += a_va
        tot_a["test"] += a_te

        tot_img_orig["train"] += io_tr
        tot_img_orig["val"] += io_va
        tot_img_orig["test"] += io_te

        tot_img_aug["train"] += ia_tr
        tot_img_aug["val"] += ia_va
        tot_img_aug["test"] += ia_te

        tot_test_pairs += test_pairs

        lines.append(
            f"| {idx} | `{label}` | `{cat}` | "
            f"{a_tr} / {a_va} / {a_te} / {a_tot} | "
            f"{io_tr} / {io_va} / {io_te} | "
            f"{ia_tr} / {ia_va} / {ia_te} | "
            f"{test_pairs} |"
        )

    tot_a_all = tot_a["train"] + tot_a["val"] + tot_a["test"]
    test_ds = MultimodalChordDataset("test", audio_paired, image_paired, label_map)
    actual_test_pairs = len(test_ds)

    all_audio_split = Counter(r["split"] for r in all_audio_rows)
    all_audio_total = sum(all_audio_split.values())

    lines.append(
        f"| **Total (39 Kelas Berpasangan)** | **39 Kelas** | **5 Kategori** | "
        f"**{_fmt_int(tot_a['train'])} / {_fmt_int(tot_a['val'])} / {_fmt_int(tot_a['test'])} / {_fmt_int(tot_a_all)}** | "
        f"**{_fmt_int(tot_img_orig['train'])} / {_fmt_int(tot_img_orig['val'])} / {_fmt_int(tot_img_orig['test'])}** | "
        f"**{_fmt_int(tot_img_aug['train'])} / {_fmt_int(tot_img_aug['val'])} / {_fmt_int(tot_img_aug['test'])}** | "
        f"**{_fmt_int(tot_test_pairs)}** (aktual dataset test: **{_fmt_int(actual_test_pairs)}**) |"
    )
    lines.append("")
    lines.append(
        "> **Catatan Rekonsiliasi Total:**\n"
        f"> - **Audio seluruh `split_audio.csv`** (termasuk 10 kelas *audio-only* / 200 file dengan `is_multimodal_paired == False`): "
        f"**{_fmt_int(all_audio_split['train'])} / {_fmt_int(all_audio_split['val'])} / {_fmt_int(all_audio_split['test'])} / {_fmt_int(all_audio_total)}**.\n"
        f"> - **Pasangan Uji:** Penjumlahan `max(Audio Test, Gambar Test)` di seluruh 39 kelas adalah **{_fmt_int(tot_test_pairs)}**, "
        f"sedangkan jumlah pasangan aktual pada `MultimodalChordDataset('test')` adalah **{_fmt_int(actual_test_pairs)}** "
        "(selisih 5 berasal dari `Bs_maj`, `C_sus`, `D_sus`, `Es_maj`, dan `F_sus` yang hanya memiliki audio di split `test` tanpa gambar di split `test`)."
    )
    lines.append("")

    # 3. Daftar Contoh Pasangan File per Kelas
    lines.append("## 3. Daftar Contoh Pasangan File per Kelas (Siap Tanya Jawab Presentasi)")
    lines.append("")
    lines.append(
        "Masing-masing 1 contoh file `.wav` (`DATASET_GABUNGAN/AUDIO/<kategori_asal>/<label>/`) "
        "dan 1 contoh file `.jpg` (`DATASET_GABUNGAN/GAMBAR/<kategori_asal>/<label>/`) untuk setiap kelas:"
    )
    lines.append("")
    lines.append("| Indeks | Label Kelas | Contoh File Audio (`.wav`) | Contoh File Gambar (`.jpg`) |")
    lines.append("| :---: | :--- | :--- | :--- |")
    for label in ordered_labels:
        idx = label_map[label]
        lines.append(
            f"| {idx} | `{label}` | `{audio_examples[label]}` | `{img_examples[label]}` |"
        )
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    report = build_report()
    OUTPUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_MD.write_text(report, encoding="utf-8")
    print(report)
    print(f"[Tersimpan ke {OUTPUT_MD}]")


if __name__ == "__main__":
    main()
