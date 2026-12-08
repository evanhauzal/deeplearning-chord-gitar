"""Dataset chord berpasangan, dengan pasangan per kelas yang diperbarui tiap epoch."""

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "DATASET_GABUNGAN"
REPORT_DIR = ROOT / "TRAINING_REPORTS"
SPLITS = ("train", "val", "test")
SEED = 42
SAMPLE_RATE = 22050
AUDIO_SAMPLES = SAMPLE_RATE  # 1 detik
CATEGORY_VALUES = {"major", "minor", "sus", "#", "7"}


def category_from_label(label):
    """Kategori evaluasi tunggal dari chord, bukan kategori asal yang bisa berbeda.

    Untuk akar kres dengan akhiran sus/7/min, tipe chord diutamakan;
    kategori '#' dipakai untuk akor major dengan akar kres (mis. Cs_maj).
    """
    match = re.fullmatch(r"([A-G]s?)_(maj|min|sus|7)", label)
    if match is None:
        raise ValueError(f"Format chord_label_aligned tidak dikenali: {label}")
    root, quality = match.groups()
    if quality == "sus":
        return "sus"
    if quality == "min":
        return "minor"
    if quality == "7":
        return "7"
    return "#" if root.endswith("s") else "major"


def _read_paired_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"output", "split", "chord_label_aligned", "is_multimodal_paired", "kategori_5"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"CSV kosong atau kolom wajib tidak ada: {path}")
    result = []
    for row in rows:
        if row["is_multimodal_paired"].strip().lower() not in {"true", "1", "yes"}:
            continue
        if row["split"] not in SPLITS or not row["chord_label_aligned"]:
            raise ValueError(f"Split/label tidak valid dalam {path}: {row}")
        file_path = Path(row["output"])
        row["file_path"] = file_path if file_path.is_absolute() else ROOT / file_path
        result.append(row)
    return result


def load_metadata(audio_csv=None, image_csv=None):
    audio = _read_paired_csv(Path(audio_csv) if audio_csv is not None else DATASET_DIR / "split_audio.csv")
    images = _read_paired_csv(Path(image_csv) if image_csv is not None else DATASET_DIR / "split_gambar.csv")
    audio_labels = {row["chord_label_aligned"] for row in audio}
    image_labels = {row["chord_label_aligned"] for row in images}
    if audio_labels != image_labels or len(audio_labels) != 39:
        raise ValueError(
            f"Harus ada tepat 39 kelas berpasangan; audio={len(audio_labels)}, "
            f"gambar={len(image_labels)}, hanya_audio={sorted(audio_labels - image_labels)}, "
            f"hanya_gambar={sorted(image_labels - audio_labels)}"
        )
    label_map = {label: i for i, label in enumerate(sorted(audio_labels))}
    invalid = [(row["chord_label_aligned"], row["kategori_5"]) for row in audio + images
               if row["kategori_5"] not in CATEGORY_VALUES]
    if invalid:
        raise ValueError(f"kategori_5 tidak dikenal (contoh): {invalid[:5]}")
    # kategori_5 adalah kategori ASAL sumber, bukan fungsi satu-ke-satu dari label.
    # Contoh: Cs_sus masuk '#' di CSV audio tetapi 'sus' di CSV gambar.
    category_map = {label: category_from_label(label) for label in label_map}
    return audio, images, label_map, category_map


@lru_cache(maxsize=2048)
def audio_to_logmel(path):
    """Mel cache sebelum SpecAugment; cache berlaku hanya pada proses saat ini."""
    y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True, duration=1.0)
    y = librosa.util.fix_length(y, size=AUDIO_SAMPLES)
    mel = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=2048, hop_length=512,
        n_mels=128, fmin=60, fmax=8000, power=2.0,
    )
    logmel = librosa.power_to_db(mel, ref=1.0).astype(np.float32)
    logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-6)
    return torch.from_numpy(logmel).unsqueeze(0)  # [1, 128, waktu]


IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


def preprocess_audio(path):
    return audio_to_logmel(str(Path(path).resolve())).clone()


def preprocess_image(path):
    with Image.open(path) as image:
        return IMAGE_TRANSFORM(image.convert("RGB"))


class MultimodalChordDataset(Dataset):
    def __init__(self, split, audio_rows, image_rows, label_map, seed=SEED):
        if split not in SPLITS:
            raise ValueError(f"Split tidak dikenal: {split}")
        self.split, self.seed, self.label_map = split, seed, label_map
        self.audio = defaultdict(list)
        self.images = defaultdict(list)
        for row in audio_rows:
            if row["split"] == split:
                self.audio[row["chord_label_aligned"]].append(row["file_path"])
        for row in image_rows:
            if row["split"] == split:
                self.images[row["chord_label_aligned"]].append(row["file_path"])
        self.coverage = {
            "split": split,
            "audio_total": sum(map(len, self.audio.values())),
            "gambar_total": sum(map(len, self.images.values())),
            "kelas_audio_tanpa_gambar": sorted(set(self.audio) - set(self.images)),
            "kelas_gambar_tanpa_audio": sorted(set(self.images) - set(self.audio)),
            "audio_tidak_dapat_dipasangkan": sum(len(self.audio[c]) for c in set(self.audio) - set(self.images)),
            "gambar_tidak_dapat_dipasangkan": sum(len(self.images[c]) for c in set(self.images) - set(self.audio)),
        }
        if split == "train" and (self.coverage["audio_tidak_dapat_dipasangkan"] or
                                 self.coverage["gambar_tidak_dapat_dipasangkan"]):
            raise ValueError("Kelas train harus mempunyai kedua modalitas")
        self.set_epoch(0)

    def set_epoch(self, epoch):
        """Kelas kecil disiklus; tiap file dari kedua modalitas muncul >=1x/epoch."""
        if self.split != "train" and epoch != 0:
            raise ValueError("Pasangan val/test tidak boleh diubah antar epoch")
        rng = random.Random(self.seed + epoch if self.split == "train" else
                            self.seed + (1 if self.split == "val" else 2) * 100000)
        pairs = []
        for label in sorted(set(self.audio) & set(self.images)):
            audios = sorted(self.audio[label])
            images = sorted(self.images[label])
            rng.shuffle(audios)
            rng.shuffle(images)
            # Maksimum, bukan hanya jumlah gambar: tidak membuang audio kelas minoritas.
            for i in range(max(len(audios), len(images))):
                pairs.append((audios[i % len(audios)], images[i % len(images)], self.label_map[label]))
        if self.split == "train":
            rng.shuffle(pairs)
        if not pairs:
            raise ValueError(f"Tidak ada pasangan {self.split}")
        self.pairs = pairs
        self.coverage["jumlah_pasangan_per_epoch"] = len(pairs)

    def class_counts(self):
        return Counter(label for _, _, label in self.pairs)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        audio_path, image_path, label = self.pairs[index]
        audio = preprocess_audio(audio_path)
        if self.split == "train":
            # Masking ringan; torch RNG mengikuti seed yang diatur di skrip pelatihan.
            if torch.rand(()) < 0.5:
                width = int(torch.randint(1, 9, (1,)).item())
                start = int(torch.randint(0, audio.shape[1] - width + 1, (1,)).item())
                audio[:, start:start + width, :] = 0
            if torch.rand(()) < 0.5:
                width = int(torch.randint(1, 7, (1,)).item())
                start = int(torch.randint(0, audio.shape[2] - width + 1, (1,)).item())
                audio[:, :, start:start + width] = 0
        return audio, preprocess_image(image_path), label


def save_label_map(label_map, directory=REPORT_DIR):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "label_map_39.json").write_text(
        json.dumps(label_map, indent=2, ensure_ascii=False), encoding="utf-8"
    )


REPORT_DIR_V2 = ROOT / "TRAINING_REPORTS_V2"
_IMAGE_MEAN = (0.485, 0.456, 0.406)
_IMAGE_STD = (0.229, 0.224, 0.225)


def extract_audio_v2(path):
    """Ekstraksi offline; tidak dipanggil dari __getitem__ V2."""
    y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True, duration=1.0)
    y = librosa.util.fix_length(y, size=AUDIO_SAMPLES)
    harmonic = librosa.effects.harmonic(y)
    mel = librosa.feature.melspectrogram(
        y=harmonic, sr=SAMPLE_RATE, n_mels=128, n_fft=2048,
        hop_length=512, fmin=60, fmax=8000, power=2.0,
    )
    logmel = librosa.power_to_db(mel, ref=1.0).astype(np.float32)
    logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-6)
    chroma = librosa.feature.chroma_cqt(
        y=harmonic, sr=SAMPLE_RATE, n_chroma=12, hop_length=512,
    ).astype(np.float32)
    chroma = np.nan_to_num(chroma, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.from_numpy(logmel).unsqueeze(0), torch.from_numpy(chroma)


def preprocess_image_v2(path):
    with Image.open(path) as image:
        image = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).permute(2, 0, 1).contiguous()


def prepare_batch_v2(mel, chroma, image, device, training=False):
    """Transfer uint8/float16 dari RAM; normalisasi dan augmentasi terjadi di GPU."""
    mel = mel.to(device, non_blocking=True).float()
    chroma = chroma.to(device, non_blocking=True).float()
    image = image.to(device, non_blocking=True, memory_format=torch.channels_last)
    image = image.to(dtype=torch.float16 if device.type == "cuda" else torch.float32).div_(255.0)
    mean = image.new_tensor(_IMAGE_MEAN).view(1, 3, 1, 1)
    std = image.new_tensor(_IMAGE_STD).view(1, 3, 1, 1)
    image = image.sub_(mean).div_(std)
    if training:
        # Lebar dan posisi acak per sampel, semuanya operasi tensor device.
        for dim, maximum in ((2, 8), (3, 6)):
            length = mel.shape[dim]
            width = torch.randint(1, min(maximum, length) + 1, (len(mel),), device=device)
            start = (torch.rand(len(mel), device=device) * (length - width + 1)).long()
            apply = torch.rand(len(mel), device=device) < 0.5
            positions = torch.arange(length, device=device)[None, :]
            mask = apply[:, None] & (positions >= start[:, None]) & (positions < (start + width)[:, None])
            mel = mel.masked_fill(mask[:, None, :, None] if dim == 2 else mask[:, None, None, :], 0)
    return mel, chroma, image


class CachedMultimodalChordDataset(MultimodalChordDataset):
    """Pasangan identik V1, tetapi __getitem__ hanya indexing tensor preloaded."""

    def __init__(self, split, audio_rows, image_rows, label_map, audio_cache, image_cache, seed=SEED):
        super().__init__(split, audio_rows, image_rows, label_map, seed=seed)
        self.audio_cache = audio_cache
        self.image_cache = image_cache

    def __getitem__(self, index):
        audio_path, image_path, label = self.pairs[index]
        mel, chroma = self.audio_cache[str(audio_path)]
        return mel, chroma, self.image_cache[str(image_path)], label


def preload_v2(datasets, directory=REPORT_DIR_V2):
    """Cache audio tervalidasi dengan path/size/mtime dan gambar unik sekali di RAM."""
    directory.mkdir(parents=True, exist_ok=True)
    audio_paths = sorted({str(path) for data in datasets.values() for paths in data.audio.values() for path in paths})
    image_paths = sorted({str(path) for data in datasets.values() for paths in data.images.values() for path in paths})
    signatures = [(path, Path(path).stat().st_size, Path(path).stat().st_mtime_ns) for path in audio_paths]
    fingerprint = hashlib.sha256(json.dumps(signatures).encode("utf-8")).hexdigest()
    cache_path = directory / "audio_features_cache.pt"
    audio_cache = None
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cached.get("version") == 2 and cached.get("fingerprint") == fingerprint:
            audio_cache = {path: (cached["mel"][i], cached["chroma"][i]) for i, path in enumerate(audio_paths)}
            print(f"Cache audio V2 digunakan: {len(audio_cache)} klip", flush=True)
    if audio_cache is None:
        mels, chromas = [], []
        for index, path in enumerate(audio_paths, 1):
            mel, chroma = extract_audio_v2(path)
            mels.append(mel.half())
            chromas.append(chroma.half())
            if index % 100 == 0:
                print(f"Pre-cache audio: {index}/{len(audio_paths)}", flush=True)
        mel_tensor, chroma_tensor = torch.stack(mels), torch.stack(chromas)
        torch.save({"version": 2, "fingerprint": fingerprint, "mel": mel_tensor,
                    "chroma": chroma_tensor}, cache_path)
        if cache_path.stat().st_size >= 50 * 1024 * 1024:
            raise RuntimeError(f"Cache audio melebihi 50 MB: {cache_path}")
        audio_cache = {path: (mel_tensor[i], chroma_tensor[i]) for i, path in enumerate(audio_paths)}
        print(f"Cache audio ditulis: {cache_path.stat().st_size / 1048576:.1f} MB", flush=True)
    image_cache = {}
    for index, path in enumerate(image_paths, 1):
        image_cache[path] = preprocess_image_v2(path)
        if index % 500 == 0:
            print(f"Pre-load gambar: {index}/{len(image_paths)}", flush=True)
    print(f"Gambar dalam RAM: {len(image_cache)} ({len(image_cache) * 3 * 224 * 224 / 1048576:.1f} MB)", flush=True)
    return audio_cache, image_cache
