"""Inferensi live selaras realtime_demo.py dan cache V2; checkpoint dimuat sekali."""
import base64
import io
import threading
import time
from pathlib import Path

import librosa
import numpy as np
import torch
from PIL import Image

from benchmark_models import MobileNetV3_AudioCNN
from multimodal_dataset import AUDIO_SAMPLES, SAMPLE_RATE, prepare_batch_v2
from realtime_demo import (detect_strum_onset, extract_audio_live, has_visible_image,
                           is_polyphonic_strum, normalize_live_clip)
from backend.services.fret_service import EXCLUDED_MODEL_LABELS, label_map, resolve_model_target

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "TRAINING_REPORTS_AUGMENTED_AUDIO" / "best_mobilenetv3_audiocnn_aug.pt"


def decode_audio(data: str, sample_rate: int, max_seconds: float = 3) -> np.ndarray:
    if not 8000 <= sample_rate <= 96000 or len(data) > sample_rate * max_seconds * 4:
        raise ValueError("Format audio atau ukuran tidak valid")
    try:
        raw = base64.b64decode(data, validate=True)
    except Exception as exc:
        raise ValueError("Audio base64 tidak valid") from exc
    if len(raw) % 2 or len(raw) > sample_rate * max_seconds * 2:
        raise ValueError("Audio PCM16 mono melebihi batas")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def decode_image(data: str) -> Image.Image:
    if len(data) > 2_000_000:
        raise ValueError("Frame kamera terlalu besar")
    try:
        raw = base64.b64decode(data.split(",", 1)[-1], validate=True)
        image = Image.open(io.BytesIO(raw))
        if image.width * image.height > 4_000_000:
            raise ValueError("Resolusi kamera terlalu besar")
        return image.convert("RGB")
    except (OSError, ValueError) as exc:
        raise ValueError("Frame kamera tidak valid") from exc


class RollingAudioBuffer:
    """Riwayat 2 detik, selalu pada 22.050 Hz; dipisahkan per koneksi WebSocket."""
    def __init__(self):
        self.data = np.zeros(AUDIO_SAMPLES * 2, dtype=np.float32)
        self.total = 0

    def append(self, samples: np.ndarray, sample_rate: int):
        if sample_rate != SAMPLE_RATE:
            samples = librosa.resample(samples, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
        samples = np.asarray(samples, dtype=np.float32)
        n = len(samples)
        if not n:
            return
        if n >= len(self.data):
            samples = samples[-len(self.data):]
        self.data = np.roll(self.data, -len(samples))
        self.data[-len(samples):] = samples
        self.total += n

    def recent(self, seconds=1.0):
        count = round(SAMPLE_RATE * seconds)
        return self.data[-count:].copy() if self.total >= count else None


class MultimodalService:
    def __init__(self, checkpoint=CHECKPOINT):
        self.checkpoint = Path(checkpoint)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self.labels = [name for name, _ in sorted(label_map().items(), key=lambda item: item[1])]
        self._excluded_indices = [i for i, name in enumerate(self.labels) if name in EXCLUDED_MODEL_LABELS]

    @property
    def model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
                    if checkpoint.get("model_name") != "MobileNetV3_AudioCNN" or checkpoint.get("label_map") != label_map():
                        raise ValueError("Checkpoint tidak cocok dengan peta 39 label")
                    model = MobileNetV3_AudioCNN(num_classes=39, pretrained_image=False).to(self.device)
                    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
                    model.eval()
                    self._model = model
        return self._model

    def predict(self, samples: np.ndarray, image: Image.Image, target: str | None = None,
                require_strum=True, require_visual=True) -> dict:
        model_target = None
        if target is not None:
            try:
                model_target = resolve_model_target(target)
            except KeyError as exc:
                raise ValueError("Target akor tidak dikenal") from exc
        if len(samples) != AUDIO_SAMPLES or not np.isfinite(samples).all():
            raise ValueError("Butuh audio mono tepat 1 detik pada 22050 Hz")
        start = time.perf_counter()
        frame = np.asarray(image.convert("RGB"))
        if require_visual and not has_visible_image(frame):
            return {"status": "Gambar terlalu gelap/buram; arahkan kamera ke fretboard", "predicted_chord": None}
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        if rms < 0.012:
            return {"status": "Menunggu petikan (di bawah ambang noise)", "predicted_chord": None, "rms": rms}
        audio = normalize_live_clip(samples) if require_strum else samples
        mel, chroma = extract_audio_live(audio)
        if require_strum and not is_polyphonic_strum(chroma):
            return {"status": "Petik beberapa senar bersama-sama untuk membentuk akor", "predicted_chord": None, "rms": rms}
        # PIL resize bilinear identik preprocess_image_v2; tidak dicerminkan.
        image = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        visual = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).permute(2, 0, 1).contiguous()
        inputs = prepare_batch_v2(mel.unsqueeze(0), chroma.unsqueeze(0), visual.unsqueeze(0), self.device)
        with self._infer_lock, torch.inference_mode(), torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            logits = self.model(*inputs)
            probs = torch.softmax(logits.float(), dim=1)
            if self._excluded_indices:
                probs[:, self._excluded_indices] = 0.0
                total = probs.sum(dim=1, keepdim=True)
                probs = torch.where(total > 0, probs / total, probs)
            scores, indices = probs.topk(3, dim=1)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        top3 = [{"chord": self.labels[i], "confidence": float(score)}
                for score, i in zip(scores[0].cpu().tolist(), indices[0].cpu().tolist())]
        return {"status": "Prediksi siap", "predicted_chord": top3[0]["chord"],
                "confidence": top3[0]["confidence"], "top3_predictions": top3,
                "is_match": top3[0]["chord"] == model_target if model_target else None,
                "target_chord": target, "rms": rms, "inference_ms": round((time.perf_counter() - start) * 1000, 1)}
