"""Demo webcam + mikrofon untuk checkpoint benchmark MobileNetV3_AudioCNN.

Jalankan: python realtime_demo.py  (tekan q untuk keluar)
Uji tanpa kamera/mikrofon: python realtime_demo.py --self-test
"""

import argparse
import json
import queue
import threading
import time
from pathlib import Path

import cv2
import librosa
import numpy as np
import sounddevice as sd
import torch
from PIL import Image

from benchmark_models import MobileNetV3_AudioCNN
from multimodal_dataset import AUDIO_SAMPLES, SAMPLE_RATE, prepare_batch_v2


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "BENCHMARK_3_MODELS" / "model1_mobilenetv3_best.pt"


class RollingAudio:
    """Riwayat 2 detik untuk mengambil cuplikan 1 detik sejak onset genjrengan."""

    def __init__(self):
        self.samples = np.zeros(2 * AUDIO_SAMPLES, dtype=np.float32)
        self.position = 0
        self.total = 0
        self.lock = threading.Lock()
        self.error = None

    def callback(self, indata, frames, time_info, status):
        if status:
            self.error = str(status)
        original_frames = frames
        capacity = len(self.samples)
        if frames >= capacity:
            frames = capacity
        chunk = indata[-frames:, 0]
        with self.lock:
            self.position = (self.position + original_frames - frames) % capacity
            first = min(frames, capacity - self.position)
            self.samples[self.position:self.position + first] = chunk[:first]
            self.samples[:frames - first] = chunk[first:]
            self.position = (self.position + frames) % capacity
            self.total += original_frames

    def window(self, start):
        """Ambil 1 detik sejak nomor sampel absolut start bila sudah tersedia."""
        with self.lock:
            if start < max(0, self.total - len(self.samples)) or start + AUDIO_SAMPLES > self.total:
                return None
            begin = start % len(self.samples)
            end = begin + AUDIO_SAMPLES
            if end <= len(self.samples):
                return self.samples[begin:end].copy()
            return np.concatenate((self.samples[begin:], self.samples[:end - len(self.samples)]))

    def snapshot(self):
        with self.lock:
            total = self.total
        return self.window(total - AUDIO_SAMPLES), total


def detect_strum_onset(samples, threshold, interval):
    """Cari kenaikan energi mendadak + bunyi bertahan pada interval terbaru.

    Hanya pemicu (bukan label): verifikasi banyak nada dilakukan setelah klip
    genjrengan lengkap diambil. Tidak mengubah fitur input model.
    """
    if samples is None:
        return None
    hop = round(0.01 * SAMPLE_RATE)
    before = round(0.03 * SAMPLE_RATE)
    attack = round(0.05 * SAMPLE_RATE)
    sustain = round(0.14 * SAMPLE_RATE)
    first = max(before, AUDIO_SAMPLES - round((interval + 0.15) * SAMPLE_RATE))
    last = AUDIO_SAMPLES - sustain
    power = np.r_[0.0, np.cumsum(samples.astype(np.float64) ** 2)]
    for pos in range(first, last, hop):
        baseline = np.sqrt((power[pos] - power[pos - before]) / before)
        onset = np.sqrt((power[pos + attack] - power[pos]) / attack)
        tail = np.sqrt((power[pos + sustain] - power[pos + attack]) / (sustain - attack))
        if (onset >= threshold * 1.5 and onset >= 2.5 * max(baseline, 1e-5)
                and onset - baseline >= threshold and tail >= threshold * 0.6):
            return pos
    return None


def is_polyphonic_strum(chroma, min_pitch_classes=3, ratio=0.12):
    """Heuristik nada aktif; rasio 0.12 mengakomodasi genjrengan GuitarSet."""
    average = chroma.float().numpy()[:, 8:38].mean(axis=1)
    peak = float(average.max())
    return peak > 0 and np.count_nonzero(average >= ratio * peak) >= min_pitch_classes


def normalize_live_clip(samples):
    """Samakan peak 0.95 dan pembulatan PCM16 dengan process_audio_stage1.emit."""
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-4:
        raise ValueError("Klip genjrengan terlalu hening")
    pcm = np.clip(np.rint(samples.astype(np.float64) * (0.95 / peak) * 32768),
                  -32768, 32767).astype(np.int16)
    return (pcm.astype(np.float32) / 32768).copy()


def extract_audio_live(samples):
    """Padanan extract_audio_v2: y sudah mono, 22050 Hz, tepat 1 detik.

    Cache V2 menyimpan fitur sebagai float16; prepare_batch_v2 mengubahnya
    kembali ke float32 saat validasi/uji. Jangan normalisasi chroma.
    """
    if samples.shape != (AUDIO_SAMPLES,):
        raise ValueError(f"Audio harus {(AUDIO_SAMPLES,)}, diperoleh {samples.shape}")
    y = librosa.util.fix_length(samples.astype(np.float32, copy=False), size=AUDIO_SAMPLES)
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
    if logmel.shape != (128, 44) or chroma.shape != (12, 44):
        raise RuntimeError(f"Dimensi audio tak cocok: mel={logmel.shape}, chroma={chroma.shape}")
    return torch.from_numpy(logmel).unsqueeze(0).half(), torch.from_numpy(chroma).half()


def preprocess_frame(frame):
    """Padanan preprocess_image_v2, tanpa flip/mirror dan tanpa interpolasi cv2."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).permute(2, 0, 1).contiguous()


def has_visible_image(frame):
    """Tolak frame kosong, sangat gelap/terang, atau buram; BUKAN detektor gitar.

    Resize cv2 di sini hanya untuk cek kualitas, bukan untuk input model.
    """
    if frame is None or frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3:
        return False
    small = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    mean = float(gray.mean())
    if not 20 <= mean <= 245 or float(gray.std()) < 12:
        return False
    return np.count_nonzero(cv2.Canny(gray, 50, 150)) >= int(0.015 * gray.size)


def load_model(checkpoint_path, device):
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_name") != "MobileNetV3_AudioCNN":
        raise ValueError("Checkpoint bukan MobileNetV3_AudioCNN benchmark")
    label_path = checkpoint_path.parent / "label_map_39.json"
    label_map = json.loads(label_path.read_text(encoding="utf-8"))
    if (checkpoint.get("label_map") != label_map or len(label_map) != 39
            or set(label_map.values()) != set(range(39))
            or list(label_map) != sorted(label_map)):
        raise ValueError("Urutan 39 kelas JSON tidak cocok dengan checkpoint/metadata benchmark")
    index_to_label = [None] * 39
    for label, index in label_map.items():
        index_to_label[index] = label
    model = MobileNetV3_AudioCNN(num_classes=39, pretrained_image=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    print(f"Checkpoint: {checkpoint_path} (epoch {checkpoint['epoch']}); device: {device}")
    return model, index_to_label


def infer(model, labels, samples, frame, device, require_strum=False,
          min_pitch_classes=3, require_visual=True):
    start = time.perf_counter()
    if require_visual and not has_visible_image(frame):
        return None, (time.perf_counter() - start) * 1000, "Gambar kosong/tidak jelas; arahkan ke gitar"
    if require_strum:
        samples = normalize_live_clip(samples)
    mel, chroma = extract_audio_live(samples)
    if require_strum and not is_polyphonic_strum(chroma, min_pitch_classes):
        return None, (time.perf_counter() - start) * 1000, "Belum genjrengan; coba lagi"
    image = preprocess_frame(frame)
    inputs = prepare_batch_v2(mel.unsqueeze(0), chroma.unsqueeze(0), image.unsqueeze(0), device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        logits = model(*inputs)
        probabilities = torch.softmax(logits.float(), dim=1)
        scores, indices = probabilities.topk(3, dim=1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    top3 = [(labels[i], score * 100) for i, score in
            zip(indices[0].cpu().tolist(), scores[0].cpu().tolist())]
    return top3, (time.perf_counter() - start) * 1000, None


def draw_overlay(frame, rms, threshold, top3, latency, status):
    h, w = frame.shape[:2]
    panel_height = min(h, 255)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_height), (16, 16, 16), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    def line(text, y, color=(255, 255, 255), scale=0.58):
        if y < h:
            cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, 2, cv2.LINE_AA)

    line("MobileNetV3_AudioCNN | q: keluar", 26, (180, 220, 255))
    if top3 is None:
        line(status, 58, (0, 220, 255))
    else:
        line(f"Top-1: {top3[0][0]}  {top3[0][1]:.1f}%", 58, (80, 255, 80), 0.72)
        line("Top-3 Chord:", 88)
        for rank, (label, score) in enumerate(top3, 1):
            line(f"{rank}. {label}  {score:.1f}%", 88 + rank * 25)
    line(f"Volume RMS: {rms:.4f}  (ambang {threshold:.4f})", 195)
    x0, x1 = 12, max(13, min(w - 12, 240))
    cv2.rectangle(frame, (x0, 203), (x1, 216), (160, 160, 160), 1)
    level = min(1.0, rms / max(threshold * 5, 1e-6))
    cv2.rectangle(frame, (x0 + 1, 204), (x0 + 1 + int((x1 - x0 - 2) * level), 215),
                  (70, 210, 80), -1)
    line(f"Inferensi: {latency:.0f} ms (fitur + model)" if latency is not None else
         "Inferensi: -- ms", 245)


def self_test(model, labels, device):
    t = np.arange(AUDIO_SAMPLES, dtype=np.float32) / SAMPLE_RATE
    audio = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    mel, chroma = extract_audio_live(audio)
    image = preprocess_frame(frame)
    inputs = prepare_batch_v2(mel.unsqueeze(0), chroma.unsqueeze(0), image.unsqueeze(0), device)
    assert tuple(inputs[0].shape) == (1, 1, 128, 44)
    assert tuple(inputs[1].shape) == (1, 12, 44)
    assert tuple(inputs[2].shape) == (1, 3, 224, 224)
    assert len(labels) == 39
    assert not is_polyphonic_strum(chroma), "Satu nada dummy tidak boleh dianggap genjrengan"
    assert not has_visible_image(frame)
    rejected, _, reason = infer(model, labels, audio, frame, device)
    assert rejected is None and "Gambar" in reason
    # Periksa bentuk output model terpisah: dummy hitam tidak boleh lolos gerbang demo.
    top3, elapsed, _ = infer(model, labels, audio, frame, device, require_visual=False)
    assert len(top3) == 3
    print(f"Self-test OK: {[tuple(tensor.shape) for tensor in inputs]}; "
          f"Top-3 dummy={top3}; {elapsed:.0f} ms")


def run_demo(model, labels, device, camera_index, mic, interval, threshold, min_pitch_classes):
    audio = RollingAudio()
    jobs = queue.Queue(maxsize=1)
    results = {"generation": 0, "top3": None, "latency": None, "error": None,
               "status": "Menunggu genjrengan gitar..."}
    result_lock = threading.Lock()

    def worker():
        while True:
            job = jobs.get()
            if job is None:
                break
            generation, samples, frame = job
            try:
                top3, latency, reason = infer(model, labels, samples, frame, device,
                                               require_strum=True, min_pitch_classes=min_pitch_classes)
                with result_lock:
                    if results["generation"] == generation:
                        results.update(top3=top3, latency=latency, status=reason or "")
            except Exception as exc:
                with result_lock:
                    results["error"] = exc
                break

    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Tidak bisa membuka kamera {camera_index}")
    thread = threading.Thread(target=worker, name="chord-inference", daemon=True)
    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=1024, device=mic, callback=audio.callback):
            thread.start()
            next_update = time.monotonic()
            rms = 0.0
            pending = None
            last_onset = -AUDIO_SAMPLES
            was_visible = True
            visible_since_sample = 0
            while True:
                ok, frame = camera.read()  # frame asli: tidak ada cv2.flip
                if not ok:
                    raise RuntimeError("Pembacaan webcam gagal")
                visible = has_visible_image(frame)
                if not visible:
                    pending = None
                    if was_visible:
                        with result_lock:
                            results["generation"] += 1  # buang hasil worker dari frame lama
                            results.update(top3=None, latency=None,
                                           status="Gambar kosong/tidak jelas; arahkan ke gitar")
                elif not was_visible:
                    _, visible_since_sample = audio.snapshot()
                    with result_lock:
                        results.update(top3=None, latency=None,
                                       status="Menunggu genjrengan gitar...")
                was_visible = visible
                now = time.monotonic()
                if now >= next_update:
                    next_update = now + interval
                    recent, total = audio.snapshot()
                    rms = float(np.sqrt(np.mean(recent.astype(np.float64) ** 2))) if recent is not None else 0.0
                    if visible and pending is None and total - last_onset >= AUDIO_SAMPLES:
                        onset = detect_strum_onset(recent, threshold, interval)
                        if (onset is not None and
                                total - AUDIO_SAMPLES + onset >= visible_since_sample):
                            last_onset = total - AUDIO_SAMPLES + onset
                            pending = max(0, last_onset - round(0.03 * SAMPLE_RATE))
                            with result_lock:
                                results["generation"] += 1
                                results.update(top3=None, latency=None,
                                               status="Merekam 1 detik genjrengan...")
                    if visible and pending is not None and total >= pending + AUDIO_SAMPLES:
                        clip = audio.window(pending)
                        pending = None
                        if clip is not None:
                            with result_lock:
                                generation = results["generation"]
                                results["status"] = "Memproses genjrengan..."
                            try:
                                jobs.put_nowait((generation, clip, frame.copy()))
                            except queue.Full:
                                # Simpan hanya genjrengan terbaru bila worker sibuk.
                                jobs.get_nowait()
                                jobs.put_nowait((generation, clip, frame.copy()))
                    if (visible and pending is None and rms < threshold
                            and total - last_onset > 2 * AUDIO_SAMPLES):
                        with result_lock:
                            if results["status"] != "Menunggu genjrengan gitar...":
                                results["generation"] += 1
                                results.update(top3=None, latency=None,
                                               status="Menunggu genjrengan gitar...")
                with result_lock:
                    if results["error"] is not None:
                        raise RuntimeError("Inferensi gagal") from results["error"]
                    top3, latency, status = results["top3"], results["latency"], results["status"]
                draw_overlay(frame, rms, threshold, top3, latency, status)
                cv2.imshow("Demo Chord Gitar Multimodal", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if thread.is_alive():
            try:
                jobs.put_nowait(None)
            except queue.Full:
                jobs.get_nowait()
                jobs.put_nowait(None)
            thread.join()  # tunggu inferensi aktif sebelum keluar
    if audio.error:
        print(f"Status mikrofon terakhir: {audio.error}")


def main():
    parser = argparse.ArgumentParser(description="Prediksi chord gitar webcam + mikrofon")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--mic", default=None, help="Nama/index input sounddevice (default: mikrofon sistem)")
    parser.add_argument("--interval", type=float, default=0.4, help="Detik antar update (0.3-0.5)")
    parser.add_argument("--rms-threshold", type=float, default=0.012,
                        help="Ambang energi onset skala amplitudo 0-1; sesuaikan menurut mikrofon")
    parser.add_argument("--min-pitch-classes", type=int, default=3,
                        help="Minimal kelas nada aktif untuk menerima genjrengan (default: 3)")
    parser.add_argument("--self-test", action="store_true", help="Cek tensor & checkpoint tanpa perangkat")
    args = parser.parse_args()
    if not 0.3 <= args.interval <= 0.5 or not 0 < args.rms_threshold < 1 or not 2 <= args.min_pitch_classes <= 12:
        parser.error("--interval harus 0.3-0.5, --rms-threshold antara 0 dan 1, "
                     "--min-pitch-classes antara 2 dan 12")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, labels = load_model(args.checkpoint, device)
    if args.self_test:
        self_test(model, labels, device)
    else:
        mic = int(args.mic) if args.mic is not None and args.mic.isdecimal() else args.mic
        run_demo(model, labels, device, args.camera, mic, args.interval,
                 args.rms_threshold, args.min_pitch_classes)


if __name__ == "__main__":
    main()
