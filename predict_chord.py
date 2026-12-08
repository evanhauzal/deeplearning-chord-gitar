"""Inferensi: python predict_chord.py path/audio.wav path/gambar.jpg --target A_maj"""

import argparse
import json
from pathlib import Path

import torch

from multimodal_dataset import (REPORT_DIR, REPORT_DIR_V2, extract_audio_v2,
                                prepare_batch_v2, preprocess_audio, preprocess_image, preprocess_image_v2)
from multimodal_model import MultimodalChordModel, MultimodalChordModelV2


def predict_chord(audio_path, image_path, target_chord=None, version="v1"):
    """Hasil dictionary siap dikonversi ke JSON; is_match hanya jika ada target."""
    if version not in ("v1", "v2"):
        raise ValueError("version harus v1 atau v2")
    directory = REPORT_DIR_V2 if version == "v2" else REPORT_DIR
    checkpoint_path = directory / ("best_multimodal_chord_model_v2.pt" if version == "v2" else "best_multimodal_chord_model.pt")
    map_path = directory / "label_map_39.json"
    if not checkpoint_path.is_file() or not map_path.is_file():
        raise FileNotFoundError(f"Model/peta label {version} belum ada: {directory}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label_map = json.loads(map_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint["label_map"] != label_map:
        raise ValueError("Peta label JSON tidak cocok dengan checkpoint")
    index_to_label = {index: label for label, index in label_map.items()}
    if target_chord is not None and target_chord not in label_map:
        raise ValueError(f"target_chord tidak terdaftar: {target_chord}")
    model = (MultimodalChordModelV2(num_classes=len(label_map), pretrained_image=False)
             if version == "v2" else MultimodalChordModel(num_classes=len(label_map), pretrained_image=False)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    if version == "v2":
        mel, chroma = extract_audio_v2(Path(audio_path))
        mel, chroma, image = prepare_batch_v2(mel.unsqueeze(0), chroma.unsqueeze(0),
                                               preprocess_image_v2(Path(image_path)).unsqueeze(0), device)
    else:
        audio = preprocess_audio(Path(audio_path)).unsqueeze(0).to(device)
        image = preprocess_image(Path(image_path)).unsqueeze(0).to(device)
    with torch.inference_mode():
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(mel, chroma, image) if version == "v2" else model(audio, image)
        probabilities = torch.softmax(logits.float(), dim=1)
    scores, indices = probabilities.topk(3, dim=1)
    top3 = [{"chord": index_to_label[int(i)], "confidence": float(score)}
            for score, i in zip(scores[0].cpu(), indices[0].cpu())]
    result = {"predicted_chord": top3[0]["chord"], "confidence": top3[0]["confidence"],
              "top3_predictions": top3}
    if target_chord is not None:
        result["is_match"] = result["predicted_chord"] == target_chord
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prediksi chord dari 1 detik audio + 1 gambar")
    parser.add_argument("audio_path")
    parser.add_argument("image_path")
    parser.add_argument("--target", default=None, help="Label yang diharapkan, contoh A_maj")
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    args = parser.parse_args()
    print(json.dumps(predict_chord(args.audio_path, args.image_path, args.target, args.version),
                     ensure_ascii=False, indent=2))
