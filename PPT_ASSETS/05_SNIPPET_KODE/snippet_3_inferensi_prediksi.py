# Cuplikan predict_chord.py (V2); model, device, dan label_map sudah dimuat.
from pathlib import Path
import torch
from multimodal_dataset import extract_audio_v2, prepare_batch_v2, preprocess_image_v2

def predict_v2(audio_path, image_path, target_chord, model, device, label_map):
    index_to_label = {index: label for label, index in label_map.items()}
    if target_chord is not None and target_chord not in label_map:
        raise ValueError(f'target_chord tidak terdaftar: {target_chord}')
    mel, chroma = extract_audio_v2(Path(audio_path))
    mel, chroma, image = prepare_batch_v2(mel.unsqueeze(0), chroma.unsqueeze(0),
        preprocess_image_v2(Path(image_path)).unsqueeze(0), device)
    with torch.inference_mode():
        logits = model(mel, chroma, image)
        probabilities = torch.softmax(logits.float(), dim=1)
    scores, indices = probabilities.topk(3, dim=1)
    top3 = [{'chord': index_to_label[int(i)], 'confidence': float(s)}
            for s, i in zip(scores[0].cpu(), indices[0].cpu())]
    return {'predicted_chord': top3[0]['chord'], 'top3_predictions': top3,
            'is_match': top3[0]['chord'] == target_chord if target_chord else None}
