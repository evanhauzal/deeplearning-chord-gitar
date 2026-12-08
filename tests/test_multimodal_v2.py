import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from multimodal_dataset import CachedMultimodalChordDataset, MultimodalChordDataset, prepare_batch_v2, preload_v2
from multimodal_model import MultimodalChordModelV2


class V2Tests(unittest.TestCase):
    def test_preloaded_getitem_never_extracts(self):
        with tempfile.TemporaryDirectory() as temp:
            audio = Path(temp) / "clip.wav"
            image = Path(temp) / "image.png"
            audio.touch()
            image.touch()
            rows_a = [{"split": "train", "chord_label_aligned": "A_maj", "file_path": audio}]
            rows_i = [{"split": "train", "chord_label_aligned": "A_maj", "file_path": image}]
            mel = torch.ones(1, 128, 44)
            chroma = torch.ones(12, 44)
            img = torch.zeros(3, 224, 224, dtype=torch.uint8)
            dataset = CachedMultimodalChordDataset("train", rows_a, rows_i, {"A_maj": 0},
                                                    {str(audio): (mel, chroma)}, {str(image): img})
            with patch("multimodal_dataset.librosa.load", side_effect=AssertionError("librosa called")):
                result = dataset[0]
            self.assertEqual(result[0].shape, (1, 128, 44))
            self.assertEqual(result[2].dtype, torch.uint8)
            original = MultimodalChordDataset("train", rows_a, rows_i, {"A_maj": 0})
            self.assertEqual(dataset.pairs, original.pairs)

    def test_preload_disk_cache_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            audio = Path(temp) / "clip.wav"
            image = Path(temp) / "image.png"
            audio.touch()
            image.touch()
            rows_a = [{"split": "train", "chord_label_aligned": "A_maj", "file_path": audio}]
            rows_i = [{"split": "train", "chord_label_aligned": "A_maj", "file_path": image}]
            dataset = MultimodalChordDataset("train", rows_a, rows_i, {"A_maj": 0})
            with patch("multimodal_dataset.extract_audio_v2", return_value=(torch.ones(1, 128, 44),
                    torch.ones(12, 44))) as extract, patch("multimodal_dataset.preprocess_image_v2",
                    return_value=torch.zeros(3, 224, 224, dtype=torch.uint8)):
                first, _ = preload_v2({"train": dataset}, Path(temp) / "reports")
                second, _ = preload_v2({"train": dataset}, Path(temp) / "reports")
            self.assertEqual(extract.call_count, 1)
            self.assertTrue(torch.equal(first[str(audio)][0], second[str(audio)][0]))

    def test_gpu_preprocessing_and_model(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mel, chroma, img = prepare_batch_v2(
            torch.rand(2, 1, 128, 44).half(), torch.rand(2, 12, 44).half(),
            torch.randint(0, 255, (2, 3, 224, 224), dtype=torch.uint8), device, training=True)
        self.assertEqual(img.device.type, device.type)
        self.assertEqual(img.dtype, torch.float16 if device.type == "cuda" else torch.float32)
        model = MultimodalChordModelV2(pretrained_image=False).to(device)
        model.train()
        self.assertFalse(any(p.requires_grad for p in model.image_branch.backbone.features[0].parameters()))
        self.assertTrue(any(p.requires_grad for p in model.image_branch.backbone.features[-1].parameters()))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(mel, chroma, img)
            loss = logits.square().mean()
        loss.backward()
        self.assertEqual(tuple(logits.shape), (2, 39))


if __name__ == "__main__":
    unittest.main()
