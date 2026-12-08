import unittest

import torch

from benchmark_models import MODEL_SPECS
from multimodal_dataset import prepare_batch_v2


class BenchmarkArchitectureTests(unittest.TestCase):
    def test_identical_inputs_and_frozen_stems(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mel, chroma, image = prepare_batch_v2(
            torch.randn(2, 1, 128, 44).half(), torch.rand(2, 12, 44).half(),
            torch.randint(0, 256, (2, 3, 224, 224), dtype=torch.uint8), device)
        for name, factory, _, _ in MODEL_SPECS:
            with self.subTest(model=name):
                model = factory(pretrained_image=False).to(device)
                self.assertEqual(model.modality_dropout, 0.35)
                self.assertTrue(any(p.requires_grad for p in model.image_branch.backbone.parameters()))
                self.assertTrue(any(not p.requires_grad for p in model.image_branch.backbone.parameters()))
                model.eval()
                with torch.inference_mode(), torch.amp.autocast(
                        "cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    logits = model(mel, chroma, image)
                self.assertEqual(tuple(logits.shape), (2, 39))
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
