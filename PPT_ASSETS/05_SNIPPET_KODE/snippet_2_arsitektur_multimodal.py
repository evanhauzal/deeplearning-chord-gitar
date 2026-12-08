import torch
from torch import nn
from multimodal_model import AudioBranchV2, ImageBranchV2
class MobileNetV3_AudioCNN(nn.Module):
    def __init__(self, num_classes=39, pretrained_image=True):
        super().__init__()
        self.audio_branch = AudioBranchV2()
        self.image_branch = ImageBranchV2(pretrained=pretrained_image)
        self.modality_dropout = 0.35
        self.fusion = nn.Sequential(nn.LayerNorm(512), nn.Dropout(0.45),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes))
    def forward(self, mel, chroma, image):
        audio = self.audio_branch(mel, chroma)
        visual = self.image_branch(image)
        if self.training and self.modality_dropout:
            drop = torch.rand(len(audio), device=audio.device)
            audio = audio * (drop >= self.modality_dropout / 2).unsqueeze(1)
            visual = visual * ((drop < self.modality_dropout / 2) | (drop >= self.modality_dropout)).unsqueeze(1)
        return self.fusion(torch.cat((audio, visual), dim=1))
