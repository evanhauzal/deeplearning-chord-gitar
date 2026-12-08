"""CNN audio + MobileNetV3-Small ImageNet, late fusion 39 kelas."""

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class AudioBranch(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        channels = [1, 32, 64, 128, 256]
        for in_channels, out_channels in zip(channels[:-1], channels[1:]):
            blocks += [nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                       nn.BatchNorm2d(out_channels), nn.GELU(), nn.MaxPool2d(2)]
        self.network = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, audio):
        return self.network(audio)


class ImageBranch(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights)
        in_features = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Identity()
        self.project = nn.Sequential(nn.Linear(in_features, 256), nn.LayerNorm(256), nn.GELU())

    def forward(self, image):
        return self.project(self.backbone(image))


class MultimodalChordModel(nn.Module):
    def __init__(self, num_classes=39, pretrained_image=True, modality_dropout=0.15):
        super().__init__()
        self.audio_branch = AudioBranch()
        self.image_branch = ImageBranch(pretrained=pretrained_image)
        self.modality_dropout = modality_dropout
        self.fusion = nn.Sequential(
            nn.LayerNorm(512), nn.Dropout(0.3), nn.Linear(512, 256),
            nn.GELU(), nn.Linear(256, num_classes),
        )

    def forward(self, audio, image):
        a = self.audio_branch(audio)
        v = self.image_branch(image)
        if self.training and self.modality_dropout > 0:
            # Independen per sampel; hanya satu cabang dapat dimatikan.
            drop = torch.rand(a.shape[0], device=a.device)
            a = a * (drop >= self.modality_dropout / 2).unsqueeze(1)
            v = v * ((drop < self.modality_dropout / 2) |
                     (drop >= self.modality_dropout)).unsqueeze(1)
        return self.fusion(torch.cat([a, v], dim=1))


class ImageBranchV2(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights)
        in_features = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Identity()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        for parameter in self.backbone.features[-1].parameters():
            parameter.requires_grad_(True)
        self.project = nn.Sequential(
            nn.Linear(in_features, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.45),
        )

    def train(self, mode=True):
        super().train(mode)
        # BatchNorm frozen tidak boleh mengubah running stats di epoch training.
        if mode:
            self.backbone.eval()
            self.backbone.features[-1].train()
        return self

    def forward(self, image):
        return self.project(self.backbone(image))


class AudioBranchV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel_cnn = AudioBranch()
        self.chroma_cnn = nn.Sequential(
            nn.Conv1d(12, 64, 5, padding=2), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.project = nn.Sequential(nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.35))

    def forward(self, mel, chroma):
        return self.project(torch.cat((self.mel_cnn(mel), self.chroma_cnn(chroma)), dim=1))


class MultimodalChordModelV2(nn.Module):
    def __init__(self, num_classes=39, pretrained_image=True, modality_dropout=0.35):
        super().__init__()
        self.audio_branch = AudioBranchV2()
        self.image_branch = ImageBranchV2(pretrained=pretrained_image)
        self.modality_dropout = modality_dropout
        self.fusion = nn.Sequential(
            nn.LayerNorm(512), nn.Dropout(0.45), nn.Linear(512, 256),
            nn.GELU(), nn.Dropout(0.3), nn.Linear(256, num_classes),
        )

    def forward(self, mel, chroma, image):
        audio = self.audio_branch(mel, chroma)
        visual = self.image_branch(image)
        if self.training and self.modality_dropout:
            # P(drop salah satu modalitas)=0.35; tidak pernah menolkan keduanya.
            drop = torch.rand(len(audio), device=audio.device)
            audio = audio * (drop >= self.modality_dropout / 2).unsqueeze(1)
            visual = visual * ((drop < self.modality_dropout / 2) |
                               (drop >= self.modality_dropout)).unsqueeze(1)
        return self.fusion(torch.cat((audio, visual), dim=1))
