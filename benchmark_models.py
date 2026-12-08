"""Tiga arsitektur chord 39 kelas; input dan protokol augmentasi identik V2."""

import torch
from torch import nn
from torchvision.models import (
    EfficientNet_B0_Weights, ResNet18_Weights, efficientnet_b0, resnet18,
)

from multimodal_model import AudioBranchV2, MultimodalChordModelV2


class MobileNetV3_AudioCNN(MultimodalChordModelV2):
    """Howard et al. (2019), Searching for MobileNetV3; setara arsitektur V2."""


class ResNetImageBranch(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone.fc = nn.Identity()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        for parameter in self.backbone.layer4.parameters():
            parameter.requires_grad_(True)
        self.project = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.45))

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.backbone.eval()
            self.backbone.layer4.train()
        return self

    def forward(self, image):
        return self.project(self.backbone(image))


class ResNetAudioBranch(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        original = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(1, original.out_channels, kernel_size=original.kernel_size,
                                        stride=original.stride, padding=original.padding, bias=False)
        if pretrained:
            with torch.no_grad():
                self.backbone.conv1.weight.copy_(original.weight.mean(dim=1, keepdim=True))
        self.backbone.fc = nn.Identity()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        for parameter in self.backbone.layer4.parameters():
            parameter.requires_grad_(True)
        # Chroma branch and projection identical to model 1, except mel dim 512.
        template = AudioBranchV2()
        self.chroma_cnn = template.chroma_cnn
        self.project = nn.Sequential(nn.Linear(640, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.35))

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.backbone.eval()
            self.backbone.layer4.train()
        return self

    def forward(self, mel, chroma):
        features = torch.cat((self.backbone(mel), self.chroma_cnn(chroma)), dim=1)
        return self.project(features)


class ResNet18_Symmetric_Multimodal(MultimodalChordModelV2):
    """He et al. (2016), Deep Residual Learning for Image Recognition."""

    def __init__(self, num_classes=39, pretrained_image=True, modality_dropout=0.35):
        super().__init__(num_classes, pretrained_image=False, modality_dropout=modality_dropout)
        self.image_branch = ResNetImageBranch(pretrained=pretrained_image)
        self.audio_branch = ResNetAudioBranch(pretrained=pretrained_image)


class EfficientNetImageBranch(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        for block in self.backbone.features[-2:]:
            for parameter in block.parameters():
                parameter.requires_grad_(True)
        self.project = nn.Sequential(nn.Linear(in_features, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.45))

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.backbone.eval()
            for block in self.backbone.features[-2:]:
                block.train()
        return self

    def forward(self, image):
        return self.project(self.backbone(image))


class EfficientNetB0_GatedAttention_Multimodal(MultimodalChordModelV2):
    """Tan & Le (2019), EfficientNet; gate terinspirasi Arevalo et al. (2017), GMU."""

    def __init__(self, num_classes=39, pretrained_image=True, modality_dropout=0.35):
        super().__init__(num_classes, pretrained_image=False, modality_dropout=modality_dropout)
        self.image_branch = EfficientNetImageBranch(pretrained=pretrained_image)
        # Gate per fitur dari dua modalitas, bukan attention antar token/spasial.
        self.gate = nn.Sequential(nn.Linear(512, 256), nn.Sigmoid())

    def forward(self, mel, chroma, image):
        audio = self.audio_branch(mel, chroma)
        visual = self.image_branch(image)
        if self.training and self.modality_dropout:
            drop = torch.rand(len(audio), device=audio.device)
            audio = audio * (drop >= self.modality_dropout / 2).unsqueeze(1)
            visual = visual * ((drop < self.modality_dropout / 2) |
                               (drop >= self.modality_dropout)).unsqueeze(1)
        alpha = self.gate(torch.cat((audio, visual), dim=1))
        # Menjaga input fusion 512-d; kontribusi audio/gambar ditentukan gate sigmoid.
        fused = torch.cat((2 * alpha * audio, 2 * (1 - alpha) * visual), dim=1)
        return self.fusion(fused)


MODEL_SPECS = (
    ("MobileNetV3_AudioCNN", MobileNetV3_AudioCNN, "model1_mobilenetv3_best.pt",
     "Howard et al. (2019), Searching for MobileNetV3"),
    ("ResNet18_Symmetric_Multimodal", ResNet18_Symmetric_Multimodal, "model2_resnet18_best.pt",
     "He et al. (2016), Deep Residual Learning for Image Recognition"),
    ("EfficientNetB0_GatedAttention_Multimodal", EfficientNetB0_GatedAttention_Multimodal,
     "model3_efficientnet_gated_best.pt",
     "Tan & Le (2019), EfficientNet; Arevalo et al. (2017), Gated Multimodal Units"),
)
