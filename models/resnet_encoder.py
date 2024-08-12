"""
ResNet Visual Feature Extractor
Author: Prabhash S

Extracts 2048-dim feature vectors from video frames
using pretrained ResNet-50 (CUDA-accelerated).
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import numpy as np
from typing import List

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ResNetEncoder(nn.Module):
    def __init__(self, model_name="resnet50", pretrained=True):
        super().__init__()
        backbone = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        )
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.feature_extractor.to(DEVICE)
        self.feature_extractor.eval()
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406],
                        std=[0.229,0.224,0.225]),
        ])
        self.output_dim = 2048
        print(f"ResNetEncoder: {model_name} | Device: {DEVICE}")

    def encode_single(self, frame: np.ndarray) -> torch.Tensor:
        x = self.transform(frame).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            feat = self.feature_extractor(x)
        return feat.squeeze()

    def encode_batch(self, frames: List[np.ndarray]) -> torch.Tensor:
        tensors = torch.stack([self.transform(f) for f in frames]).to(DEVICE)
        with torch.no_grad():
            feats = self.feature_extractor(tensors)
        return feats.squeeze(-1).squeeze(-1)


if __name__ == "__main__":
    encoder = ResNetEncoder("resnet50")
    frames  = [np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
               for _ in range(8)]
    feats   = encoder.encode_batch(frames)
    print(f"Input : 8 frames (224, 224, 3)")
    print(f"Output: {feats.shape}")
