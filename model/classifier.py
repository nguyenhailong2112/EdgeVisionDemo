"""
EdgeVision V2 - Classifier
Backbone : MobileNetV3-Small (pretrained ImageNet, frozen by default)
Head     : Linear probe — Flatten → Linear(576 → N)
           Đơn giản nhất, generalize tốt nhất với ít data.
           Gradient flow được verify — không hidden layer, không dropout.
"""

import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path
import torch.nn.functional as F

class CosineLinear(nn.Module):
    def __init__(self, feat_dim, num_classes, scale=10.0):
        super().__init__()
        self.num_classes = num_classes  # ← thêm dòng này
        self.weight = nn.Parameter(torch.randn(num_classes, feat_dim))
        self.scale = scale
    def forward(self, x):
        x = F.normalize(x, dim=1)
        w = F.normalize(self.weight, dim=1)
        return torch.matmul(x, w.t()) * self.scale

class EdgeClassifier(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()

        # ── Backbone ──
        base = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        )
        self.backbone = base.features
        self.avgpool  = base.avgpool  # AdaptiveAvgPool2d(1, 1)
        self.FEAT_DIM = 576

        # ── Head: Linear probe ──
        # Đơn giản nhất — backbone pretrained đã extract features tốt rồi
        # Head chỉ cần học decision boundary → không cần hidden layer
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.FEAT_DIM, num_classes),
        )

        # Default: freeze backbone
        self.freeze_backbone()

    # ─── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.avgpool(x)
        x = self.head(x)
        return x

    # ─── Freeze / Unfreeze ─────────────────────────────────────────────────────

    def freeze_backbone(self):
        """Freeze toàn bộ backbone — chỉ train HEAD."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self, from_layer: int = 0):
        """
        Unfreeze backbone từ layer N trở đi.
        MobileNetV3-Small: 13 layers (0–12)
          from_layer=0  → unfreeze toàn bộ backbone
          from_layer=10 → chỉ unfreeze 3 layer cuối
        """
        for i, layer in enumerate(self.backbone):
            for param in layer.parameters():
                param.requires_grad = (i >= from_layer)

    def unfreeze_all(self):
        """Unfreeze toàn bộ model."""
        for param in self.parameters():
            param.requires_grad = True

    # ─── Head replacement ──────────────────────────────────────────────────────

    def replace_head(self, num_classes: int):
        """
        Thay head khi đổi số class.
        Backbone weight giữ nguyên hoàn toàn.
        """
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.FEAT_DIM, num_classes),
        )

    # ─── Info ──────────────────────────────────────────────────────────────────

    def print_params(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen    = total - trainable
        print(f"  Total     : {total:>10,}")
        print(f"  Trainable : {trainable:>10,}  ({trainable/total*100:.1f}%)")
        print(f"  Frozen    : {frozen:>10,}  ({frozen/total*100:.1f}%)")

    # ─── Save / Load ───────────────────────────────────────────────────────────
    # def save(self, path: str, class_names: list, meta: dict = None):
    #     """Save model + class_names + meta vào 1 file."""
    #     torch.save({
    #         "state_dict" : self.state_dict(),
    #         "num_classes": self.head[-1].out_features,
    #         "class_names": class_names,
    #         "meta"       : meta or {},
    #     }, path)

    def save(self, path: str, class_names: list, meta: dict = None):
        # Lấy num_classes linh hoạt — hỗ trợ cả Linear lẫn CosineLinear
        last_layer = self.head[-1]
        if hasattr(last_layer, 'out_features'):
            num_classes = last_layer.out_features          # Linear
        elif hasattr(last_layer, 'num_classes'):
            num_classes = last_layer.num_classes           # CosineLinear
        else:
            num_classes = len(class_names)                 # fallback

        torch.save({
            "state_dict" : self.state_dict(),
            "num_classes": num_classes,
            "class_names": class_names,
            "meta"       : meta or {},
        }, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu"):
        """
        Load model từ file.
        Trả về (model, class_names).
        """
        payload     = torch.load(path, map_location=device, weights_only=False)
        num_classes = payload["num_classes"]
        class_names = payload["class_names"]

        model = cls(num_classes=num_classes)
        missing, unexpected = model.load_state_dict(payload["state_dict"], strict=True)

        if missing:
            raise RuntimeError(f"Missing keys khi load model: {missing}")
        if unexpected:
            raise RuntimeError(f"Unexpected keys khi load model: {unexpected}")

        model.to(device)
        model.eval()
        return model, class_names
