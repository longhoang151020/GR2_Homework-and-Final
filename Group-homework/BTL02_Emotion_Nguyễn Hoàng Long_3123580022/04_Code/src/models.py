"""BTL02 - Nhận diện cảm xúc khuôn mặt trên FER2013 (môn Học sâu, ĐH Sài Gòn)

File: src/models.py
Người phụ trách: Hà Tuấn Duy (3123580006) - FaceCNN
                 Nguyễn Hoàng Long (3123580022) - FaceVGG, imagenet_state
Nội dung: Kiến trúc CNN cơ sở, VGG16 với đầu phân loại 7 lớp và nạp trọng số ImageNet.
"""
import os
from pathlib import Path
import torch
from torch import nn
from torchvision.models import VGG16_Weights
from torchvision.models.vgg import cfgs, make_layers
from common import LABELS, ROOT, sha256

IMAGENET_HASH = "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0"


# ---- Nguyễn Hoàng Long: CNN cơ sở cho TN01, TN02 ----
# 3 khối Conv-BN-ReLU-MaxPool (16, 32, 64 kênh), đầu phân loại 576 -> 96 -> 7.
class FaceCNN(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        for n_in, n_out, stride in ((1, 16, 2), (16, 32, 1), (32, 64, 1)):
            blocks.extend([nn.Conv2d(n_in, n_out, 3, stride, 1, bias=False),
                           nn.BatchNorm2d(n_out), nn.ReLU(), nn.MaxPool2d(2)])
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64*3*3, 96), nn.ReLU(),
                                        nn.Dropout(0.25), nn.Linear(96, len(LABELS)))

    def forward(self, images):
        return self.classifier(self.features(images))


# ---- Hà Tuấn Duy: VGG16 cho TN03, TN04 ----
# 13 lớp conv theo cấu hình "D" của torchvision, ảnh 48x48 còn 512x1x1 sau 5 lần pooling.
class FaceVGG(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = make_layers(cfgs["D"], batch_norm=False)
        for layer in self.features:
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(512, 256), nn.ReLU(),
                                        nn.Dropout(0.25), nn.Linear(256, 128), nn.ReLU(),
                                        nn.Linear(128, len(LABELS)))

    def forward(self, images):
        return self.classifier(self.features(images))


def imagenet_state():
    # Tìm vgg16-397923af.pth ở biến môi trường, thư mục data/ hoặc cache torch; không có thì tải về.
    filename = VGG16_Weights.IMAGENET1K_V1.url.rsplit("/", 1)[-1]
    inputs = [Path(os.environ["FER_VGG_WEIGHTS"])] if os.environ.get("FER_VGG_WEIGHTS") else []
    inputs += [ROOT / "data" / filename, ROOT.parent / "data/torch/hub/checkpoints" / filename,
               Path(torch.hub.get_dir()) / "checkpoints" / filename]
    path = next((p for p in inputs if p.is_file()), None)
    if path is None:
        return VGG16_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
    if sha256(path) != IMAGENET_HASH:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    return torch.load(path, map_location="cpu", weights_only=True)


def build(config, initial=True):
    # initial=False khi dựng lại mô hình để nạp best.pt (không cần tải ImageNet).
    if config["architecture"] == "cnn":
        model = FaceCNN()
    else:
        model = FaceVGG()
        if initial and config["initialization"] == "imagenet":
            weights = imagenet_state()
            backbone = {k.removeprefix("features."): v for k, v in weights.items() if k.startswith("features.")}
            model.features.load_state_dict(backbone, strict=True)
    return model.to(memory_format=torch.channels_last)
