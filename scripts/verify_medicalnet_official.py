#!/usr/bin/env python3
"""Phase P1-A Verification: Compare our corrected MedicalNet ResNet-10 backbone
feature-for-feature against Tencent/MedicalNet official models/resnet.py (SHA 20f76aaab5).
"""
import hashlib, os, urllib.request
import torch
import torch.nn as nn

OFFICIAL_URL = "https://raw.githubusercontent.com/Tencent/MedicalNet/20f76aaab5cac8056eaf50b79ed97c09dbfbd3bd/models/resnet.py"
ROOT = "/home/digilab/Documents/testing/aiim-cochlear-dose-regression"
REF_PY = os.path.join(ROOT, "scripts", "_official_medicalnet_resnet.py")
CKPT = os.path.join(ROOT, "pretrained", "resnet_10_23dataset.pth")

if not os.path.exists(REF_PY):
    urllib.request.urlretrieve(OFFICIAL_URL, REF_PY)

import importlib.util
spec = importlib.util.spec_from_file_location("official_resnet", REF_PY)
official_resnet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official_resnet)


class Med3DResNet10Official(nn.Module):
    """Corrected MedicalNet ResNet-10 matching official Tencent/MedicalNet (layer3 stride=1, dilation=2; layer4 stride=1, dilation=4)."""
    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv3d(1, 64, kernel_size=7, stride=(2, 2, 2), padding=(3, 3, 3), bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(3, 3, 3), stride=2, padding=1)
        self.layer1 = self._make_layer(official_resnet.BasicBlock, 64, 1, shortcut_type="B", stride=1, dilation=1)
        self.layer2 = self._make_layer(official_resnet.BasicBlock, 128, 1, shortcut_type="B", stride=2, dilation=1)
        self.layer3 = self._make_layer(official_resnet.BasicBlock, 256, 1, shortcut_type="B", stride=1, dilation=2)
        self.layer4 = self._make_layer(official_resnet.BasicBlock, 512, 1, shortcut_type="B", stride=1, dilation=4)

    def _make_layer(self, block, planes, blocks, shortcut_type, stride=1, dilation=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride=stride, dilation=dilation, downsample=downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, dilation=dilation))
        return nn.Sequential(*layers)

    def forward_feats(self, x):
        h = self.relu(self.bn1(self.conv1(x)))   # [B, 64, 32, 32, 32]
        hp = self.maxpool(h)                     # [B, 64, 16, 16, 16]
        l1 = self.layer1(hp)                     # [B, 64, 16, 16, 16]
        l2 = self.layer2(l1)                     # [B, 128, 8, 8, 8]
        l3 = self.layer3(l2)                     # [B, 256, 8, 8, 8] (dilation=2)
        l4 = self.layer4(l3)                     # [B, 512, 8, 8, 8] (dilation=4)
        return h, l1, l2, l3, l4


def main():
    sha = hashlib.sha256(open(CKPT, "rb").read()).hexdigest()
    print("Checkpoint SHA-256:", sha)
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    cleaned = {k.replace("module.", ""): v for k, v in sd.items()}

    off = official_resnet.resnet10(sample_input_D=64, sample_input_H=64, sample_input_W=64, num_seg_classes=1, shortcut_type="B", no_cuda=True)
    off_backbone_keys = [k for k in off.state_dict().keys() if not k.startswith("conv_seg.")]
    missing_from_ckpt = set(off_backbone_keys) - set(cleaned.keys())
    extra_in_ckpt = set(cleaned.keys()) - set(off.state_dict().keys())
    print("Official backbone key count:", len(off_backbone_keys), "| missing:", missing_from_ckpt, "| extra_vs_full:", extra_in_ckpt)
    off.load_state_dict({k: v for k, v in cleaned.items() if k in off.state_dict()}, strict=False)

    ours = Med3DResNet10Official()
    ours_sd = {k: v for k, v in cleaned.items() if k in ours.state_dict()}
    assert set(ours_sd.keys()) == set(off_backbone_keys), "Key mismatch vs official backbone!"
    ours.load_state_dict(ours_sd, strict=True)

    # Compare broken Phase 1 backbone vs Official vs Corrected
    from train_med3d_cnn import Med3DResNet10Backbone as BrokenBackbone
    broken = BrokenBackbone()
    broken.load_state_dict({k: v for k, v in cleaned.items() if k in broken.state_dict()}, strict=True)

    off.eval(); ours.eval(); broken.eval()
    torch.manual_seed(0)
    x = torch.randn(2, 1, 64, 64, 64)
    with torch.no_grad():
        # Official forward up to layer4
        ox = off.relu(off.bn1(off.conv1(x)))
        oh = ox
        ox = off.maxpool(ox)
        ol1 = off.layer1(ox)
        ol2 = off.layer2(ol1)
        ol3 = off.layer3(ol2)
        ol4 = off.layer4(ol3)
        h, l1, l2, l3, l4 = ours.forward_feats(x)
        bh, bl1, bl4 = broken.forward_feats(x)

    print("Official shapes: conv1=", tuple(oh.shape), "l1=", tuple(ol1.shape), "l2=", tuple(ol2.shape), "l3=", tuple(ol3.shape), "l4=", tuple(ol4.shape))
    print("Corrected shapes: conv1=", tuple(h.shape), "l1=", tuple(l1.shape), "l2=", tuple(l2.shape), "l3=", tuple(l3.shape), "l4=", tuple(l4.shape))
    print("Broken Ph1 shapes: conv1=", tuple(bh.shape), "l1=", tuple(bl1.shape), "l4=", tuple(bl4.shape))
    assert h.shape == oh.shape and l4.shape == ol4.shape
    max_diff = float((l4 - ol4).abs().max().item())
    print(f"Max abs diff between Official ResNet-10 layer4 and Corrected Med3DResNet10Official layer4: {max_diff:.2e}")
    assert max_diff < 1e-6, f"Feature mismatch: {max_diff}"
    print("OFFICIAL MEDICALNET PARITY CHECK PASSED!")


if __name__ == "__main__":
    main()
