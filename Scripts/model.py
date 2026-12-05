"""ResNet encoders for 112x112 face crops (ArcFace-style IR blocks).

Stem: 3x3 conv, stride 1 (no max-pool). Four stages, each starting with
stride 2, so a 112x112 input ends at 7x7 and the head flattens 512*7*7.

forward() returns the raw embedding; L2 normalization is applied by the
ArcFace head during training and by the callers at inference time.
"""

import torch
import torch.nn as nn


def conv3x3(in_c, out_c, stride=1):
    return nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)


class BasicBlock(nn.Module):
    """Two 3x3 convs (ResNet-18/34). BN before each conv, PReLU after."""

    expansion = 1

    def __init__(self, in_c, width, stride=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_c)
        self.conv1 = conv3x3(in_c, width, stride)
        self.prelu = nn.PReLU(width)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv2 = conv3x3(width, width, 1)
        out_c = width * self.expansion
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.prelu(self.conv1(self.bn1(x)))
        out = self.bn2(self.conv2(out))
        return out + self.shortcut(x)


class Bottleneck(nn.Module):
    """1x1 -> 3x3 -> 1x1 with expansion 4 (ResNet-50)."""

    expansion = 4

    def __init__(self, in_c, width, stride=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_c)
        self.conv1 = nn.Conv2d(in_c, width, 1, stride, 0, bias=False)
        self.prelu1 = nn.PReLU(width)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, 1, 1, bias=False)
        self.prelu2 = nn.PReLU(width)
        self.bn3 = nn.BatchNorm2d(width)
        self.prelu3 = nn.PReLU(width)
        self.conv3 = nn.Conv2d(width, width * self.expansion, 1, 1, 0, bias=False)
        out_c = width * self.expansion
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.prelu1(self.conv1(self.bn1(x)))
        out = self.prelu2(self.conv2(self.bn2(out)))
        out = self.conv3(self.prelu3(self.bn3(out)))
        return out + self.shortcut(x)


ARCHS = {
    "resnet18": (BasicBlock, [2, 2, 2, 2]),
    "resnet34": (BasicBlock, [3, 4, 6, 3]),
    "resnet50": (Bottleneck, [3, 4, 6, 3]),
}


class ResNetFace(nn.Module):
    def __init__(self, arch="resnet34", embedding_size=512, dropout=0.4, size=112):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"unknown arch {arch!r}; choose from {sorted(ARCHS)}")
        block, layers = ARCHS[arch]
        self.arch = arch
        self.embedding_size = embedding_size
        self.size = size

        widths = [64, 128, 256, 512]
        self.stem = nn.Sequential(conv3x3(3, 64, 1), nn.BatchNorm2d(64), nn.PReLU(64))

        c = 64
        stages = []
        for width, n in zip(widths, layers):
            stages.append(self._make_stage(block, c, width, n, stride=2))
            c = width * block.expansion
        self.stages = nn.Sequential(*stages)

        feat = c * (size // 16) * (size // 16)
        self.head = nn.Sequential(
            nn.BatchNorm2d(c),
            nn.Dropout(dropout),
            nn.Flatten(),
            nn.Linear(feat, embedding_size),
            nn.BatchNorm1d(embedding_size),
        )

    @staticmethod
    def _make_stage(block, in_c, width, n, stride):
        blocks = [block(in_c, width, stride)]
        c = width * block.expansion
        for _ in range(1, n):
            blocks.append(block(c, width, 1))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.stem(x)
        x = self.stages(x)
        return self.head(x)


def build_model(arch="resnet34", embedding_size=512, dropout=0.4, size=112):
    return ResNetFace(arch, embedding_size, dropout, size)


if __name__ == "__main__":
    for name in ARCHS:
        m = build_model(name)
        n = sum(p.numel() for p in m.parameters())
        out = m(torch.zeros(2, 3, 112, 112))
        print(f"{name:9s} params={n/1e6:6.2f}M  output={tuple(out.shape)}")
