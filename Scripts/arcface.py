"""ArcFace loss: angular margin on the target class.

logits = s * ( cos(theta_i)           for i != target )
             ( cos(theta_target + m)  for i == target )

The angle arithmetic is done in float32 even under AMP, because acos is
unstable in half precision.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFace(nn.Module):
    def __init__(self, embedding_size, num_classes, s=64.0, m=0.5):
        super().__init__()
        self.s = float(s)
        self.m = float(m)
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings, labels):
        # float32 for the angle math; AMP still speeds up the matmul upstream
        x = F.normalize(embeddings.float(), dim=1)
        w = F.normalize(self.weight.float(), dim=1)
        cos = x @ w.t()                       # [B, C] in [-1, 1]
        cos = cos.clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        theta = torch.acos(cos)
        target = torch.cos(theta + self.m)
        onehot = F.one_hot(labels, num_classes=cos.size(1)).to(cos.dtype)
        logits = cos * (1.0 - onehot) + target * onehot

        return F.cross_entropy(self.s * logits, labels)
