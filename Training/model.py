"""ECA-NFNet-L0 variant of the spatial attention classifier."""

import timm
import torch
import torch.nn.functional as F
from torch import nn


class eca_nfnet_l0(nn.Module):
    """Predict one raw logit per RGB slice. Use pretrained=False for offline tests."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.model = timm.create_model("eca_nfnet_l0", pretrained=pretrained)
        self.classifier = nn.Linear(self.model.head.fc.in_features, 1)
        self.attention = nn.Conv2d(2, 1, kernel_size=1)

    def getAttFeats(self, att_map, features):
        return 0.5 * features + 0.5 * (att_map * features)

    def forward(self, x):
        # timm returns the output of final_act before pooling and classification.
        features = self.model.forward_features(x)
        summary = torch.cat(
            [
                features.mean(dim=1, keepdim=True),
                features.max(dim=1, keepdim=True).values,
            ],
            dim=1,
        )
        weights = torch.sigmoid(self.attention(summary))
        attended = self.getAttFeats(weights, features)
        pooled = F.adaptive_avg_pool2d(attended, 1).flatten(1)
        return self.classifier(pooled)
