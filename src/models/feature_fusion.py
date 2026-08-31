import torch
import torch.nn as nn


class FeatureFusion(nn.Module):

    def __init__(self):
        super().__init__()

        self.fusion = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )

    def forward(self, thermal_features, optical_features):

        # Combine features along the channel dimension
        combined = torch.cat(
            [thermal_features, optical_features],
            dim=1
        )

        # Learn useful combined features
        return self.fusion(combined)