import torch.nn as nn


class ThermalReconstruction(nn.Module):

    def __init__(self):
        super().__init__()

        self.reconstruction = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 2, kernel_size=3, padding=1)
        )

    def forward(self, x):
        return self.reconstruction(x)