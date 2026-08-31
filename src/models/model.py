# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from src.models.thermal_encoder import ThermalEncoder
# from src.models.optical_encoder import OpticalEncoder
# from src.models.feature_fusion import FeatureFusion
# from src.models.reconstruction import ThermalReconstruction


# class ThermalSuperResolutionModel(nn.Module):

#     def __init__(self):
#         super().__init__()

#         self.thermal_encoder = ThermalEncoder()
#         self.optical_encoder = OpticalEncoder()
#         self.fusion = FeatureFusion()
#         self.reconstruction = ThermalReconstruction()

#     def forward(self, optical, thermal_lr):

#         # ------------------------------------------------
#         # 1. Bicubic baseline
#         # ------------------------------------------------

#         bicubic = F.interpolate(
#             thermal_lr,
#             size=optical.shape[-2:],
#             mode="bicubic",
#             align_corners=False
#         )

#         # ------------------------------------------------
#         # 2. Thermal feature extraction
#         # ------------------------------------------------

#         thermal_features = self.thermal_encoder(thermal_lr)

#         # ------------------------------------------------
#         # 3. Upsample thermal features
#         # ------------------------------------------------

#         thermal_features = F.interpolate(
#             thermal_features,
#             size=optical.shape[-2:],
#             mode="bilinear",
#             align_corners=False
#         )

#         # ------------------------------------------------
#         # 4. Optical feature extraction
#         # ------------------------------------------------

#         optical_features = self.optical_encoder(optical)

#         # ------------------------------------------------
#         # 5. Feature fusion
#         # ------------------------------------------------

#         fused_features = self.fusion(
#             thermal_features,
#             optical_features
#         )

#         # ------------------------------------------------
#         # 6. Predict thermal residual
#         # ------------------------------------------------

#         residual = self.reconstruction(fused_features)

#         # Keep residual correction relatively small
#         residual = 0.1 * torch.tanh(residual)

#         # ------------------------------------------------
#         # 7. Bicubic + AI correction
#         # ------------------------------------------------

#         output = bicubic + residual

#         # Keep output in normalized range
#         output = torch.clamp(output, 0.0, 1.0)

#         return output




import torch
import torch.nn as nn
import torch.nn.functional as F


class ThermalCNN(nn.Module):
    """
    Thermal-only CNN.

    Input:
        thermal LR = [B, 2, 132, 132]

    Output:
        thermal HR = [B, 2, 264, 264]
    """

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(
                2,
                64,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                64,
                64,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                64,
                64,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                64,
                64,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True)
        )

        self.output = nn.Conv2d(
            64,
            2,
            3,
            padding=1
        )


    def forward(self, x):

        # 132 × 132 → 264 × 264
        x = F.interpolate(
            x,
            size=(264, 264),
            mode="bilinear",
            align_corners=False
        )

        # Residual connection
        residual = x

        x = self.features(x)

        x = self.output(x)

        x = x + residual

        x = torch.clamp(
            x,
            0,
            1
        )

        return x


class OpticalGuidedCNN(nn.Module):
    """
    Optical-guided thermal super-resolution model.

    Thermal input:
        [B, 2, 132, 132]

    Optical input:
        [B, 7, 264, 264]

    Output:
        [B, 2, 264, 264]
    """

    def __init__(self):
        super().__init__()

        # -----------------------------------------
        # THERMAL BRANCH
        # -----------------------------------------

        self.thermal_branch = nn.Sequential(

            nn.Conv2d(
                2,
                64,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                64,
                64,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True)
        )


        # -----------------------------------------
        # OPTICAL BRANCH
        # -----------------------------------------

        self.optical_branch = nn.Sequential(

            nn.Conv2d(
                7,
                64,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                64,
                64,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True)
        )


        # -----------------------------------------
        # FEATURE FUSION
        # -----------------------------------------

        self.fusion = nn.Sequential(

            nn.Conv2d(
                128,
                96,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                96,
                64,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                64,
                2,
                3,
                padding=1
            )
        )


    def forward(
        self,
        thermal,
        optical
    ):

        # -----------------------------------------
        # UPSAMPLE THERMAL
        # -----------------------------------------

        thermal = F.interpolate(
            thermal,
            size=(264, 264),
            mode="bilinear",
            align_corners=False
        )


        # -----------------------------------------
        # EXTRACT THERMAL FEATURES
        # -----------------------------------------

        thermal_features = self.thermal_branch(
            thermal
        )


        # -----------------------------------------
        # EXTRACT OPTICAL FEATURES
        # -----------------------------------------

        optical_features = self.optical_branch(
            optical
        )


        # -----------------------------------------
        # FUSE FEATURES
        # -----------------------------------------

        combined = torch.cat(
            [
                thermal_features,
                optical_features
            ],
            dim=1
        )


        # -----------------------------------------
        # RECONSTRUCTION
        # -----------------------------------------

        output = self.fusion(
            combined
        )


        # -----------------------------------------
        # RESIDUAL CONNECTION
        # -----------------------------------------

        output = output + thermal


        # -----------------------------------------
        # VALID RANGE
        # -----------------------------------------

        output = torch.clamp(
            output,
            0,
            1
        )


        return output