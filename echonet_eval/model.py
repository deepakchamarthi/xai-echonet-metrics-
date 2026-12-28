import torch
import torch.nn as nn
from torchvision.models.video import r2plus1d_18

class EFRegressor(nn.Module):
    """
    R(2+1)D-18 backbone (1-channel input) + small MLP head for EF regression.
    ReLUs are set to inplace=False so Grad-CAM backward works.
    """
    def __init__(self):
        super().__init__()
        self.backbone = r2plus1d_18(weights=None)

        # Disable in-place ReLUs to avoid Grad-CAM autograd issues
        for m in self.backbone.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = False

        # Adjust first conv to accept 1-channel input
        self.backbone.stem[0] = nn.Conv3d(
            1, 45, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False
        )

        # Capture in_features BEFORE replacing the fc layer
        in_feats = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.head = nn.Sequential(
            nn.Linear(in_feats, 256),
            nn.ReLU(inplace=False),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        # x: (B, 1, T, H, W)
        feats = self.backbone(x)           # (B, F)
        ef = self.head(feats).squeeze(1)   # (B,)
        return ef, feats
