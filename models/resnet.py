# models/resnet.py

import torch.nn as nn

from config import (
    num_classes,
    use_pretrained
)

from torchvision.models import (
    resnet18,
    ResNet18_Weights
)



# =========================
# ResNet18 Model
# =========================

class ResNetModel(nn.Module):

    def __init__(self, num_classes =num_classes, use_pretrained =use_pretrained, freeze_backbone=False):

        super().__init__()
        # =========================
        # Load Pretrained Weights
        # =========================

        if use_pretrained:
            # 推荐官方权重
            weights = ResNet18_Weights.DEFAULT

        else:

            weights = None



        # =========================
        # Backbone
        # =========================

        self.backbone = resnet18(weights=weights)

        # =========================
        # Freeze Backbone
        # =========================

        if freeze_backbone:

            for param in self.backbone.parameters():

                param.requires_grad = False
        # =========================
        # Replace FC Layer
        # =========================

        in_features = (
            self.backbone.fc.in_features
        )


        self.backbone.fc = nn.Linear(
            in_features,
            num_classes
        )
    # =========================
    # Forward
    # =========================

    def forward(self, x):

        return self.backbone(x)