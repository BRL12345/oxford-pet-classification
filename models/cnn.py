# models/cnn.py

import torch
import torch.nn as nn
from config import num_classes

# =========================
# CNN Model
# =========================
class CNNModel(nn.Module):

    def __init__(
            self,
            num_classes=num_classes
    ):
        super().__init__()

        # =========================
        # Feature Extractor
        # =========================
        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(),

            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(),

            nn.MaxPool2d(2)
        )

        # =========================
        # Classifier
        # =========================
        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128 * 4 * 4,
                256
            ),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(
                256,
                num_classes
            )
        )

    # =========================
    # Forward
    # =========================
    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x