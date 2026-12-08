
import torch
import torch.nn as nn
from torchvision import models


class ResNet18(nn.Module):

    def __init__(self, num_classes=7, pretrained=True):
        super(ResNet18, self).__init__()

        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        self.backbone = models.resnet18(weights=weights)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        # Projection head: 512 to 256
        self.projection_head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256)
        )

        # Classifier: 256 to 7 classes
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x, return_features=False):

        backbone_features = self.backbone(x)
        features = self.projection_head(backbone_features)
        logits = self.classifier(features)

        if return_features:
            return features, logits

        return logits


def build_model(num_classes=7, pretrained=True):

    return ResNet18(
        num_classes=num_classes,
        pretrained=pretrained
    )
