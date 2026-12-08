
import torch
from src.models.resnet import build_model

model = build_model(num_classes=7, pretrained=False)

x = torch.randn(4, 3, 224, 224)

logits = model(x)
features, logits2 = model(x, return_features=True)

print("Input shape:", x.shape)
print("Prediction shape:", logits.shape)
print("Feature shape:", features.shape)
print("Feature prediction shape:", logits2.shape)
