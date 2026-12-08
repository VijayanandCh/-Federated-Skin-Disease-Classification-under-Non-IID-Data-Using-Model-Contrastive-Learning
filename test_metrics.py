
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils.metrics import evaluate


# Fake model that always predicts class 5 (nv)
class FakeModel(nn.Module):

    def forward(self, x):
        output = torch.zeros(x.size(0), 7)
        output[:, 5] = 10
        return output


# Create small fake test data
images = torch.randn(10, 3, 224, 224)
labels = torch.tensor([0, 1, 2, 3, 4, 5, 5, 5, 6, 5])

loader = DataLoader(
    TensorDataset(images, labels),
    batch_size=2
)

model = FakeModel()
device = torch.device("cpu")

results = evaluate(model, loader, device)

print("Accuracy:", results["accuracy"])
print("Macro F1:", results["macro_f1"])
print("Per-class Recall:", results["per_class_recall"])
print("Confusion Matrix:")
print(results["confusion_matrix"])
