
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix
)

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]


def evaluate(model, loader, device):

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    accuracy = accuracy_score(
        all_labels, all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(7)),
        average="macro",
        zero_division=0
    )

    recalls = recall_score(
        all_labels,
        all_predictions,
        labels=list(range(7)),
        average=None,
        zero_division=0
    )

    per_class_recall = {
        CLASS_NAMES[i]: float(recalls[i])
        for i in range(7)
    }

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(7))
    )

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "per_class_recall": per_class_recall,
        "confusion_matrix": cm.tolist()
    }
