
import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from load_dataset import test_loader, train_dataset
from classifier import SkinLesionClassifier


# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Classes
classes = train_dataset.classes
num_classes = len(classes)


# Load trained classifier
model = SkinLesionClassifier(num_classes=num_classes).to(device)

model.load_state_dict(
    torch.load(
        "best_classifier.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("Trained classifier loaded successfully!")


# Evaluate on test data
all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.tolist())


# Calculate metrics
accuracy = accuracy_score(all_labels, all_predictions)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(num_classes)),
        target_names=classes,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(num_classes))
    )
)

print("\nClassifier evaluation completed!")
