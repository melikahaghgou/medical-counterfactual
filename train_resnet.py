
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from load_dataset import train_loader, validation_loader
from resnet_classifier import ResNet18Classifier


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ResNet18Classifier(num_classes=7, pretrained=True).to(device)

for param in model.parameters():
    param.requires_grad = False

for param in model.model.fc.parameters():
    param.requires_grad = True


class_weights = torch.tensor(
    [4.4736, 2.7704, 1.2704, 12.4969, 1.2676, 0.2145, 10.2653],
    dtype=torch.float32
).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = Adam(model.model.fc.parameters(), lr=0.001)

mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def prepare_images(images):
    images = images.to(device)

    images = (images + 1) / 2

    images = F.interpolate(
        images,
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    images = (images - mean) / std

    return images


epochs = 5
best_val_loss = float("inf")

for epoch in range(epochs):

    model.train()
    train_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = prepare_images(images)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    train_loss /= len(train_loader)
    train_accuracy = 100 * correct / total

    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in validation_loader:
            images = prepare_images(images)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()
            predictions = outputs.argmax(dim=1)

            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_loss /= len(validation_loader)
    val_accuracy = 100 * val_correct / val_total

    print(f"\nEpoch [{epoch + 1}/{epochs}]")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_resnet_classifier.pth")
        print("Best ResNet model saved!")

print("\nResNet18 training completed!")
print("Best validation loss:", best_val_loss)
