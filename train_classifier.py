
import torch
import torch.nn as nn
import torch.optim as optim

from load_dataset import train_loader, validation_loader, train_dataset
from classifier import SkinLesionClassifier


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Classes
num_classes = len(train_dataset.classes)

# Calculate class weights using training data only
labels = torch.tensor([
    train_dataset.class_to_idx[record["dx"]]
    for record in train_dataset.records
])

class_counts = torch.bincount(labels, minlength=num_classes)

class_weights = len(labels) / (
    num_classes * class_counts.float()
)

class_weights = class_weights.to(device)

print("Class counts:", class_counts.tolist())
print("Class weights:", class_weights.tolist())


# Model
model = SkinLesionClassifier(num_classes=num_classes).to(device)

optimizer = optim.Adam(model.parameters(), lr=0.001)

loss_function = nn.CrossEntropyLoss(weight=class_weights)


# Training settings
epochs = 10
best_val_loss = float("inf")


# Training loop
for epoch in range(epochs):

    model.train()
    train_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        predictions = model(images)

        loss = loss_function(predictions, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        predicted_classes = predictions.argmax(dim=1)
        correct += (predicted_classes == labels).sum().item()
        total += labels.size(0)

        if (batch_index + 1) % 100 == 0:
            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Batch [{batch_index + 1}/{len(train_loader)}]"
            )

    train_loss /= len(train_loader)
    train_accuracy = 100 * correct / total


    # Validation
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(device)
            labels = labels.to(device)

            predictions = model(images)

            loss = loss_function(predictions, labels)

            val_loss += loss.item()

            predicted_classes = predictions.argmax(dim=1)
            val_correct += (predicted_classes == labels).sum().item()
            val_total += labels.size(0)

    val_loss /= len(validation_loader)
    val_accuracy = 100 * val_correct / val_total


    print(f"\nEpoch [{epoch + 1}/{epochs}]")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")


    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            "best_classifier.pth"
        )

        print("Best classifier saved!")

    print("-" * 50)


print("\nClassifier training completed!")
print("Best validation loss:", best_val_loss)
