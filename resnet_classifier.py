
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ResNet18Classifier(nn.Module):

    def __init__(self, num_classes=7, pretrained=True):
        super().__init__()

        weights = (
            ResNet18_Weights.DEFAULT if pretrained else None
        )

        self.model = resnet18(weights=weights)

        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            num_classes
        )

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = ResNet18Classifier(num_classes=7).to(device)

    sample_images = torch.randn(8, 3, 224, 224).to(device)

    predictions = model(sample_images)

    print("Input shape:", sample_images.shape)
    print("Output shape:", predictions.shape)
    print("Device:", device)
    print("ResNet18 Classifier is working successfully!")
