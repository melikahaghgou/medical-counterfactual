
import csv
from pathlib import Path

from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms


project_dir = Path(__file__).parent
data_dir = project_dir / "data" / "HAM10000"
raw_dir = data_dir / "raw"

images_dir = raw_dir / "images"

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])


class HAM10000Dataset(Dataset):

    def __init__(self, images_dir, metadata_file, classes, transform=None):
        self.images_dir = images_dir
        self.transform = transform

        with open(metadata_file, "r", encoding="utf-8") as file:
            self.records = list(csv.DictReader(file))

        self.classes = classes

        self.class_to_idx = {
            name: index for index, name in enumerate(self.classes)
        }

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        image_path = self.images_dir / (record["image_id"] + ".jpg")

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = self.class_to_idx[record["dx"]]

        return image, label


with open(raw_dir / "HAM10000_metadata.csv", "r", encoding="utf-8") as file:
    all_records = list(csv.DictReader(file))

classes = sorted(set(record["dx"] for record in all_records))


train_dataset = HAM10000Dataset(
    images_dir,
    data_dir / "train.csv",
    classes,
    transform
)

validation_dataset = HAM10000Dataset(
    images_dir,
    data_dir / "validation.csv",
    classes,
    transform
)

test_dataset = HAM10000Dataset(
    images_dir,
    data_dir / "test.csv",
    classes,
    transform
)


train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)


print("Train images:", len(train_dataset))
print("Validation images:", len(validation_dataset))
print("Test images:", len(test_dataset))

print("\nClasses:", classes)

images, labels = next(iter(train_loader))

print("\nTrain batch shape:", images.shape)
print("Labels shape:", labels.shape)

print("\nDataLoaders are working successfully!")
