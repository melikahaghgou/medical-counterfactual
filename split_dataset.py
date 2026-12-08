
import csv
import random
from pathlib import Path

project_dir = Path(__file__).parent

metadata_file = (
    project_dir
    / "data"
    / "HAM10000"
    / "raw"
    / "HAM10000_metadata.csv"
)

random.seed(42)

with open(metadata_file, "r", encoding="utf-8") as file:
    records = list(csv.DictReader(file))

lesion_ids = list(set(record["lesion_id"] for record in records))
random.shuffle(lesion_ids)

total = len(lesion_ids)

train_end = int(total * 0.8)
val_end = int(total * 0.9)

train_ids = set(lesion_ids[:train_end])
val_ids = set(lesion_ids[train_end:val_end])
test_ids = set(lesion_ids[val_end:])

train_records = []
val_records = []
test_records = []

for record in records:
    lesion_id = record["lesion_id"]

    if lesion_id in train_ids:
        train_records.append(record)
    elif lesion_id in val_ids:
        val_records.append(record)
    else:
        test_records.append(record)


def save_split(records, filename):
    output_path = project_dir / "data" / "HAM10000" / filename

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


save_split(train_records, "train.csv")
save_split(val_records, "validation.csv")
save_split(test_records, "test.csv")

print("Train images:", len(train_records))
print("Validation images:", len(val_records))
print("Test images:", len(test_records))

print("\nLesion overlap:")
print("Train & Validation:", len(train_ids & val_ids))
print("Train & Test:", len(train_ids & test_ids))
print("Validation & Test:", len(val_ids & test_ids))

print("\nDataset splitting completed successfully!")
