import csv
from pathlib import Path

base = Path("lfw_dataset/lfw_home")
pairs_file = base / "pairsDevTrain.txt"
output_file = Path("data/lfw_devtrain_pairs.csv")

lines = pairs_file.read_text().splitlines()
pairs = []

for line in lines[1:1101]:
    person, img1, img2 = line.split()
    pairs.append({
        "image1": f"{person}/{person}_{int(img1):04d}.jpg",
        "image2": f"{person}/{person}_{int(img2):04d}.jpg",
        "label": 1
    })

for line in lines[1101:]:
    person1, img1, person2, img2 = line.split()
    pairs.append({
        "image1": f"{person1}/{person1}_{int(img1):04d}.jpg",
        "image2": f"{person2}/{person2}_{int(img2):04d}.jpg",
        "label": 0
    })

output_file.parent.mkdir(parents=True, exist_ok=True)

with output_file.open("w", newline="") as file:
    writer = csv.DictWriter(
        file, fieldnames=["image1", "image2", "label"]
    )
    writer.writeheader()
    writer.writerows(pairs)

print("Total pairs:", len(pairs))
print("Same-person pairs:", sum(p["label"] == 1 for p in pairs))
print("Different-person pairs:", sum(p["label"] == 0 for p in pairs))
print("Saved to:", output_file)