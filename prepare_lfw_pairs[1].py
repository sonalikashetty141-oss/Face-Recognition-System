import os
import pandas as pd

lfw_path = "lfw_dataset/lfw_home/lfw_funneled"
pairs_file = "lfw_dataset/lfw_home/pairsDevTest.txt"

with open(pairs_file, "r") as file:
    lines = file.readlines()

pairs = []

# First 100 same-person pairs
for line in lines[1:101]:
    name, img1, img2 = line.split()

    path1 = f"{name}/{name}_{int(img1):04d}.jpg"
    path2 = f"{name}/{name}_{int(img2):04d}.jpg"

    pairs.append([path1, path2, 1])

# First 100 different-person pairs
for line in lines[501:601]:
    name1, img1, name2, img2 = line.split()

    path1 = f"{name1}/{name1}_{int(img1):04d}.jpg"
    path2 = f"{name2}/{name2}_{int(img2):04d}.jpg"

    pairs.append([path1, path2, 0])

df = pd.DataFrame(
    pairs,
    columns=["image1", "image2", "label"]
)

df.to_csv("data/lfw_200_pairs.csv", index=False)

print("LFW pair dataset created!")
print("Total pairs:", len(df))
print("Same-person pairs:", (df["label"] == 1).sum())
print("Different-person pairs:", (df["label"] == 0).sum())