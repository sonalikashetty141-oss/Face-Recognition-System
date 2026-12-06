import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
from functools import lru_cache
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

# --------------------------------
# 1. File paths
# --------------------------------

DATA_FILE = Path("data/lfw_devtrain_pairs.csv")
IMAGE_ROOT = Path("lfw_dataset/lfw_home/lfw_funneled")
OUTPUT_FILE = Path("data/facenet_threshold_results.csv")

# --------------------------------
# 2. Device and FaceNet models
# --------------------------------

device = torch.device("cpu")

print("Loading MTCNN...", flush=True)

mtcnn = MTCNN(
    image_size=160,
    margin=20,
    keep_all=False,
    device=device
)

print("Loading FaceNet...", flush=True)

facenet = InceptionResnetV1(
    pretrained="vggface2"
).eval().to(device)

print("FaceNet models loaded successfully!", flush=True)

# --------------------------------
# 3. Load LFW DevTrain dataset
# --------------------------------

df = pd.read_csv(DATA_FILE)

print("\nTotal image pairs:", len(df), flush=True)

# --------------------------------
# 4. Extract face embeddings
# --------------------------------

@lru_cache(maxsize=None)
def get_embedding(relative_path):

    image_path = IMAGE_ROOT / relative_path

    image = Image.open(image_path).convert("RGB")

    face = mtcnn(image)

    if face is None:
        return None

    face = face.unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = facenet(face)

    return embedding.cpu().numpy().flatten()


# --------------------------------
# 5. Calculate similarities
# --------------------------------

scores = []
labels = []

skipped = 0

print("\nStarting FaceNet evaluation...\n", flush=True)

for index, row in tqdm(
    df.iterrows(),
    total=len(df),
    desc="Processing LFW pairs"
):

    emb1 = get_embedding(row["image1"])
    emb2 = get_embedding(row["image2"])

    if emb1 is None or emb2 is None:
        skipped += 1
        continue

    similarity = np.dot(emb1, emb2) / (
        np.linalg.norm(emb1) * np.linalg.norm(emb2)
    )

    scores.append(similarity)
    labels.append(int(row["label"]))

scores = np.array(scores)
labels = np.array(labels)

print("\nEvaluation completed!", flush=True)
print("Processed pairs:", len(scores))
print("Skipped pairs:", skipped)

if len(scores) == 0:
    raise RuntimeError("No valid face pairs were processed.")

# --------------------------------
# 6. Test similarity thresholds
# --------------------------------

results = []

for threshold in np.arange(-0.50, 1.001, 0.01):

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    accuracy = (tp + tn) / len(labels)

    far = fp / (fp + tn) if (fp + tn) else 0

    frr = fn / (fn + tp) if (fn + tp) else 0

    results.append({
        "threshold": round(threshold, 2),
        "accuracy": accuracy,
        "FAR": far,
        "FRR": frr
    })

# --------------------------------
# 7. Find best threshold
# --------------------------------

best = max(results, key=lambda x: x["accuracy"])

print("\n========== BEST FACENET THRESHOLD ==========")

print("Threshold:", round(best["threshold"], 2))
print("Accuracy:", round(best["accuracy"] * 100, 2), "%")
print("FAR:", round(best["FAR"] * 100, 2), "%")
print("FRR:", round(best["FRR"] * 100, 2), "%")

# --------------------------------
# 8. Save evaluation results
# --------------------------------

pd.DataFrame(results).to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nAll threshold results saved to:", OUTPUT_FILE)
print("\nSUCCESS: Threshold tuning completed!")