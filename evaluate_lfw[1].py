import os
import torch
import pandas as pd
import numpy as np
import cv2

from PIL import Image
from functools import lru_cache
from facenet_pytorch import MTCNN, InceptionResnetV1
from insightface.app import FaceAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix

print("LFW EVALUATION STARTED", flush=True)

# Paths
CSV_PATH = "data/lfw_200_pairs.csv"
IMAGE_ROOT = "lfw_dataset/lfw_home/lfw_funneled"
OUTPUT_PATH = "data/lfw_200_evaluation_results.csv"

# Thresholds from the existing project
FACENET_THRESHOLD = 0.45
ARCFACE_THRESHOLD = 0.5

# Load dataset
df = pd.read_csv(CSV_PATH)

if len(df) != 200:
    raise ValueError(f"Expected 200 pairs, found {len(df)}")

if set(df["label"].unique()) != {0, 1}:
    raise ValueError("Dataset must contain labels 0 and 1")

print("Dataset loaded:", len(df), "pairs", flush=True)
print("Same-person pairs:", int((df["label"] == 1).sum()))
print("Different-person pairs:", int((df["label"] == 0).sum()))

# Check image paths
def get_image_path(relative_path):
    return os.path.join(IMAGE_ROOT, relative_path)

for column in ["image1", "image2"]:
    missing = [
        path for path in df[column]
        if not os.path.isfile(get_image_path(path))
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} images. First missing: {missing[0]}"
        )

print("All image paths verified.", flush=True)

# Load FaceNet
device = torch.device("cpu")

mtcnn = MTCNN(
    image_size=160,
    margin=20,
    device=device
)

facenet = InceptionResnetV1(
    pretrained="vggface2"
).eval().to(device)

print("FaceNet loaded.", flush=True)

# Load ArcFace
arcface_app = FaceAnalysis(name="buffalo_l")
arcface_app.prepare(ctx_id=-1, det_size=(640, 640))

print("ArcFace loaded.", flush=True)


# Cache FaceNet embeddings in memory
@lru_cache(maxsize=None)
def get_facenet_embedding(image_path):

    image = Image.open(image_path).convert("RGB")
    face = mtcnn(image)

    if face is None:
        raise ValueError(
            f"FaceNet could not detect a face in: {image_path}"
        )

    with torch.no_grad():
        embedding = facenet(face.unsqueeze(0))

    return embedding.squeeze(0).cpu()


# Cache ArcFace embeddings in memory
@lru_cache(maxsize=None)
def get_arcface_embedding(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    faces = arcface_app.get(image)

    if len(faces) == 0:
        raise ValueError(
            f"ArcFace could not detect a face in: {image_path}"
        )

    return faces[0].normed_embedding.copy()


# Process image pairs
facenet_scores = []
arcface_scores = []

for index, row in df.iterrows():

    path1 = get_image_path(row["image1"])
    path2 = get_image_path(row["image2"])

    print(
        f"Processing pair {index + 1}/200",
        flush=True
    )

    # FaceNet cosine similarity
    embedding1 = get_facenet_embedding(path1)
    embedding2 = get_facenet_embedding(path2)

    facenet_score = torch.nn.functional.cosine_similarity(
        embedding1.unsqueeze(0),
        embedding2.unsqueeze(0)
    ).item()

    facenet_scores.append(facenet_score)

    # ArcFace cosine similarity
    arc_embedding1 = get_arcface_embedding(path1)
    arc_embedding2 = get_arcface_embedding(path2)

    arcface_score = float(
        np.dot(arc_embedding1, arc_embedding2)
    )

    arcface_scores.append(arcface_score)


# Add similarity scores
df["facenet_similarity"] = facenet_scores
df["arcface_similarity"] = arcface_scores

# Predict labels using fixed thresholds
df["facenet_prediction"] = (
    df["facenet_similarity"] >= FACENET_THRESHOLD
).astype(int)

df["arcface_prediction"] = (
    df["arcface_similarity"] >= ARCFACE_THRESHOLD
).astype(int)


# Calculate performance metrics
def report_metrics(model_name, prediction_column):

    cm = confusion_matrix(
        df["label"],
        df[prediction_column],
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(
        df["label"],
        df[prediction_column]
    )

    far = fp / (fp + tn) if (fp + tn) else 0
    frr = fn / (fn + tp) if (fn + tp) else 0

    print("\n" + "=" * 40)
    print(model_name, "RESULTS")
    print("=" * 40)

    print("Accuracy:", f"{accuracy:.2%}")
    print("FAR:", f"{far:.2%}")
    print("FRR:", f"{frr:.2%}")
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print("Confusion Matrix:")
    print(cm)


# Display results
report_metrics("FaceNet", "facenet_prediction")
report_metrics("ArcFace", "arcface_prediction")

# Save results separately
df.to_csv(OUTPUT_PATH, index=False)

print("\nLFW EVALUATION COMPLETED!")
print("Results saved to:", OUTPUT_PATH)
print("FaceNet embeddings cached:", get_facenet_embedding.cache_info())
print("ArcFace embeddings cached:", get_arcface_embedding.cache_info())