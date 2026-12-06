print("SCRIPT STARTED", flush=True)

# Import PyTorch and FaceNet first
import torch
print("TORCH IMPORTED", flush=True)

from facenet_pytorch import MTCNN, InceptionResnetV1
print("FACENET IMPORTED", flush=True)

# Import the remaining libraries
import pandas as pd
print("PANDAS IMPORTED", flush=True)

from PIL import Image
import cv2
import numpy as np
import os

from insightface.app import FaceAnalysis
print("INSIGHTFACE IMPORTED", flush=True)

from sklearn.metrics import accuracy_score, confusion_matrix

print("\nFace Recognition Model Evaluation")
print("---------------------------------")

# Load the labeled image pairs
df = pd.read_csv("data/face_pairs.csv")
print("CSV LOADED:", len(df), "pairs", flush=True)

# Load the same FaceNet model used by app.py
mtcnn = MTCNN(image_size=160, margin=20)
print("MTCNN LOADED", flush=True)

facenet = InceptionResnetV1(
    pretrained="vggface2"
).eval()
print("FACENET MODEL LOADED", flush=True)

# Load ArcFace using InsightFace
arcface_app = FaceAnalysis(name="buffalo_l")
arcface_app.prepare(ctx_id=-1, det_size=(640, 640))
print("ARCFACE MODEL LOADED", flush=True)

print("FaceNet and ArcFace models loaded.", flush=True)


def get_embedding(image_path):
    image = Image.open(image_path).convert("RGB")
    face = mtcnn(image)

    if face is None:
        raise ValueError(f"No face detected in {image_path}")

    with torch.no_grad():
        embedding = facenet(face.unsqueeze(0))

    return embedding


def get_arcface_embedding(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Image not found: {image_path}")

    faces = arcface_app.get(image)

    if len(faces) == 0:
        raise ValueError(f"No face detected in {image_path}")

    return faces[0].normed_embedding


facenet_scores = []
arcface_scores = []

# Process every labeled image pair
for index, row in df.iterrows():

    print(
        f"Processing pair {index + 1}/{len(df)}: "
        f"{row['image1']} and {row['image2']}",
        flush=True
    )

    image1 = (
        row["image1"]
        if os.path.exists(row["image1"])
        else os.path.join("images", row["image1"])
    )

    image2 = (
        row["image2"]
        if os.path.exists(row["image2"])
        else os.path.join("images", row["image2"])
    )

    # FaceNet similarity
    embedding1 = get_embedding(image1)
    embedding2 = get_embedding(image2)

    facenet_similarity = torch.nn.functional.cosine_similarity(
        embedding1, embedding2
    ).item()

    facenet_scores.append(facenet_similarity)

    # ArcFace similarity
    arcface_embedding1 = get_arcface_embedding(image1)
    arcface_embedding2 = get_arcface_embedding(image2)

    arcface_similarity = float(
        np.dot(arcface_embedding1, arcface_embedding2)
    )

    arcface_scores.append(arcface_similarity)


# Add similarity scores to the dataset
df["facenet_similarity"] = facenet_scores
df["arcface_similarity"] = arcface_scores

# Preliminary thresholds for testing only
facenet_threshold = 0.7
arcface_threshold = 0.5

df["facenet_predicted_label"] = (
    df["facenet_similarity"] >= facenet_threshold
).astype(int)

df["arcface_predicted_label"] = (
    df["arcface_similarity"] >= arcface_threshold
).astype(int)


# Calculate model performance
def report_metrics(model_name, predictions, threshold):

    accuracy = accuracy_score(df["label"], predictions)

    cm = confusion_matrix(
        df["label"], predictions, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    print(f"\n{model_name} Results")
    print("-" * 30)
    print(f"Threshold: {threshold}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"False Acceptance Rate (FAR): {far:.2%}")
    print(f"True Negatives: {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives: {tp}")


# Display image pair similarities
print("\nImage Pair Similarities")

print(
    df[
        [
            "image1",
            "image2",
            "label",
            "facenet_similarity",
            "arcface_similarity",
        ]
    ].to_string(index=False)
)

# FaceNet results
report_metrics(
    "FaceNet",
    df["facenet_predicted_label"],
    facenet_threshold,
)

# ArcFace results
report_metrics(
    "ArcFace",
    df["arcface_predicted_label"],
    arcface_threshold,
)

# Save results
df.to_csv("data/evaluation_results.csv", index=False)

print("\nEvaluation completed.")
print("Results saved to data/evaluation_results.csv")
print("Note: Results use only the labeled pairs in your CSV.")
print("Thresholds are preliminary and need proper validation.")