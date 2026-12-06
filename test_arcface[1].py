from insightface.app import FaceAnalysis
import cv2
import numpy as np

print("Loading ArcFace...")

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=-1, det_size=(640, 640))


def get_embedding(image_path):
    image = cv2.imread(image_path)

    if image is None:
        print("Image not found:", image_path)
        return None

    faces = app.get(image)

    if len(faces) == 0:
        print("No face detected in:", image_path)
        return None

    return faces[0].normed_embedding


def compare_images(path1, path2):
    embedding1 = get_embedding(path1)
    embedding2 = get_embedding(path2)

    if embedding1 is None or embedding2 is None:
        print("Comparison could not be completed.")
        return

    similarity = float(np.dot(embedding1, embedding2))
    print(f"Image 1: {path1}")
    print(f"Image 2: {path2}")
    print(f"Cosine similarity: {similarity:.4f}")
    print("-" * 35)


compare_images(
    "images/person1_a.jpg",
    "images/person1_b.jpg"
)

compare_images(
    "images/person1_a.jpg",
    "images/person2_a.jpg"
)