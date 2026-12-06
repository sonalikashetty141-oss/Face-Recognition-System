import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Load the correct LFW 200 evaluation dataset
df = pd.read_csv("data/lfw_200_evaluation_results.csv")

# Actual labels: 0 = Different, 1 = Same
actual = df["label"].astype(int)

# Model predictions
facenet_predictions = df["facenet_prediction"].astype(int)
arcface_predictions = df["arcface_prediction"].astype(int)

# Create confusion matrices in [Different, Same] order
facenet_cm = confusion_matrix(
    actual, facenet_predictions, labels=[0, 1]
)

arcface_cm = confusion_matrix(
    actual, arcface_predictions, labels=[0, 1]
)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay(
    facenet_cm,
    display_labels=["Different Person", "Same Person"]
).plot(ax=axes[0], cmap="Blues", colorbar=False)

axes[0].set_title("FaceNet Confusion Matrix")

ConfusionMatrixDisplay(
    arcface_cm,
    display_labels=["Different Person", "Same Person"]
).plot(ax=axes[1], cmap="Greens", colorbar=False)

axes[1].set_title("ArcFace Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "data/confusion_matrix_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("LFW confusion matrices generated successfully!")
print("\nFaceNet Matrix:\n", facenet_cm)
print("\nArcFace Matrix:\n", arcface_cm)