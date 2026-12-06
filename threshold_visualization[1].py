import pandas as pd
import matplotlib.pyplot as plt

# Load existing evaluation results
df = pd.read_csv("data/evaluation_results.csv")

thresholds = [
    0.50, 0.60, 0.70, 0.75,
    0.80, 0.85, 0.90, 0.95, 0.97
]

def calculate_metrics(score_column, threshold):
    actual = df["label"]
    predicted = (df[score_column] >= threshold).astype(int)

    tp = ((actual == 1) & (predicted == 1)).sum()
    tn = ((actual == 0) & (predicted == 0)).sum()
    fp = ((actual == 0) & (predicted == 1)).sum()
    fn = ((actual == 1) & (predicted == 0)).sum()

    accuracy = (tp + tn) / len(df) * 100
    far = fp / (fp + tn) * 100
    frr = fn / (fn + tp) * 100

    return accuracy, far, frr


models = {
    "FaceNet": "facenet_similarity",
    "ArcFace": "arcface_similarity"
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, (model, column) in zip(axes, models.items()):
    accuracy_values = []
    far_values = []
    frr_values = []

    for threshold in thresholds:
        accuracy, far, frr = calculate_metrics(
            column, threshold
        )

        accuracy_values.append(accuracy)
        far_values.append(far)
        frr_values.append(frr)

    ax.plot(thresholds, accuracy_values,
            marker="o", label="Accuracy")

    ax.plot(thresholds, far_values,
            marker="s", label="FAR")

    ax.plot(thresholds, frr_values,
            marker="^", label="FRR")

    ax.set_title(model + " Performance")
    ax.set_xlabel("Similarity Threshold")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(-5, 105)
    ax.grid(True)
    ax.legend()

plt.suptitle("FaceNet vs ArcFace Threshold Analysis")
plt.tight_layout()

plt.savefig(
    "data/threshold_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Threshold comparison graph saved successfully!")