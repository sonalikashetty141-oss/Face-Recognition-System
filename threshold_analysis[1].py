import pandas as pd

df = pd.read_csv("data/evaluation_results.csv")

thresholds = [0.50, 0.60, 0.70, 0.75, 0.80,
              0.85, 0.90, 0.95, 0.97]

def analyse_model(score_column, model_name):
    print(f"\n{model_name} THRESHOLD ANALYSIS")
    print("-" * 65)

    for threshold in thresholds:
        predictions = (df[score_column] >= threshold).astype(int)
        actual = df["label"]

        tp = ((actual == 1) & (predictions == 1)).sum()
        tn = ((actual == 0) & (predictions == 0)).sum()
        fp = ((actual == 0) & (predictions == 1)).sum()
        fn = ((actual == 1) & (predictions == 0)).sum()

        accuracy = (tp + tn) / len(df) * 100
        far = fp / (fp + tn) * 100
        frr = fn / (fn + tp) * 100

        print(
            f"Threshold: {threshold:.2f} | "
            f"Accuracy: {accuracy:.2f}% | "
            f"FAR: {far:.2f}% | "
            f"FRR: {frr:.2f}%"
        )

analyse_model("facenet_similarity", "FaceNet")
analyse_model("arcface_similarity", "ArcFace")