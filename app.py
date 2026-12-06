import streamlit as st
from PIL import Image
from io import BytesIO
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from insightface.app import FaceAnalysis
import cv2
import numpy as np

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Deep Learning Face Recognition",
    page_icon="👤",
    layout="centered"
)

st.title("Deep Learning Face Recognition")

# -----------------------------------------
# LOAD FACE RECOGNITION MODELS
# -----------------------------------------

@st.cache_resource
def load_models():
    mtcnn = MTCNN(image_size=160, margin=20)

    facenet = InceptionResnetV1(
        pretrained="vggface2"
    ).eval()

    arcface = FaceAnalysis(name="buffalo_l")
    arcface.prepare(ctx_id=-1, det_size=(640, 640))

    return mtcnn, facenet, arcface


mtcnn, facenet, arcface = load_models()

st.success("FaceNet and ArcFace models loaded successfully!")

st.write(
    "Welcome to our Face Recognition Internship Project."
)

st.info(
    "This application compares facial features using "
    "FaceNet and ArcFace deep learning models."
)


# -----------------------------------------
# FACE COMPARISON FUNCTION
# -----------------------------------------

def compare_faces(upload1, upload2):

    image1 = Image.open(
        BytesIO(upload1.getvalue())
    ).convert("RGB")

    image2 = Image.open(
        BytesIO(upload2.getvalue())
    ).convert("RGB")

    face1 = mtcnn(image1)
    face2 = mtcnn(image2)

    if face1 is None or face2 is None:
        return None, None, "FaceNet could not detect a face."

    with torch.no_grad():
        embedding1 = facenet(face1.unsqueeze(0))
        embedding2 = facenet(face2.unsqueeze(0))

    facenet_similarity = torch.nn.functional.cosine_similarity(
        embedding1, embedding2
    ).item()

    img1_bgr = cv2.cvtColor(
        np.array(image1), cv2.COLOR_RGB2BGR
    )

    img2_bgr = cv2.cvtColor(
        np.array(image2), cv2.COLOR_RGB2BGR
    )

    arc_faces1 = arcface.get(img1_bgr)
    arc_faces2 = arcface.get(img2_bgr)

    if not arc_faces1 or not arc_faces2:
        return facenet_similarity, None, (
            "ArcFace could not detect a face in one or both images."
        )

    arcface_similarity = float(
        np.dot(
            arc_faces1[0].normed_embedding,
            arc_faces2[0].normed_embedding
        )
    )

    return facenet_similarity, arcface_similarity, None


# -----------------------------------------
# NORMAL FACE RECOGNITION
# -----------------------------------------

st.divider()
st.header("1. Face Recognition")

st.subheader("Upload Face Images")

col1, col2 = st.columns(2)

with col1:
    image1 = st.file_uploader(
        "Upload the first face image",
        type=["jpg", "jpeg", "png"],
        key="image1"
    )

with col2:
    image2 = st.file_uploader(
        "Upload the second face image",
        type=["jpg", "jpeg", "png"],
        key="image2"
    )

if image1 is not None:
    st.image(
        Image.open(BytesIO(image1.getvalue())),
        caption="First Face",
        width=250
    )

if image2 is not None:
    st.image(
        Image.open(BytesIO(image2.getvalue())),
        caption="Second Face",
        width=250
    )

if image1 is not None and image2 is not None:

    if st.button("Compare Faces", key="normal_compare"):

        try:
            similarity, arc_similarity, error = compare_faces(
                image1, image2
            )

            if error and similarity is None:
                st.warning(error)

            else:
                st.subheader("Face Recognition Results")

                st.write(
                    f"FaceNet cosine similarity: {similarity:.4f}"
                )

                if arc_similarity is not None:
                    st.write(
                        f"ArcFace cosine similarity: "
                        f"{arc_similarity:.4f}"
                    )

                col1, col2 = st.columns(2)

                with col1:
                    if similarity >= 0.7:
                        st.success("FaceNet: Possible Match")
                    else:
                        st.warning("FaceNet: Low Similarity")

                with col2:
                    if arc_similarity is not None:
                        if arc_similarity >= 0.5:
                            st.success("ArcFace: Possible Match")
                        else:
                            st.warning("ArcFace: Low Similarity")

                if error:
                    st.warning(error)

                st.info(
                    "Similarity scores are preliminary and do not "
                    "verify a person's identity. Thresholds require "
                    "validation on a larger dataset."
                )

        except Exception as e:
            st.error(f"Face comparison failed: {e}")


# -----------------------------------------
# TWIN FACE RECOGNITION ANALYSIS
# -----------------------------------------

st.divider()

st.header("2. Twin Face Recognition Analysis")

st.write(
    "Compare facial similarity between two twin siblings "
    "using FaceNet and ArcFace."
)

st.warning(
    "Twin siblings can have highly similar facial features. "
    "A high similarity score does not prove that they are "
    "the same person."
)

twin_col1, twin_col2 = st.columns(2)

with twin_col1:
    twin_image1 = st.file_uploader(
        "Upload first twin image",
        type=["jpg", "jpeg", "png"],
        key="twin_image1"
    )

with twin_col2:
    twin_image2 = st.file_uploader(
        "Upload second twin image",
        type=["jpg", "jpeg", "png"],
        key="twin_image2"
    )

if twin_image1 is not None:
    st.image(
        Image.open(BytesIO(twin_image1.getvalue())),
        caption="First Twin",
        width=250
    )

if twin_image2 is not None:
    st.image(
        Image.open(BytesIO(twin_image2.getvalue())),
        caption="Second Twin",
        width=250
    )

if twin_image1 is not None and twin_image2 is not None:

    if st.button("Analyze Twin Similarity"):

        try:
            twin_facenet, twin_arcface, error = compare_faces(
                twin_image1, twin_image2
            )

            if error and twin_facenet is None:
                st.warning(error)

            else:
                st.subheader("Twin Analysis Results")

                st.write(
                    f"FaceNet similarity: {twin_facenet:.4f}"
                )

                if twin_arcface is not None:
                    st.write(
                        f"ArcFace similarity: {twin_arcface:.4f}"
                    )

                col1, col2 = st.columns(2)

                with col1:
                    if twin_facenet >= 0.7:
                        st.success("FaceNet: High Similarity")
                    else:
                        st.warning("FaceNet: Low Similarity")

                with col2:
                    if twin_arcface is not None:
                        if twin_arcface >= 0.5:
                            st.success("ArcFace: High Similarity")
                        else:
                            st.warning("ArcFace: Low Similarity")

                if error:
                    st.warning(error)

                st.info(
                    "This experiment studies facial similarity "
                    "between twins. It cannot determine whether "
                    "two people are the same individual."
                )

        except Exception as e:
            st.error(f"Twin analysis failed: {e}")


# -----------------------------------------
# PROJECT INFORMATION
# -----------------------------------------

st.divider()

st.caption(
    "Face Recognition Internship Project | "
    "FaceNet + ArcFace | Preliminary Research Demo"
)
# -----------------------------------------
# TWIN PAIR EVALUATION SUMMARY
# -----------------------------------------

st.divider()

st.header("3. Twin Pair Evaluation Summary")

st.write(
    "Comparison of FaceNet and ArcFace similarity "
    "scores across five twin sibling pairs."
)

twin_results = {
    "Twin Pair": ["A1 - A2", "B1 - B2", "C1 - C2", "D1 - D2", "E1 - E2"],
    "FaceNet": [0.9634, 0.9660, 0.9047, 0.8261, 0.9285],
    "ArcFace": [0.8976, 0.8882, 0.7516, 0.6889, 0.7704]
}

st.dataframe(
    twin_results,
    use_container_width=True,
    hide_index=True
)

facenet_average = sum(twin_results["FaceNet"]) / 5
arcface_average = sum(twin_results["ArcFace"]) / 5

st.subheader("Average Similarity Scores")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "FaceNet Average",
        f"{facenet_average:.4f}"
    )

with col2:
    st.metric(
        "ArcFace Average",
        f"{arcface_average:.4f}"
    )

st.subheader("Model Comparison")

st.bar_chart(
    {
        "FaceNet": twin_results["FaceNet"],
        "ArcFace": twin_results["ArcFace"]
    }
)

st.info(
    "Observation: Both models produced high similarity "
    "scores for these five twin sibling pairs. This small "
    "experiment does not establish general model accuracy "
    "or prove that the siblings are the same person."
)
# -----------------------------------------
# 4. MODEL PERFORMANCE DASHBOARD
# -----------------------------------------

import pandas as pd
from pathlib import Path

st.divider()

st.header("4. Model Performance Dashboard")

st.write(
    "Detailed performance analysis of FaceNet and ArcFace "
    "using the labelled face-pair dataset."
)

# Project data folder
DATA_DIR = Path(__file__).parent / "data"

results_file = DATA_DIR / "evaluation_results.csv"
threshold_image = DATA_DIR / "threshold_comparison.png"
confusion_image = DATA_DIR / "confusion_matrix_comparison.png"

# Load evaluation results
if results_file.exists():

    results_df = pd.read_csv(results_file)

    st.subheader("Evaluation Dataset")

    st.write(
        f"Total evaluated image pairs: {len(results_df)}"
    )

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )

    # Calculate metrics from actual predictions
    def calculate_metrics(actual, predicted):

        actual = np.asarray(actual)
        predicted = np.asarray(predicted)

        tn = int(np.sum((actual == 0) & (predicted == 0)))
        fp = int(np.sum((actual == 0) & (predicted == 1)))
        fn = int(np.sum((actual == 1) & (predicted == 0)))
        tp = int(np.sum((actual == 1) & (predicted == 1)))

        total = tn + fp + fn + tp

        accuracy = ((tn + tp) / total * 100) if total else 0
        far = (fp / (fp + tn) * 100) if (fp + tn) else 0
        frr = (fn / (fn + tp) * 100) if (fn + tp) else 0

        return {
            "Accuracy": accuracy,
            "FAR": far,
            "FRR": frr,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        }

    # Calculate FaceNet and ArcFace metrics
    required_columns = {
        "label",
        "facenet_predicted_label",
        "arcface_predicted_label"
    }

    if required_columns.issubset(results_df.columns):

        actual = results_df["label"]

        facenet_metrics = calculate_metrics(
            actual,
            results_df["facenet_predicted_label"]
        )

        arcface_metrics = calculate_metrics(
            actual,
            results_df["arcface_predicted_label"]
        )

        st.divider()
        st.subheader("Model Performance Overview")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### FaceNet")
            st.metric(
                label="Accuracy",
                value=f"{facenet_metrics['Accuracy']:.2f}%"
            )
            st.metric(
                label="False Acceptance Rate",
                value=f"{facenet_metrics['FAR']:.2f}%"
            )
            st.metric(
            label="False Rejection Rate",
            value=f"{facenet_metrics['FRR']:.2f}%"
            )

        with col2:
            st.markdown("### ArcFace")
            st.metric(
                label="Accuracy",
                value=f"{arcface_metrics['Accuracy']:.2f}%"
            )
            st.metric(
                label="False Acceptance Rate",
                value=f"{arcface_metrics['FAR']:.2f}%"
            )
            st.metric(
                label="False Rejection Rate",
                value=f"{arcface_metrics['FRR']:.2f}%"
            )

        st.divider()
        st.subheader("Detailed Confusion Matrix Counts")

        confusion_table = pd.DataFrame({
            "Metric": [
                "True Negatives",
                "False Positives",
                "False Negatives",
                "True Positives"
            ],
            "FaceNet": [
                facenet_metrics["TN"],
                facenet_metrics["FP"],
                facenet_metrics["FN"],
                facenet_metrics["TP"]
            ],
            "ArcFace": [
                arcface_metrics["TN"],
                arcface_metrics["FP"],
                arcface_metrics["FN"],
                arcface_metrics["TP"]
            ]
        })

        st.dataframe(
            confusion_table,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.error(
            "Required prediction columns are missing "
            "from evaluation_results.csv."
        )

else:
    st.error("Evaluation results CSV file was not found.")

# Threshold comparison graphs
st.divider()
st.subheader("Threshold Performance Analysis")

if threshold_image.exists():

    st.image(
        str(threshold_image),
        caption="FaceNet and ArcFace Threshold Performance",
        use_container_width=True
    )

else:
    st.warning("Threshold comparison image was not found.")

# Confusion matrix diagrams
st.divider()
st.subheader("Confusion Matrix Visualizations")

if confusion_image.exists():

    st.image(
        str(confusion_image),
        caption="FaceNet and ArcFace Confusion Matrices",
        use_container_width=True
    )

else:
    st.warning("Confusion matrix image was not found.")

# Research observations
st.divider()
st.subheader("Research Observations")

st.write(
    "1. Both FaceNet and ArcFace are evaluated using "
    "the same labelled image-pair dataset."
)

st.write(
    "2. False Acceptance Rate measures how often "
    "different people are incorrectly classified as a match."
)

st.write(
    "3. False Rejection Rate measures how often "
    "the same person is incorrectly classified as different."
)

st.write(
    "4. Twin siblings can produce high facial similarity "
    "scores, creating a challenge for face recognition models."
)

st.warning(
    "These are preliminary experimental results from a small "
    "dataset. They should not be interpreted as validated "
    "real-world identity recognition performance."
)