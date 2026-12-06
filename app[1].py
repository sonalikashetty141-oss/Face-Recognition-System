import streamlit as st
from PIL import Image
from io import BytesIO
import torch
import base64
from facenet_pytorch import MTCNN, InceptionResnetV1
from insightface.app import FaceAnalysis
import cv2
import numpy as np
def get_base64_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()

# -----------------------------------------
# PAGE CONFIGURATION & PREMIUM THEME
# -----------------------------------------

st.set_page_config(
    page_title="Face Recognition | AI Research",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

/* ===== PREMIUM NAVY & IVORY THEME ===== */

.stApp {
    background-color: #F6F2E9 !important;
    color: #24344D !important;
}

/* Main content layout */
.block-container {
    max-width: 1250px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Main headings */
.stApp h1,
.stApp h2,
.stApp h3 {
    color: #142B4A !important;
    font-family: Georgia, serif !important;
    font-weight: 600 !important;
}

.stApp h4,
.stApp h5,
.stApp h6 {
    color: #285C68 !important;
    font-family: Georgia, serif !important;
}

/* Paragraphs and labels */
.stApp p,
.stApp label,
.stApp [data-testid="stMarkdownContainer"] {
    color: #35465E;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #142B4A !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #F6F2E9 !important;
}

/* Sidebar navigation */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #F6F2E9 !important;
}
/* Professional Sidebar Navigation */

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 0.4rem;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    padding: 10px 12px !important;
    margin-bottom: 3px !important;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background: rgba(246, 242, 233, 0.12) !important;
    border-color: rgba(246, 242, 233, 0.25) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background: #F6F2E9 !important;
    border: 1px solid #F6F2E9 !important;
    border-radius: 10px !important;
}

/* Professional Sidebar Navigation */

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 0.4rem;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    padding: 10px 12px !important;
    margin-bottom: 3px !important;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background: rgba(246, 242, 233, 0.12) !important;
    border-color: rgba(246, 242, 233, 0.25) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background: #F6F2E9 !important;
    border: 1px solid #F6F2E9 !important;
    border-radius: 10px !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {
    color: #142B4A !important;
    font-weight: 700 !important;
}

/* Buttons */
.stButton > button {
    background-color: #142B4A !important;
    color: #F6F2E9 !important;
    border: 1px solid #142B4A !important;
    border-radius: 9px !important;
    padding: 0.55rem 1.3rem;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background-color: #285C68 !important;
    border-color: #285C68 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E5DED0 !important;
    border-radius: 12px !important;
    padding: 18px !important;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #142B4A !important;
    border-radius: 8px !important;
}

/* Dividers */
hr {
    border-color: #D9D1C2 !important;
}

/* Data tables */
[data-testid="stDataFrame"] {
    border: 1px solid #E5DED0;
    border-radius: 10px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border: 1px dashed #AAB8B5;
    border-radius: 12px;
    padding: 12px;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Navy selected radio indicator */

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) svg,
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) svg * {
    color: #142B4A !important;
    fill: #142B4A !important;
    stroke: #142B4A !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    "<h1 style='text-align: center;'>Face Recognition System</h1>",
    unsafe_allow_html=True
)


# -----------------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------------

st.sidebar.markdown(
    """
    <div style="padding: 4px 0 16px 0;">
        <table style="border: none;">
            <tr>
                <td style="border: none;">
                    <div style="
                        background: #F6F2E9;
                        border-radius: 50%;
                        width: 48px;
                        height: 48px;
                        text-align: center;
                        line-height: 48px;
                        font-size: 25px;">
                        <svg width="28" height="28" viewBox="0 0 24 24"
     fill="none" stroke="#142B4A"
     stroke-width="1.8" stroke-linecap="round">
    <circle cx="12" cy="8" r="4"/>
    <path d="M4 21c0-4.4 3.6-7 8-7s8 2.6 8 7"/>
</svg>
                    </div>
                </td>
                <td style="border: none; vertical-align: middle;">
                    <div style="
                        color: #F6F2E9;
                        font-size: 18px;
                        font-weight: bold;
                        white-space: nowrap;">
                        FACE INTELLIGENCE
                    </div>
                    <div style="
                        color: #C9D9D3;
                        font-size: 11px;">
                        AI Research Platform
                    </div>
                </td>
            </tr>
        </table>
    </div>
    """,
    unsafe_allow_html=True
)

# ===== MAIN NAVIGATION =====

if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Home"

def select_page(selected):
    st.session_state.selected_page = selected

st.sidebar.divider()

st.sidebar.markdown("**MAIN NAVIGATION**")

main_pages = [
    ("⌂", "Home"),
    ("◎", "Face Recognition"),
    ("▤", "LFW Dataset Evaluation")
]

for icon, label in main_pages:
    st.sidebar.button(
        f"{icon}   {label}",
        key=f"nav_{label}",
        use_container_width=True,
        type="primary" if st.session_state.selected_page == label else "secondary",
        on_click=select_page,
        args=(label,)
    )

st.sidebar.divider()

st.sidebar.markdown("**RESEARCH & INFORMATION**")

research_pages = [
    ("⚗", "Additional Experiments"),
    ("▥", "FaceNet & ArcFace Analysis"),
    ("ⓘ", "About Project")
]

for icon, label in research_pages:
    st.sidebar.button(
        f"{icon}   {label}",
        key=f"nav_{label}",
        use_container_width=True,
        type="primary" if st.session_state.selected_page == label else "secondary",
        on_click=select_page,
        args=(label,)
    )

st.sidebar.divider()

st.sidebar.caption("DEEP LEARNING • FACE ANALYSIS")

page = st.session_state.selected_page

st.markdown("""
<style>

/* =====================================
   FACE INTELLIGENCE - SIDEBAR DESIGN
   Navy Blue | Ivory | Soft Gold
===================================== */

/* Sidebar background */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #101D35 0%,
        #172B49 55%,
        #203B5B 100%
    ) !important;

    border-right: 1px solid rgba(214, 194, 151, 0.3);
}

/* Reduce top space inside sidebar */
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 0.5rem !important;
}

/* Sidebar brand spacing */
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.5rem;
}

/* Sidebar content spacing */
[data-testid="stSidebar"] > div:first-child {
    padding: 1.8rem 1.1rem;
}

/* Sidebar divider */
[data-testid="stSidebar"] hr {
    border: none;
    height: 1px;
    background: linear-gradient(
        90deg,
        transparent,
        #C5AA78,
        transparent
    );
    margin: 20px 0;
}

/* Navigation heading */
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    color: #DCC69D !important;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

/* Navigation spacing */
[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 8px;
}

/* Navigation items */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 11px 12px;
    border-radius: 10px;
    border: 1px solid transparent;
    transition: all 0.25s ease;
}

/* Navigation hover */
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(246, 242, 233, 0.10);
    border-color: rgba(214, 194, 151, 0.35);
}

/* Selected navigation item */
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(
    input:checked
) {
    background: #F6F2E9;
    border: 1px solid #D5BD8E;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
}

/* Selected navigation text */
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(
    input:checked
) p {
    color: #142B4A !important;
    font-weight: 750;
}

/* Radio indicator */
[data-testid="stSidebar"] input[type="radio"] {
    accent-color: #B69A66;
}

/* Sidebar captions */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #C9D9D3 !important;
    font-size: 11px;
    letter-spacing: 0.8px;
}

/* General sidebar text */
[data-testid="stSidebar"] {
    color: #F6F2E9;
}

/* Smooth appearance */
[data-testid="stSidebar"] * {
    transition-duration: 0.2s;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------------
# PROFESSIONAL HOME PAGE
# -----------------------------------------

if page == "Home":

    background_image = get_base64_image("assets/face_background.png")

    st.markdown(
        f"""
        <div style="
            background-image:
                linear-gradient(
                    90deg,
                    rgba(12, 29, 52, 0.50),
                    rgba(12, 29, 52, 0.15)
                ),
                url('data:image/png;base64,{background_image}');
            background-size: cover;
            background-position: center;
            min-height: 420px;
            padding: 65px 45px;
            border-radius: 20px;
            color: #F6F2E9;
            display: flex;
            flex-direction: column;
            justify-content: center;
            margin-bottom: 30px;
        ">
            
            
        <p style="
            position: absolute;
            bottom: 25px;
            left: 20px;
            right: 20px;
            color: #FFFFFF;
            font-size: 20px;
            font-weight: 600;
            text-align: center;
            background: transparent !important;
            padding: 0;
            margin: 0;
            box-shadow: none;
        ">
            Advanced Facial Recognition Using FaceNet & ArcFace
        </p>
            
        </div>
        """,
        unsafe_allow_html=True
)        

    st.markdown("## Research Overview")

    st.write(
        "An experimental deep learning project focused on "
        "facial feature extraction, similarity comparison, "
        "and model performance evaluation."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### FaceNet")
        st.write("Facial embeddings and similarity analysis.")

    with col2:
        st.markdown("### ArcFace")
        st.write("Deep learning-based facial feature comparison.")

    with col3:
        st.markdown("### LFW Dataset")
        st.write("Experimental model evaluation using face pairs.")

    st.divider()

    st.markdown("### Additional Research")

    st.write(
        "Explore the Sibling Experiment and twin-pair "
        "similarity analysis in the additional experiments section."
    )

    st.info(
        "This project is an experimental research demonstration, "
        "not a verified identity authentication system."
    )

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


# Models are loaded lazily inside compare_faces().
# This avoids loading large deep-learning models when users visit
# Home, About Project, or the evaluation dashboards.


# -----------------------------------------
# FACE COMPARISON FUNCTION
# -----------------------------------------

def compare_faces(upload1, upload2):

    # Load the cached models only when a face comparison is requested.
    mtcnn, facenet, arcface = load_models()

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
if page == "Face Recognition":
    st.divider()
    st.header("Face Recognition")
    st.caption(
        "FaceNet and ArcFace models are loaded when you start a comparison."
    )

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
if page == "Additional Experiments":
    st.divider()

    st.header("Twin Face Recognition Analysis")
    st.caption(
        "FaceNet and ArcFace models are loaded when you start an analysis."
    )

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
# -----------------------------------------
# ABOUT PROJECT PAGE
# -----------------------------------------

if page == "About Project":

    st.title("About the Project")

    st.subheader("Face Recognition Using FaceNet and ArcFace")

    st.write(
        "This project explores deep learning-based facial "
        "feature extraction and similarity comparison."
    )

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Streamlit
    - FaceNet
    - ArcFace
    - MTCNN
    - OpenCV
    - Labeled Faces in the Wild (LFW) dataset
    """)

    st.subheader("Project Objectives")

    st.write(
        "To compare FaceNet and ArcFace, study facial "
        "similarity, and evaluate model performance using "
        "labelled face-pair datasets."
    )

    st.info(
        "This is an experimental academic project, "
        "not a verified identity authentication system."
    )
# -----------------------------------------
# TWIN PAIR EVALUATION SUMMARY
# -----------------------------------------
if page == "Additional Experiments":
    st.divider()

    st.header("Twin Pair Evaluation Summary")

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
if page == "FaceNet & ArcFace Analysis":
    import pandas as pd
    from pathlib import Path

    st.divider()

    st.header("Model Performance Dashboard")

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

    # Confusion matrix diagrams (independent of the threshold graph)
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
# ==========================================
# MODEL PERFORMANCE COMPARISON DASHBOARD
# ==========================================
if page == "LFW Dataset Evaluation":
    import pandas as pd
    from pathlib import Path
    from sklearn.metrics import confusion_matrix

    st.header("📊 Model Performance Comparison Dashboard")

    PROJECT_DIR = Path(__file__).resolve().parent
    report_path = PROJECT_DIR / "data" / "lfw_200_evaluation_results.csv"

    if report_path.exists():

        results = pd.read_csv(report_path)
        required_lfw_columns = {
            "label", "facenet_prediction", "arcface_prediction"
        }

        if not required_lfw_columns.issubset(results.columns):
            st.error(
                "The LFW CSV is missing one or more required columns: "
                "label, facenet_prediction, arcface_prediction."
            )
            st.stop()

        if results.empty:
            st.warning("The LFW evaluation CSV contains no evaluated pairs.")
            st.stop()

        y_true = results["label"].astype(int)

        models = {
            "FaceNet": "facenet",
            "ArcFace": "arcface"
    }

        metrics = {}

        for model_name, prefix in models.items():

            predictions = results[f"{prefix}_prediction"]

            tn, fp, fn, tp = confusion_matrix(
                y_true, predictions, labels=[0, 1]
            ).ravel()

            accuracy = (tp + tn) / len(y_true) * 100
            far = fp / (fp + tn) * 100 if (fp + tn) else 0
            frr = fn / (fn + tp) * 100 if (fn + tp) else 0

            metrics[model_name] = {
                "Accuracy": round(accuracy, 2),
                "FAR": round(far, 2),
                "FRR": round(frr, 2),
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp
            }

        # Accuracy cards
        st.subheader("Model Accuracy")

        col1, col2 = st.columns(2)

        col1.metric(
            "FaceNet Accuracy",
            f"{metrics['FaceNet']['Accuracy']}%"
        )

        col2.metric(
            "ArcFace Accuracy",
            f"{metrics['ArcFace']['Accuracy']}%"
        )

        # Comparison chart
        st.subheader("Accuracy Comparison")

        accuracy_data = pd.DataFrame({
            "Model": ["FaceNet", "ArcFace"],
            "Accuracy": [
                metrics["FaceNet"]["Accuracy"],
                metrics["ArcFace"]["Accuracy"]
            ]
        }).set_index("Model")

        st.bar_chart(accuracy_data)

        # FAR and FRR
        st.subheader("Error Rate Comparison")

        error_data = pd.DataFrame({
            "Model": ["FaceNet", "ArcFace"],
            "FAR": [
                metrics["FaceNet"]["FAR"],
                metrics["ArcFace"]["FAR"]
            ],
            "FRR": [
                metrics["FaceNet"]["FRR"],
                metrics["ArcFace"]["FRR"]
            ]
        }).set_index("Model")

        st.bar_chart(error_data)

        # Confusion matrices
        st.subheader("Confusion Matrix")

        for model_name in models:

            st.write(f"**{model_name}**")

            m = metrics[model_name]

            matrix = pd.DataFrame(
                [[m["TN"], m["FP"]], [m["FN"], m["TP"]]],
                index=["Actual Different", "Actual Same"],
                columns=["Predicted Different", "Predicted Same"]
            )

            st.dataframe(matrix)

        # Final comparison
        st.subheader("Final Model Comparison")

        comparison = pd.DataFrame(metrics).T

        st.dataframe(comparison, use_container_width=True)

        st.success(
            "Performance comparison completed successfully!"
        )

    else:
        st.warning("LFW evaluation results file was not found.")
        # ==========================================
    # LFW DATASET IMAGE GALLERY
    # ==========================================

    from PIL import Image
    from pathlib import Path

    st.header("🖼️ LFW Dataset Image Gallery")

    PROJECT_DIR = Path(__file__).resolve().parent
    gallery_file = PROJECT_DIR / "data" / "lfw_200_evaluation_results.csv"
    image_root = (
        PROJECT_DIR / "lfw_dataset" / "lfw_home" / "lfw_funneled"
    )

    if gallery_file.exists():

        gallery_df = pd.read_csv(gallery_file)
        gallery_required_columns = {
            "image1", "image2", "label",
            "facenet_prediction", "arcface_prediction",
            "facenet_similarity", "arcface_similarity"
        }

        if not gallery_required_columns.issubset(gallery_df.columns):
            st.warning(
                "The LFW CSV does not contain all columns required "
                "for the image gallery and pair details."
            )
        elif gallery_df.empty:
            st.warning("No LFW pairs are available to display.")
        else:
            pair_number = st.selectbox(
            "Select an LFW test pair",
                range(len(gallery_df)),
                format_func=lambda x: f"Pair {x + 1}"
            )

            selected = gallery_df.iloc[pair_number]

            image1_path = image_root / selected["image1"]
            image2_path = image_root / selected["image2"]

            if image1_path.exists() and image2_path.exists():

                col1, col2 = st.columns(2)

                with col1:
                    st.image(
                        Image.open(image1_path),
                        caption="Image 1",
                        use_container_width=True
                    )

                with col2:
                    st.image(
                        Image.open(image2_path),
                        caption="Image 2",
                        use_container_width=True
                    )

                st.subheader("Pair Evaluation Details")

                actual = int(selected["label"])
                st.write(
                    "Actual relationship:",
                    "Same person" if actual == 1 else "Different people"
                )

                st.write(
                    "FaceNet prediction:",
                    "Same person" if selected["facenet_prediction"] == 1
                    else "Different people"
                )

                st.write(
                    "ArcFace prediction:",
                    "Same person" if selected["arcface_prediction"] == 1
                    else "Different people"
                )

                st.write(
                    f"FaceNet similarity: {selected['facenet_similarity']:.4f}"
                )

                st.write(
                    f"ArcFace similarity: {selected['arcface_similarity']:.4f}"
                )

            else:
                st.error("One or both LFW images could not be found.")

    else:
        st.warning("LFW evaluation CSV not found.")