# Deep Learning-Based Face Recognition System

## Project Overview

This project is a deep learning-based face recognition application that
compares facial features using **FaceNet** and **ArcFace**. The
application allows users to upload two face images, detect faces,
generate facial embeddings, and calculate similarity scores.

The project also includes twin-sibling similarity experiments, model
performance analysis, and an evaluation using the Labeled Faces in the
Wild (LFW) dataset.

## Project Objectives

-   Implement FaceNet and ArcFace for facial feature extraction.
-   Detect and align faces before feature extraction.
-   Compare facial embeddings and display similarity scores.
-   Study facial similarity across twin-sibling image pairs.
-   Evaluate model performance using labelled image pairs.
-   Analyze accuracy, False Acceptance Rate (FAR), and False Rejection
    Rate (FRR).
-   Visualize evaluation results using graphs and confusion matrices.
-   Provide an interactive interface for conducting and reviewing
    experiments.

## Technologies Used

-   Python
-   Streamlit
-   FaceNet
-   ArcFace
-   MTCNN
-   PyTorch
-   InsightFace
-   OpenCV
-   NumPy
-   Pandas
-   Matplotlib
-   Scikit-learn

## Deep Learning Models and Face Detection

### FaceNet

FaceNet converts facial images into numerical feature vectors called
embeddings. The project compares FaceNet embeddings using cosine
similarity.

### ArcFace

ArcFace is a deep learning-based face recognition approach that learns
discriminative facial embeddings using an angular-margin-based loss. The
project uses ArcFace embeddings to calculate a second similarity score
for comparison.

### MTCNN

MTCNN is used to detect and align faces before FaceNet feature
extraction.

## Application Sections

The Streamlit application is organized into separate navigation pages.

### 1. Home

-   Introduces the face recognition research application.
-   Presents the FaceNet and ArcFace-based project.

### 2. Face Recognition

-   Upload two face images.
-   Detect and extract facial features.
-   Calculate FaceNet similarity.
-   Calculate ArcFace similarity.
-   Display preliminary comparison results.

### 3. FaceNet & ArcFace Analysis

-   Review model analysis and performance information.
-   Examine evaluation metrics.
-   View threshold comparisons and confusion-matrix visualizations where
    available.

### 4. LFW Dataset Evaluation

-   Evaluate face pairs from the Labeled Faces in the Wild (LFW)
    dataset.
-   Review the evaluation output generated for the selected LFW pairs.
-   Use this evaluation as an additional dataset-based experiment.

### 5. Additional Experiments

-   Compare twin-sibling image pairs using FaceNet and ArcFace.
-   Review the five-pair twin-sibling experiment.
-   Examine the twin-pair evaluation summary and average similarity
    scores.

### 6. About Project

-   Provides information about the project, its models, and its
    experimental purpose.

## Dataset and Experiments

### Labelled Image-Pair Dataset

The original experimental dataset described in this project contains 26
labelled image pairs:

-   3 same-person pairs.
-   23 different-person pairs.
-   5 twin-sibling pairs included among the different-person
    comparisons.

### LFW Dataset Evaluation

The project also includes an LFW evaluation workflow. The LFW dataset is
used as an additional source of face pairs for experimentation. The
exact evaluation metrics should be taken from the generated LFW
evaluation results rather than assumed from the smaller labelled
dataset.

### Twin-Sibling Experiment

The project includes five twin-sibling image pairs. The experiment
explores how facial similarities between twin siblings may present
challenges for face-recognition systems.

The results are experimental and do not establish that either model can
reliably distinguish all twins.

## Preliminary Evaluation Results

The following results are from the original 26-pair labelled
experimental dataset, using the initial thresholds:

-   FaceNet threshold: `0.7`
-   ArcFace threshold: `0.5`

  Metric                          FaceNet   ArcFace
  ----------------------------- --------- ---------
  Accuracy                         80.77%    80.77%
  False Acceptance Rate (FAR)      21.74%    21.74%
  False Rejection Rate (FRR)           0%        0%

These are preliminary results from a small experimental dataset. They
should not be interpreted as validated real-world performance. The LFW
evaluation is a separate experiment and should be reported
independently.

## Project Structure

The main project structure is organized as follows. Some generated
evaluation files may be present depending on which experiments have been
run.

``` text
face recognition project/
│
├── app.py
├── app_backup.py
├── evaluate_model.py
├── test_arcface.py
├── threshold_analysis.py
├── threshold_visualization.py
├── confusion_matrix.py
├── requirements.txt
│
├── data/
│   ├── face_pairs.csv
│   ├── evaluation_results.csv
│   ├── lfw_200_evaluation_results.csv
│   ├── threshold_comparison.png
│   └── confusion_matrix_comparison.png
│
├── assets/
│   └── face_background.png
│
└── README.md
```

The exact files in the project may vary as experiments and outputs are
added.

## How to Run the Application

Run the following commands in **Windows Command Prompt** from the
project folder.

### Step 1: Open the project folder

``` cmd
cd /d "C:\Users\hi\OneDrive\Desktop\face recognition project"
```

### Step 2: Activate the virtual environment

``` cmd
.venv\Scripts\activate
```

### Step 3: Run the Streamlit application

``` cmd
streamlit run app.py
```

### Step 4: Open the application

Open the local URL displayed in the terminal. It is usually:

``` text
http://localhost:8501
```

## Limitations and Future Improvements

-   Increase the size and diversity of evaluation datasets.
-   Include more same-person and different-person image pairs.
-   Keep training, validation, and test data appropriately separated
    when developing and evaluating models.
-   Select and validate thresholds using suitable validation data.
-   Study performance under different lighting, pose, and image-quality
    conditions.
-   Expand experiments involving twin siblings.
-   Compare results across the labelled dataset and the LFW dataset
    independently.

## Conclusion

This project demonstrates an interactive implementation of FaceNet and
ArcFace for facial similarity analysis. It combines face detection,
embedding extraction, similarity comparison, twin-sibling experiments,
and dataset-based performance evaluation in a Streamlit application.

The project is an experimental study and its similarity scores and
evaluation metrics should not be treated as proof of a person's identity
or as validated real-world identification performance.
