# Face Recognition System — Model Evaluation Report

## 1. Project Overview

This project implements a deep learning face recognition system using FaceNet and ArcFace.

The system detects faces, extracts facial embeddings, compares two images using cosine similarity, and displays preliminary similarity results through a Streamlit web application.

## 2. Technologies and Models Used

### FaceNet
- Architecture: InceptionResnetV1
- Pretrained weights: VGGFace2
- Face detection and alignment: MTCNN
- Similarity measure: Cosine similarity
- Evaluation threshold: 0.7

### ArcFace
- Framework: InsightFace
- Model: buffalo_l
- Face detection: InsightFace detector
- Similarity measure: Dot product of normalized embeddings
- Evaluation threshold: 0.5

### Application
- Python
- PyTorch
- OpenCV
- Streamlit
- NumPy
- Pillow

## 3. Test Dataset

The automated evaluation used 21 labeled image pairs created from seven images.

| Pair category | Number of pairs |
|---|---:|
| Same-person pairs | 3 |
| Different-person pairs | 18 |
| Total | 21 |

Labels:
- 1 = Same person
- 0 = Different people

The pairs were constructed from the available images and are not independent samples.

## 4. Automated Evaluation Results

### FaceNet

| Metric | Result |
|---|---:|
| Threshold | 0.7 |
| Accuracy | 100.00% |
| True Positives (TP) | 3 |
| True Negatives (TN) | 18 |
| False Positives (FP) | 0 |
| False Negatives (FN) | 0 |
| False Acceptance Rate (FAR) | 0.00% |

### ArcFace

| Metric | Result |
|---|---:|
| Threshold | 0.5 |
| Accuracy | 100.00% |
| True Positives (TP) | 3 |
| True Negatives (TN) | 18 |
| False Positives (FP) | 0 |
| False Negatives (FN) | 0 |
| False Acceptance Rate (FAR) | 0.00% |

These results describe performance on the current small evaluation set. They do not establish real-world accuracy.

## 5. Manual Website Testing

The following results were observed while testing the Streamlit application.

| Test case | FaceNet similarity | ArcFace similarity | Observed result |
|---|---:|---:|---|
| Same person, different styles and angles | 0.7747 | 0.5811 | Both Possible Match |
| Different people, test 1 | -0.1403 | 0.0897 | Both Low Similarity |
| Different people, test 2 | 0.4272 | 0.4667 | Both Low Similarity |

The scores are cosine similarity values, not percentages of identity confidence.

## 6. Results Analysis

Both models successfully produced similarity scores in the application.

During manual testing, both models classified the tested same-person pair as a possible match and the two tested different-person pairs as low similarity.

The automated evaluation also reported 100% accuracy at the selected thresholds. However, only three same-person pairs were available, and the pairs were derived from a small set of seven images.

The results are preliminary. They should not be interpreted as proof of performance on unseen people or real-world images.

## 7. Current Limitations

- The dataset contains only seven original images.
- Image pairs derived from the same images are not independent samples.
- Only three same-person pairs were included in the automated evaluation.
- Lighting, pose, image quality, and demographic variation are limited.
- The thresholds have not been validated on a separate dataset.
- The system produces similarity-based predictions, not verified identity decisions.

## 8. Future Improvements

- Collect a larger, diverse, correctly labeled dataset with appropriate consent.
- Evaluate on an independent test dataset.
- Validate thresholds separately for FaceNet and ArcFace.
- Measure precision, recall, false acceptance rate, and false rejection rate.
- Test different lighting conditions, facial angles, and image qualities.
- Compare the models using the same evaluation pairs.

## 9. Conclusion

The project successfully integrates FaceNet and ArcFace into a Streamlit face comparison application.

Both models generate cosine similarity scores and preliminary predictions. The automated evaluation reported 100% accuracy on the current 21 image pairs, and manual testing demonstrated the comparison workflow.

Further evaluation on a larger, independent dataset is necessary before making claims about real-world performance.