print("STEP 1: Python started", flush=True)

import torch
print("STEP 2: PyTorch loaded", flush=True)

import pandas as pd
print("STEP 3: Pandas loaded", flush=True)

from facenet_pytorch import MTCNN, InceptionResnetV1
print("STEP 4: FaceNet imported", flush=True)

import numpy as np
from pathlib import Path
from PIL import Image

print("STEP 5: Other libraries loaded", flush=True)

data = pd.read_csv("data/lfw_devtrain_pairs.csv").head(10)
print("STEP 6: CSV loaded", flush=True)

mtcnn = MTCNN(image_size=160, margin=20, device="cpu")
print("STEP 7: MTCNN loaded", flush=True)

model = InceptionResnetV1(pretrained="vggface2").eval()
print("STEP 8: FaceNet model loaded", flush=True)

print("SUCCESS: Diagnostic test completed!", flush=True)