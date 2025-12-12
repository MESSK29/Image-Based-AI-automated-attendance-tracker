from deepface import DeepFace
import os
import cv2
import numpy as np
from numpy.linalg import norm

# -----------------------
# CONFIG
# -----------------------
DATASET_FOLDER = r"D:\projects\project 14 face recognisation\static\3rd_year\csm_b"
TEST_IMAGE = r"C:\Users\Ranjit Kumar\OneDrive\Desktop\c.jpg"

# -----------------------
# BUILD DATASET EMBEDDINGS
# -----------------------
dataset_embeddings = {}
print(f"Building embeddings from dataset: {DATASET_FOLDER}")

for fname in os.listdir(DATASET_FOLDER):
    roll, ext = os.path.splitext(fname)
    if ext.lower() not in [".jpg", ".jpeg", ".png"]:
        continue
    path = os.path.join(DATASET_FOLDER, fname)
    try:
        emb = DeepFace.represent(
            img_path=path,
            model_name="ArcFace",
            detector_backend="retinaface",
            enforce_detection=False
        )[0]["embedding"]
        dataset_embeddings[roll] = emb
        print(f"✅ Embedded: {roll}")
    except Exception as e:
        print(f"⚠️ Skipping {path}: {e}")

print(f"Total embeddings built: {len(dataset_embeddings)}")

# -----------------------
# TEST IMAGE RECOGNITION
# -----------------------
print(f"\nTesting with: {TEST_IMAGE}")

try:
    faces = DeepFace.represent(
        img_path=TEST_IMAGE,
        model_name="ArcFace",
        detector_backend="retinaface",
        enforce_detection=False
    )

    img = cv2.imread(TEST_IMAGE)
    recognized_faces = []

    def cosine_similarity(a, b):
        return np.dot(a, b) / (norm(a) * norm(b))

    for i, face in enumerate(faces):
        # filter out very small detections (noise)
        x, y, w, h = face["facial_area"].values()
        if w < 40 or h < 40:
            continue  

        test_emb = face["embedding"]

        # find best match in dataset
        best_match, best_score = None, -1
        for roll, emb in dataset_embeddings.items():
            sim = cosine_similarity(test_emb, emb)
            if sim > best_score:
                best_score = sim
                best_match = roll

        recognized_faces.append((best_match, best_score))

        # draw bounding box for debug
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(img, f"{best_match}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # save debug image
    cv2.imwrite("debug_faces.jpg", img)
    print("✅ Debug image saved as debug_faces.jpg")

    # print results
    print("\n🎯 Recognized Faces:")
    for roll, score in recognized_faces:
        print(f" - {roll} (similarity {score:.4f})")

except Exception as e:
    print(f"❌ Failed on test image: {e}")
