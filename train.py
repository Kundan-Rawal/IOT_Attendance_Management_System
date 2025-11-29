import cv2
import os
import numpy as np
from pathlib import Path
import csv

# PATHS
BASE_DIR = Path.home() / "attendance_project"
FACES_DIR = BASE_DIR / "faces"
MODEL_PATH = BASE_DIR / "model.yml"
LABELS_PATH = BASE_DIR / "labels.csv"

def train():
    print(f"--- Training Start ---")
    print(f"Scanning: {FACES_DIR}")

    if not FACES_DIR.exists():
        print("[ERROR] Faces directory not found. Run CaptureFace.py first.")
        return

    # Initialize Face Detector
    # We use Haar Cascade to isolate the face before training
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    faces_data = []
    ids = []
    label_map = {}
    current_id = 0

    # Scan folders
    for person_dir in FACES_DIR.iterdir():
        if not person_dir.is_dir():
            continue
        
        person_name = person_dir.name
        print(f"Processing: {person_name} (ID: {current_id})")
        label_map[current_id] = person_name

        image_paths = list(person_dir.glob("*.jpg"))
        if not image_paths:
            print(f"  [WARNING] No images found for {person_name}")
            continue

        for image_path in image_paths:
            # Read image as grayscale
            img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            # Detect face in the training image to ensure quality
            faces = face_cascade.detectMultiScale(img, 1.1, 5)

            for (x, y, w, h) in faces:
                # Crop the face and resize to standard size
                face_roi = img[y:y+h, x:x+w]
                face_roi = cv2.resize(face_roi, (200, 200))
                
                faces_data.append(face_roi)
                ids.append(current_id)
                # We only need one face per image for training
                break 
        
        current_id += 1

    if not faces_data:
        print("[ERROR] No faces found in any folder. Capture images first!")
        return

    print(f"Training on {len(faces_data)} faces...")

    # LBPH Recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces_data, np.array(ids))

    # Save Model
    recognizer.write(str(MODEL_PATH))
    print(f"[SUCCESS] Model saved to: {MODEL_PATH}")

    # Save Labels
    with open(LABELS_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        for id_, name in label_map.items():
            writer.writerow([id_, name])
    print(f"[SUCCESS] Labels saved to: {LABELS_PATH}")

if __name__ == "__main__":
    train()