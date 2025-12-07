# train_recognizer.py
import cv2
import numpy as np
import os
import pickle

DATASET_DIR = "dataset"
MODEL_FILE = "trainer.yml"
LABELS_FILE = "labels.pkl"

def make_dataset(path):
    images = []
    labels = []
    label_map = {}  # name -> id
    next_id = 0

    for person_name in sorted(os.listdir(path)):
        person_dir = os.path.join(path, person_name)
        if not os.path.isdir(person_dir):
            continue

        # assign label id
        if person_name not in label_map:
            label_map[person_name] = next_id
            next_id += 1
        label_id = label_map[person_name]

        for fname in os.listdir(person_dir):
            fpath = os.path.join(person_dir, fname)
            # read grayscale image
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            # resize to same size LBPH expects
            img = cv2.resize(img, (200, 200))
            images.append(img)
            labels.append(label_id)

    return images, labels, label_map

if __name__ == "__main__":
    if not os.path.exists(DATASET_DIR):
        print("Dataset directory not found. Run collect_faces.py first.")
        exit()

    images, labels, label_map = make_dataset(DATASET_DIR)
    if len(images) == 0:
        print("No training images found.")
        exit()

    # create LBPH recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create()  # type: ignore[attr-defined]

    # train
    recognizer.train(images, np.array(labels))

    # save model and labels
    recognizer.write(MODEL_FILE)
    with open(LABELS_FILE, "wb") as f:
        pickle.dump(label_map, f)

    print(f"Training complete. Model saved to {MODEL_FILE}. Labels saved to {LABELS_FILE}.")
