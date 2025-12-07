# recognize.py
import cv2
import mediapipe as mp
import pickle
import os
import numpy as np

MODEL_FILE = "trainer.yml"
LABELS_FILE = "labels.pkl"

# load label map (name -> id). We'll invert to id->name.
if not os.path.exists(MODEL_FILE) or not os.path.exists(LABELS_FILE):
    print("Model or label file missing. Run training first.")
    exit()

with open(LABELS_FILE, "rb") as f:
    label_map = pickle.load(f)
id_to_name = {v: k for k, v in label_map.items()}

# load recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_FILE)

mp_face = mp.solutions.face_detection

cap = cv2.VideoCapture(0)
with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6) as detector:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = detector.process(img_rgb)
        if results.detections:
            for det in results.detections:
                bbox_rel = det.location_data.relative_bounding_box
                x = int(bbox_rel.xmin * w)
                y = int(bbox_rel.ymin * h)
                bw = int(bbox_rel.width * w)
                bh = int(bbox_rel.height * h)

                pad = 20
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(w, x + bw + pad)
                y2 = min(h, y + bh + pad)

                face = frame[y1:y2, x1:x2]
                if face.size == 0:
                    continue
                face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                face_resized = cv2.resize(face_gray, (200, 200))

                # predict
                label_id, confidence = recognizer.predict(face_resized)
                # LBPH: lower confidence means better match. We'll set a threshold.
                THRESHOLD = 70.0

                if confidence < THRESHOLD:
                    name = id_to_name.get(label_id, "Unknown")
                    text = f"{name} ({confidence:.1f})"
                    color = (0, 255, 0)
                else:
                    name = "Unknown"
                    text = f"{name} ({confidence:.1f})"
                    color = (0, 0, 255)

                # Draw box + label
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        else:
            cv2.putText(frame, "No face detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Face Recognition (MediaPipe + LBPH)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
