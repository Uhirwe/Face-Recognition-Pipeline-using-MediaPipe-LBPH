# collect_faces.py
import cv2
import mediapipe as mp
import os
import time

mp_face = mp.solutions.face_detection

DATASET_DIR = "dataset"
SAMPLES_PER_PERSON = 60   # adjust as needed

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def collect(name):
    ensure_dir(DATASET_DIR)
    person_dir = os.path.join(DATASET_DIR, name)
    ensure_dir(person_dir)

    cap = cv2.VideoCapture(0)
    with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6) as detector:
        count = len(os.listdir(person_dir))
        print(f"Starting capture for '{name}'. Press 'q' to stop early.")
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera read failed — exiting.")
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = detector.process(img_rgb)

            if results.detections:
                # take first detection (if multiple faces, this will capture the first)
                det = results.detections[0]
                bbox_rel = det.location_data.relative_bounding_box
                x = int(bbox_rel.xmin * w)
                y = int(bbox_rel.ymin * h)
                bw = int(bbox_rel.width * w)
                bh = int(bbox_rel.height * h)

                # expand box a little
                pad = 20
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(w, x + bw + pad)
                y2 = min(h, y + bh + pad)

                face = frame[y1:y2, x1:x2]
                face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                face_resized = cv2.resize(face_gray, (200, 200))

                # save
                filename = os.path.join(person_dir, f"{name}_{count:04d}.png")
                cv2.imwrite(filename, face_resized)
                count += 1

                # visual feedback
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Saved: {count}/{SAMPLES_PER_PERSON}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            else:
                cv2.putText(frame, "No face detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Collect Faces (press 'q' to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

            if count >= SAMPLES_PER_PERSON:
                print(f"Collected {SAMPLES_PER_PERSON} images for '{name}'.")
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    person_name = input("Enter person name (no spaces): ").strip()
    if person_name == "":
        print("Invalid name. Exiting.")
    else:
        collect(person_name)
