import time

from pathlib import Path

import cv2
import torch
import joblib
import numpy as np

from ultralytics import YOLO
from motion import MotionAnalyzer


# ==================================================
# 1. Configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

POSE_MODEL_PATH = (
    ROOT / "models" / "yolo11n-pose.pt"
)

MOTION_MODEL_PATH = (
    ROOT / "models" / "motion_classifier.joblib"
)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

CAMERA_INDEX = 0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

MIN_FRAMES = 10

COLORS = {
    "LOW": (255, 180, 0),
    "NORMAL": (0, 255, 0),
    "HIGH": (0, 0, 255),
    "WAITING": (150, 150, 150),
    "ABSENT": (150, 150, 150)
}


# ==================================================
# 2. Motion Classifier
# ==================================================

class MotionClassifier:

    def __init__(self, model_path):

        checkpoint = joblib.load(model_path)

        self.model = checkpoint["model"]
        self.feature_names = checkpoint["features"]
        self.window_sec = checkpoint["window_sec"]

        self.reset()

    def reset(self):

        self.buffer = []
        self.start_time = None

        self.state = "WAITING"
        self.probability = 0.0

    def extract_features(self):

        values = np.asarray(
            self.buffer,
            dtype=float
        )

        features = {
            "mean": np.mean(values),
            "std": np.std(values),
            "median": np.median(values),
            "max": np.max(values),
            "p95": np.percentile(values, 95)
        }

        return np.array([[
            features[name]
            for name in self.feature_names
        ]])

    def update(self, motion, now):

        if self.start_time is None:
            self.start_time = now

        elapsed = now - self.start_time

        # 기존 1초 구간의 추론
        if elapsed >= self.window_sec:

            if len(self.buffer) >= MIN_FRAMES:

                features = self.extract_features()

                probabilities = (
                    self.model.predict_proba(features)[0]
                )

                index = int(
                    np.argmax(probabilities)
                )

                self.state = str(
                    self.model.classes_[index]
                )

                self.probability = float(
                    probabilities[index]
                )

                print(
                    f"Activity: {self.state:6s} | "
                    f"Probability: {self.probability:.2%} | "
                    f"Frames: {len(self.buffer)}"
                )

            else:

                self.state = "WAITING"
                self.probability = 0.0

            self.buffer.clear()
            self.start_time = now

        # 새로운 프레임 추가
        self.buffer.append(motion)

        return self.state, self.probability


# ==================================================
# 3. Display
# ==================================================

def draw_status(
    frame,
    state,
    probability,
    motion,
    fps,
    valid_keypoints
):

    color = COLORS.get(
        state,
        (255, 255, 255)
    )

    cv2.rectangle(
        frame,
        (10, 10),
        (380, 225),
        (0, 0, 0),
        -1
    )

    lines = [
        f"Device: {DEVICE}",
        f"FPS: {fps:.1f}",
        f"Motion: {motion:.6f}",
        f"Keypoints: {valid_keypoints}/17",
        f"Activity: {state}",
        f"Probability: {probability:.1%}"
    ]

    for i, line in enumerate(lines):

        cv2.putText(
            frame,
            line,
            (20, 40 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )


# ==================================================
# 4. Main
# ==================================================

def main():

    print("=" * 50)
    print("Motion Pet - Live Classification")
    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print("=" * 50)

    # ----------------------------------------------
    # Model initialization
    # ----------------------------------------------

    pose_model = YOLO(
        str(POSE_MODEL_PATH)
    )

    pose_model.to(DEVICE)

    analyzer = MotionAnalyzer()

    classifier = MotionClassifier(
        MOTION_MODEL_PATH
    )

    # ----------------------------------------------
    # Camera
    # ----------------------------------------------

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            "Cannot open camera"
        )

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT
    )

    previous_time = None
    previous_detected = False

    fps = 0.0

    try:

        # ------------------------------------------
        # GPU warm-up
        # ------------------------------------------

        ret, frame = cap.read()

        if not ret:
            raise RuntimeError("Cannot read frame")

        print("Warming up model...")

        pose_model.predict(
            cv2.flip(frame, 1),
            imgsz=640,
            conf=0.5,
            device=DEVICE,
            verbose=False
        )

        print("Ready.")

        while True:

            # --------------------------------------
            # Camera input
            # --------------------------------------

            ret, frame = cap.read()

            if not ret:
                break

            now = time.perf_counter()

            frame = cv2.flip(frame, 1)

            # --------------------------------------
            # FPS
            # --------------------------------------

            if previous_time is not None:

                dt = now - previous_time

                if dt > 0:

                    fps = (
                        fps * 0.9
                        + (1.0 / dt) * 0.1
                    )

            previous_time = now

            # --------------------------------------
            # YOLO inference
            # --------------------------------------

            results = pose_model.predict(
                frame,
                imgsz=640,
                conf=0.5,
                device=DEVICE,
                verbose=False
            )

            result = results[0]

            annotated = result.plot()

            keypoints = result.keypoints
            boxes = result.boxes

            motion = 0.0
            valid_keypoints = 0

            # --------------------------------------
            # Motion extraction
            # --------------------------------------

            detected = (
                keypoints is not None
                and len(keypoints) > 0
                and keypoints.conf is not None
                and boxes is not None
                and len(boxes) > 0
            )

            if detected:

                person_idx = int(
                    boxes.conf.argmax().item()
                )

                points = (
                    keypoints.xyn[person_idx]
                    .cpu()
                    .numpy()
                )

                confidence = (
                    keypoints.conf[person_idx]
                    .cpu()
                    .numpy()
                )

                valid_keypoints = int(
                    (confidence >= 0.5).sum()
                )

                motion = analyzer.update(
                    points,
                    confidence
                )

                # 초기화 프레임은 추론에서 제외
                if previous_detected:

                    state, probability = (
                        classifier.update(
                            motion,
                            now
                        )
                    )

                else:

                    classifier.reset()

                    state = "WAITING"
                    probability = 0.0

            else:

                analyzer.reset()
                classifier.reset()

                state = "ABSENT"
                probability = 0.0

            previous_detected = detected

            # --------------------------------------
            # Display
            # --------------------------------------

            draw_status(
                annotated,
                state,
                probability,
                motion,
                fps,
                valid_keypoints
            )

            cv2.imshow(
                "Motion Pet - Live Classification",
                annotated
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()

        print("Program terminated.")


# ==================================================
# Entry point
# ==================================================

if __name__ == "__main__":
    main()