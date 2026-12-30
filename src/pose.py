import csv
import time

from pathlib import Path
from datetime import datetime

import cv2
import torch

from ultralytics import YOLO
from motion import MotionAnalyzer


# ==================================================
# 1. Configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "yolo11n-pose.pt"
LOG_PATH = ROOT / "logs"

CAMERA_INDEX = 0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


# ==================================================
# 2. Main
# ==================================================

def main():

    # ----------------------------------------------
    # Device information
    # ----------------------------------------------

    print("=" * 50)
    print("Motion Pet - YOLO Pose")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():

        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print("=" * 50)

    # ----------------------------------------------
    # Model initialization
    # ----------------------------------------------

    model = YOLO(str(MODEL_PATH))

    model.to(DEVICE)

    analyzer = MotionAnalyzer()

    # ----------------------------------------------
    # Camera initialization
    # ----------------------------------------------

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            "카메라를 열 수 없습니다."
        )

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT
    )

    # ----------------------------------------------
    # CSV initialization
    # ----------------------------------------------

    LOG_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    csv_path = LOG_PATH / f"motion_{timestamp}.csv"

    print(f"Log file: {csv_path}")

    # ----------------------------------------------
    # Timer
    # ----------------------------------------------

    start_time = time.perf_counter()

    previous_time = None
    fps = 0.0

    try:

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as log_file:

            writer = csv.writer(log_file)

            writer.writerow([
                "elapsed_sec",
                "motion"
            ])

            while True:

                # ==================================
                # Camera input
                # ==================================

                ret, frame = cap.read()

                if not ret:
                    break

                now = time.perf_counter()

                frame = cv2.flip(frame, 1)

                # ==================================
                # FPS calculation
                # ==================================

                if previous_time is not None:

                    dt = now - previous_time

                    if dt > 0:

                        current_fps = 1.0 / dt

                        fps = (
                            0.9 * fps
                            + 0.1 * current_fps
                        )

                previous_time = now

                # ==================================
                # YOLO Pose inference
                # ==================================

                results = model.predict(
                    frame,
                    imgsz=640,
                    conf=0.5,
                    device=DEVICE,
                    verbose=False
                )

                result = results[0]

                annotated_frame = result.plot()

                # ==================================
                # Motion analysis
                # ==================================

                motion = 0.0
                valid_keypoints = 0

                keypoints = result.keypoints

                if (
                    keypoints is not None
                    and len(keypoints) > 0
                    and keypoints.conf is not None
                ):

                    points = (
                        keypoints.xyn[0]
                        .cpu()
                        .numpy()
                    )

                    confidence = (
                        keypoints.conf[0]
                        .cpu()
                        .numpy()
                    )

                    motion = analyzer.update(
                        points,
                        confidence
                    )

                    valid_keypoints = int(
                        (confidence >= 0.5).sum()
                    )

                else:

                    analyzer.reset()

                # ==================================
                # CSV recording
                # ==================================

                writer.writerow([
                    round(now - start_time, 4),
                    round(motion, 6)
                ])

                # ==================================
                # Display information
                # ==================================

                cv2.rectangle(
                    annotated_frame,
                    (10, 10),
                    (340, 155),
                    (0, 0, 0),
                    -1
                )

                status_lines = [
                    f"Device: {DEVICE}",
                    f"FPS: {fps:.1f}",
                    f"Motion: {motion:.6f}",
                    f"Keypoints: {valid_keypoints}/17"
                ]

                for i, line in enumerate(status_lines):

                    cv2.putText(
                        annotated_frame,
                        line,
                        (20, 40 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                # ==================================
                # Terminal output
                # ==================================

                print(
                    f"\rDevice: {DEVICE} | "
                    f"FPS: {fps:.1f} | "
                    f"Motion: {motion:.6f} | "
                    f"Keypoints: {valid_keypoints}/17",
                    end="",
                    flush=True
                )

                # ==================================
                # Window
                # ==================================

                cv2.imshow(
                    "Motion Pet - Pose",
                    annotated_frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:

        cap.release()
        cv2.destroyAllWindows()

        print("\n" + "=" * 50)
        print("Program terminated")
        print(f"Log saved: {csv_path}")
        print("=" * 50)


# ==================================================
# Entry point
# ==================================================

if __name__ == "__main__":
    main()