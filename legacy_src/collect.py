import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO
from motion import MotionAnalyzer


# ==================================================
# Configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "yolo11n-pose.pt"

CAMERA_INDEX = 0
PREPARE_SEC = 5
RECORD_SEC = 30

ACTIONS = [
    ("idle", "Stay still"),
    ("head", "Move your head"),
    ("typing", "Type on keyboard"),
    ("wave", "Wave your hand"),
    ("active", "Move your arms and body"),
]


# ==================================================
# Display
# ==================================================

def draw_status(frame, lines, color):

    height = 20 + len(lines) * 30

    cv2.rectangle(
        frame,
        (0, 0),
        (frame.shape[1], height),
        (0, 0, 0),
        -1
    )

    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (15, 30 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )

    cv2.imshow("Motion Pet - Data Collection", frame)

    return (cv2.waitKey(1) & 0xFF) != ord("q")


# ==================================================
# Preparation
# ==================================================

def prepare(cap, action, index):

    start = time.perf_counter()

    while True:

        elapsed = time.perf_counter() - start
        remaining = PREPARE_SEC - elapsed

        if remaining <= 0:
            return True

        ret, frame = cap.read()

        if not ret:
            return False

        frame = cv2.flip(frame, 1)

        running = draw_status(
            frame,
            [
                f"Action {index}/{len(ACTIONS)}: {action}",
                f"PREPARE: {remaining:.1f} sec",
                "Recording will start automatically"
            ],
            (0, 255, 255)
        )

        if not running:
            return False


# ==================================================
# Recording
# ==================================================

def record(cap, model, action, name, save_dir, index):

    analyzer = MotionAnalyzer()

    csv_path = save_dir / f"{name}.csv"

    start = time.perf_counter()
    previous_time = None
    frame_count = 0

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "frame",
            "elapsed_sec",
            "frame_dt_sec",
            "action",
            "person_detected",
            "motion"
        ])

        while True:

            ret, frame = cap.read()

            if not ret:
                return False

            now = time.perf_counter()
            elapsed = now - start

            if elapsed >= RECORD_SEC:
                break

            dt = (
                now - previous_time
                if previous_time is not None
                else 0.0
            )

            previous_time = now

            frame = cv2.flip(frame, 1)

            results = model.predict(
                frame,
                imgsz=640,
                conf=0.5,
                verbose=False
            )

            result = results[0]
            annotated = result.plot()

            motion = None
            detected = False

            keypoints = result.keypoints

            if keypoints is not None and len(keypoints) > 0:

                detected = True

                points = keypoints.xyn[0].cpu().numpy()
                confidence = keypoints.conf[0].cpu().numpy()

                motion = analyzer.update(
                    points,
                    confidence
                )

            else:
                analyzer.reset()

            frame_count += 1

            writer.writerow([
                frame_count,
                round(elapsed, 4),
                round(dt, 6),
                name,
                int(detected),
                round(motion, 6) if motion is not None else ""
            ])

            # 30프레임마다 디스크 기록
            if frame_count % 30 == 0:
                file.flush()

            motion_text = (
                f"{motion:.6f}"
                if motion is not None
                else "N/A"
            )

            running = draw_status(
                annotated,
                [
                    f"Action {index}/{len(ACTIONS)}: {action}",
                    f"REC: {elapsed:.1f}/{RECORD_SEC} sec",
                    f"Motion: {motion_text}",
                    f"Frames: {frame_count}"
                ],
                (0, 255, 0)
            )

            if not running:
                print(f"Cancelled: {csv_path}")
                return False

    print(f"Saved: {csv_path} ({frame_count} frames)")

    return True


# ==================================================
# Main
# ==================================================

def main():

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    save_dir = ROOT / "logs" / f"session_{timestamp}"
    save_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open camera")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    completed = 0

    print("=" * 50)
    print("Motion Pet - Automatic Data Collection")
    print(f"Save directory: {save_dir}")
    print("Press Q to stop.")
    print("=" * 50)

    try:

        for index, (name, action) in enumerate(ACTIONS, 1):

            print(f"\n[{index}/{len(ACTIONS)}] {action}")

            if not prepare(cap, action, index):
                break

            if not record(
                cap,
                model,
                action,
                name,
                save_dir,
                index
            ):
                break

            completed += 1

    finally:

        cap.release()
        cv2.destroyAllWindows()

        print("\n" + "=" * 50)
        print(f"Completed: {completed}/{len(ACTIONS)}")
        print(f"Results: {save_dir}")
        print("=" * 50)


if __name__ == "__main__":
    main()