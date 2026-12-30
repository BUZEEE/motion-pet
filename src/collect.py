import csv
import time

from datetime import datetime
from pathlib import Path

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

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

CAMERA_INDEX = 0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

PREPARE_SEC = 5
RECORD_SEC = 30

DETECTION_CONF = 0.5
KEYPOINT_CONF = 0.5

ACTIONS = [
    ("idle", "Stay still"),
    ("head", "Move your head"),
    ("typing", "Type on keyboard"),
    ("wave", "Wave your hand"),
    ("active", "Move your arms and body"),
    ("coverFace", "")
]


# ==================================================
# 2. COCO Keypoint Names
# ==================================================

KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


# ==================================================
# 3. CSV Header
# ==================================================

CSV_HEADER = [
    "frame",
    "elapsed_sec",
    "frame_dt_sec",
    "action",
    "person_detected",
    "motion",
    "frame_width",
    "frame_height",
    "person_conf",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "valid_keypoints",
]

for name in KEYPOINT_NAMES:

    CSV_HEADER.extend([
        f"{name}_x",
        f"{name}_y",
        f"{name}_conf"
    ])


# ==================================================
# 4. Device Information
# ==================================================

def print_device_info():

    print("=" * 50)
    print("Motion Pet - Data Collection v3")
    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {DEVICE}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():

        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

        memory = (
            torch.cuda.get_device_properties(0)
            .total_memory / 1024**3
        )

        print(f"VRAM: {memory:.2f} GB")

    print(f"CSV columns: {len(CSV_HEADER)}")
    print("=" * 50)


# ==================================================
# 5. Display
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

    cv2.imshow(
        "Motion Pet - Data Collection",
        frame
    )

    return (cv2.waitKey(1) & 0xFF) != ord("q")


# ==================================================
# 6. Preparation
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
                f"Device: {DEVICE}",
                f"Action {index}/{len(ACTIONS)}: {action}",
                f"PREPARE: {remaining:.1f} sec",
                "Recording starts automatically"
            ],
            (0, 255, 255)
        )

        if not running:
            return False


# ==================================================
# 7. Recording
# ==================================================

def record(cap, model, action, name, save_dir, index):

    analyzer = MotionAnalyzer(
        threshold=KEYPOINT_CONF
    )

    csv_path = save_dir / f"{name}.csv"

    previous_time = None

    frame_count = 0
    detected_count = 0

    fps = 0.0
    duration = 0.0

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(CSV_HEADER)

        start = time.perf_counter()

        while True:

            # --------------------------------------
            # Camera
            # --------------------------------------

            ret, frame = cap.read()

            if not ret:
                return False

            now = time.perf_counter()
            elapsed = now - start

            if elapsed >= RECORD_SEC:
                duration = elapsed
                break

            dt = (
                now - previous_time
                if previous_time is not None
                else 0.0
            )

            previous_time = now

            # --------------------------------------
            # FPS calculation
            # --------------------------------------

            if dt > 0:

                current_fps = 1.0 / dt

                fps = (
                    0.9 * fps
                    + 0.1 * current_fps
                )

            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            # --------------------------------------
            # YOLO Pose inference
            # --------------------------------------

            results = model.predict(
                frame,
                imgsz=640,
                conf=DETECTION_CONF,
                device=DEVICE,
                verbose=False
            )

            result = results[0]

            annotated = result.plot()

            keypoints = result.keypoints
            boxes = result.boxes

            # --------------------------------------
            # Default values
            # --------------------------------------

            detected = False
            motion = None
            person_conf = None

            bbox_values = [""] * 4

            valid_count = 0

            joint_values = [""] * (
                len(KEYPOINT_NAMES) * 3
            )

            # --------------------------------------
            # Keypoint extraction
            # --------------------------------------

            if (
                keypoints is not None
                and len(keypoints) > 0
                and keypoints.conf is not None
                and boxes is not None
                and len(boxes) > 0
            ):

                detected = True
                detected_count += 1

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

                # ----------------------------------
                # Motion analysis
                # ----------------------------------

                motion = analyzer.update(
                    points,
                    confidence
                )

                valid_count = int(
                    (confidence >= KEYPOINT_CONF).sum()
                )

                # ----------------------------------
                # Person confidence
                # ----------------------------------

                person_conf = float(
                    boxes.conf[person_idx].item()
                )

                # ----------------------------------
                # Bounding box
                # ----------------------------------

                bbox = (
                    boxes.xyxyn[person_idx]
                    .cpu()
                    .numpy()
                )

                bbox_values = [
                    round(float(v), 6)
                    for v in bbox
                ]

                # ----------------------------------
                # All 17 keypoints
                # ----------------------------------

                joint_values = []

                for i in range(len(KEYPOINT_NAMES)):

                    x = float(points[i][0])
                    y = float(points[i][1])
                    conf = float(confidence[i])

                    joint_values.extend([
                        round(x, 6),
                        round(y, 6),
                        round(conf, 6)
                    ])

            else:

                analyzer.reset()

            # --------------------------------------
            # CSV recording
            # --------------------------------------

            frame_count += 1

            row = [
                frame_count,
                round(elapsed, 4),
                round(dt, 6),
                name,
                int(detected),

                round(motion, 6)
                if motion is not None else "",

                width,
                height,

                round(person_conf, 6)
                if person_conf is not None else "",

                *bbox_values,

                valid_count,

                *joint_values
            ]

            writer.writerow(row)

            if frame_count % 30 == 0:
                file.flush()

            # --------------------------------------
            # Display
            # --------------------------------------

            motion_text = (
                f"{motion:.6f}"
                if motion is not None
                else "N/A"
            )

            running = draw_status(
                annotated,
                [
                    f"Device: {DEVICE}",
                    f"Action {index}/{len(ACTIONS)}: {action}",
                    f"REC: {elapsed:.1f}/{RECORD_SEC} sec",
                    f"FPS: {fps:.1f}",
                    f"Motion: {motion_text}",
                    f"Keypoints: {valid_count}/17",
                    f"Frames: {frame_count}"
                ],
                (0, 255, 0)
            )

            if not running:

                print(f"Cancelled: {csv_path}")

                return False

    # ----------------------------------------------
    # Recording summary
    # ----------------------------------------------

    average_fps = (
        frame_count / duration
        if duration > 0
        else 0.0
    )

    detection_rate = (
        detected_count / frame_count * 100
        if frame_count > 0
        else 0.0
    )

    print("\n" + "-" * 50)
    print(f"Action: {name}")
    print(f"Frames: {frame_count}")
    print(f"Average FPS: {average_fps:.2f}")
    print(f"Detection rate: {detection_rate:.2f}%")
    print(f"Saved: {csv_path}")
    print("-" * 50)

    return True


# ==================================================
# 8. Main
# ==================================================

def main():

    print_device_info()

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    save_dir = LOG_PATH / f"session_{timestamp}"

    save_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ----------------------------------------------
    # Model
    # ----------------------------------------------

    model = YOLO(str(MODEL_PATH))

    model.to(DEVICE)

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

    completed = 0

    print(f"Save directory: {save_dir}")
    print("Press Q to stop.")

    try:

        # ------------------------------------------
        # Model warm-up
        # ------------------------------------------

        ret, frame = cap.read()

        if not ret:

            raise RuntimeError(
                "Failed to read camera frame"
            )

        print("Warming up model...")

        model.predict(
            cv2.flip(frame, 1),
            imgsz=640,
            conf=DETECTION_CONF,
            device=DEVICE,
            verbose=False
        )

        print("Warm-up completed.")

        # ------------------------------------------
        # Data collection
        # ------------------------------------------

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
        print(f"Device: {DEVICE}")
        print(f"Results: {save_dir}")
        print("=" * 50)


# ==================================================
# Entry point
# ==================================================

if __name__ == "__main__":
    main()