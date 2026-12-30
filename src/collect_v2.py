"""Motion Pet V2: labelled temporal pose collection. Python 3.10+.
Only CSV joint measurements and session metadata are saved, not camera images.
Run from src: python collect_v2.py
"""
import argparse
import csv
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

JOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
CLASSES = ("idle", "active", "head", "wave", "face_cover", "chin_rest")
INSTRUCTIONS = (
    "Sit normally; natural breathing is OK.",
    "Move your upper body and arms naturally.",
    "Turn or tilt your head naturally.",
    "Raise one hand and wave side to side.",
    "Start neutral; raise BOTH hands to your face; hold.",
    "Start neutral; rest your chin on one hand.",
)
HEADER = ["session_id", "label", "clip_id", "frame", "t_ms", "width", "height",
          "detected", "person_count", "person_conf"] + [
    f"{joint}_{field}" for joint in JOINTS for field in ("x", "y", "conf")]
SCHEMA_VERSION = 2

def finite_number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    return value if math.isfinite(value) else ""

def frame_row(session_id, label, clip_id, frame, elapsed, width, height,
              xy=None, confidence=None, person_count=0, person_conf=None):
    detected = xy is not None and confidence is not None and len(xy) == len(confidence) == 17
    values = [session_id, label, clip_id, frame, round(elapsed * 1000, 3),
              width, height, int(detected), person_count, finite_number(person_conf)]
    if not detected:
        return values + [""] * 51
    for (x, y), c in zip(xy, confidence):
        values.extend((finite_number(x), finite_number(y), finite_number(c)))
    return values

BLOCKING_WARNINGS = frozenset(("empty", "low_frame_count", "low_detection"))

def requires_review(report):
    return bool(BLOCKING_WARNINGS.intersection(report["warnings"]))

def quality(rows, threshold=.5):
    n = len(rows)
    if not n:
        return {"frames": 0, "detected_ratio": 0., "multi_person_ratio": 0.,
                "upper_body_ratio": 0., "shoulders_wrists_ratio": 0., "mean_conf": None,
                "duration_s": 0., "fps": 0., "warnings": ["empty"]}
    def confident(r, j):
        c = r[10 + j*3 + 2]
        return c != "" and c >= threshold
    confidences = [r[10+j*3+2] for r in rows for j in range(17)
                   if r[10+j*3+2] != ""]
    duration = (rows[-1][4]-rows[0][4])/1000
    detection = sum(r[7] for r in rows)/n
    multi = sum(r[8]>1 for r in rows)/n
    upper = sum(all(confident(r,j) for j in (5,6,7,8,9,10)) for r in rows)/n
    wrists = sum(all(confident(r,j) for j in (5,6,9,10)) for r in rows)/n
    warnings = []
    if n < 12: warnings.append("low_frame_count")
    if detection < .8: warnings.append("low_detection")
    if wrists < .65: warnings.append("low_shoulder_wrist_visibility")
    if multi > 0: warnings.append("multiple_people")
    return {"frames": n, "detected_ratio": detection, "multi_person_ratio": multi,
            "upper_body_ratio": upper, "shoulders_wrists_ratio": wrists,
            "mean_conf": sum(confidences)/len(confidences) if confidences else None,
            "duration_s": duration, "fps": (n-1)/duration if duration>0 else 0.,
            "warnings": warnings}

class Session:
    def __init__(self, output, session_id, samples, duration, countdown, model, camera):
        self.id = session_id or datetime.now().strftime("session_%Y%m%d_%H%M%S_%f")
        if not re.fullmatch(r"session_[A-Za-z0-9_-]+", self.id):
            raise ValueError("Session ID must start with session_ and contain only letters, digits, _ or -.")
        self.folder = Path(output) / self.id
        self.samples, self.duration = samples, duration
        metadata = {"schema_version": SCHEMA_VERSION, "session_id": self.id,
                    "classes": list(CLASSES), "samples_per_class": samples,
                    "duration_s": duration, "countdown_s": countdown,
                    "model": str(model), "camera": camera, "mirrored": True,
                    "coordinate_unit": "pixel", "timestamp_unit": "millisecond",
                    "confidence_source": "Ultralytics Results.keypoints.conf",
                    "quality_threshold": .5,
                    "created_at": datetime.now().astimezone().isoformat()}
        meta = self.folder / "session.json"
        if self.folder.exists():
            if not meta.is_file():
                raise ValueError(f"Not a valid V2 session: {self.folder}")
            previous = json.loads(meta.read_text(encoding="utf-8"))
            for key in ("schema_version", "session_id", "classes", "samples_per_class",
                        "duration_s", "countdown_s", "model", "camera"):
                if previous.get(key) != metadata[key]:
                    raise ValueError(f"Resume setting differs: {key} (previous={previous.get(key)!r}).")
        else:
            if session_id:
                raise ValueError(f"Session not found: {self.folder}")
            self.folder.mkdir(parents=True, exist_ok=False)
            meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for label in CLASSES:
            (self.folder / label).mkdir(exist_ok=True)

    def clips(self, label):
        return sorted(p for p in (self.folder/label).glob("clip_*.csv")
                      if re.fullmatch(r"clip_\d+\.csv", p.name))

    def counts(self):
        return {label: len(self.clips(label)) for label in CLASSES}

    def next_id(self, label):
        return f"clip_{1+max((int(p.stem.split('_')[1]) for p in self.clips(label)), default=0):03}"

    def save(self, label, clip_id, rows):
        if not rows or len(self.clips(label)) >= self.samples:
            raise ValueError("No rows or class already completed.")
        if any(len(r) != len(HEADER) or r[:3] != [self.id,label,clip_id] for r in rows):
            raise ValueError("Invalid row schema or mixed clip identifiers.")
        report = quality(rows)
        path = self.folder / label / f"{clip_id}.csv"
        # Write exclusively: existing recordings can never be overwritten.
        with path.open("x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)
            writer.writerows(rows)
        path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return path, report

def select_first_unfinished(counts, target):
    return next((i for i, label in enumerate(CLASSES) if counts[label] < target), 0)

def next_after_save(counts, selected, target):
    """Select next unfinished class only once current class is complete."""
    if counts[CLASSES[selected]] < target:
        return selected, False
    new = select_first_unfinished(counts, target)
    return new, new != selected

def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=root/"models"/"yolo11n-pose.pt")
    parser.add_argument("--output", type=Path, default=root/"logs"/"gesture_dataset_v2")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--samples", type=int, default=30, help="Clips per class in this session.")
    parser.add_argument("--duration", type=float, default=2.5)
    parser.add_argument("--countdown", type=float, default=1.5)
    parser.add_argument("--resume", metavar="SESSION_ID")
    parser.add_argument("--auto", action="store_true", help="Automatically collect all remaining classes.")
    parser.add_argument("--class-countdown", type=float, default=5., help="Preparation seconds before a new class.")
    args = parser.parse_args()
    if args.samples < 1 or not math.isfinite(args.duration) or args.duration < 1 or not math.isfinite(args.countdown) or args.countdown < 0 or not math.isfinite(args.class_countdown) or args.class_countdown < 0:
        parser.error("samples >= 1, duration >= 1, countdown >= 0 required.")
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}. Supply --model PATH.")
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model = YOLO(str(args.model))
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open camera. Try --camera 1.")
    try:
        session = Session(args.output, args.resume, args.samples, args.duration,
                          args.countdown, args.model.resolve(), args.camera)
    except Exception:
        cap.release()
        raise
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    counts = session.counts()
    selected = select_first_unfinished(counts, args.samples)
    window = "Motion Pet - Dataset Collector V2"
    state, rows, started, clip_id = "READY", [], 0., ""
    auto = args.auto
    countdown_length = args.class_countdown if auto else args.countdown
    status = "AUTO: preparing first class" if auto else "A: auto collect | SPACE: single clip"
    last_quality = None
    last_capture = None
    fps = 0.
    print(f"Device: {device}\nSession: {session.id}\nOutput: {session.folder}", flush=True)
    print(f"1-{len(CLASSES)} class | A auto start/pause | SPACE single | S keep | X discard | Q quit", flush=True)

    def draw_line(img, message, x, y, color=(225,230,233), scale=.48):
        cv2.putText(img, message, (x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)

    try:
        while True:
            ret, frame = cap.read()
            capture = time.perf_counter()
            if not ret:
                raise RuntimeError("Camera frame unavailable.")
            if last_capture is not None:
                fps = .85*fps+.15/max(capture-last_capture,.001)
            last_capture = capture
            frame = cv2.flip(frame, 1)
            h,w = frame.shape[:2]
            result = model.predict(frame,imgsz=640,conf=.25,device=device,verbose=False)[0]
            xy = confidence = person_conf = None
            kp, boxes = result.keypoints, result.boxes
            person_count = len(boxes) if boxes is not None else 0
            if kp is not None and kp.conf is not None and len(kp)>0 and person_count:
                idx = int(boxes.conf.argmax().item())
                xy = kp.xy[idx].cpu().numpy()
                confidence = kp.conf[idx].cpu().numpy()
                person_conf = float(boxes.conf[idx].item())
            label = CLASSES[selected]
            if state == "READY" and auto and counts[label] < args.samples:
                clip_id = session.next_id(label)
                state, started, rows = "COUNTDOWN", capture, []
            if state == "COUNTDOWN" and capture-started >= countdown_length:
                state, started, rows = "RECORDING", capture, []
            if state == "RECORDING":
                elapsed = capture-started
                rows.append(frame_row(session.id,label,clip_id,len(rows),elapsed,w,h,
                                      xy,confidence,person_count,person_conf))
                if elapsed >= args.duration:
                    last_quality = quality(rows)
                    if requires_review(last_quality):
                        state = "REVIEW"
                        status = "Quality warning: S keep / X retry"
                        print(f"{label}/{clip_id}: {last_quality['warnings']}",flush=True)
                    else:
                        path, last_quality = session.save(label,clip_id,rows)
                        counts[label] += 1
                        status = f"Saved {label}/{path.stem}"
                        print(f"{status} ({counts[label]}/{args.samples})",flush=True)
                        if last_quality["warnings"]:
                            print(f"Non-blocking quality flags: {last_quality['warnings']}",flush=True)
                        state,rows = "READY",[]
                        selected, changed = next_after_save(counts,selected,args.samples)
                        countdown_length = args.class_countdown if changed else args.countdown
                        if changed:
                            status = "Next class: reset your pose"
                        if sum(counts.values()) >= len(CLASSES)*args.samples:
                            auto = False
            # Confidence diagnostics are separate from saved data.
            camera = cv2.resize(result.plot(),(640,480))
            panel = np.full((620,410,3),(27,30,34),dtype=np.uint8)
            draw_line(panel,"MOTION PET / DATASET V2",14,25,(130,235,185),.62)
            draw_line(panel,f"{sum(counts.values())}/{len(CLASSES)*args.samples} clips | {fps:.1f} FPS",14,51)
            cv2.rectangle(panel,(14,61),(390,68),(65,69,73),-1)
            total = sum(counts.values())/(len(CLASSES)*args.samples)
            cv2.rectangle(panel,(14,61),(14+int(376*min(total,1)),68),(130,235,185),-1)
            for i, name in enumerate(CLASSES):
                y=93+i*23
                if i==selected:
                    cv2.rectangle(panel,(8,y-16),(400,y+5),(55,65,71),-1)
                color=(130,235,185) if counts[name]>=args.samples else (225,230,233)
                draw_line(panel,f"{i+1}  {name:<17}  {counts[name]:02}/{args.samples:02}",14,y,color)
            draw_line(panel,"LIVE JOINT CONFIDENCE",14,290,(130,235,185),.52)
            for i, name in enumerate(JOINTS):
                col, line = divmod(i,9)
                x, y = 14+col*199, 313+line*22
                c = finite_number(confidence[i]) if confidence is not None else ""
                color = (145,220,140) if c!="" and c>=.5 else (85,160,245) if c!="" else (130,130,130)
                draw_line(panel,f"{name.replace('left_','L ').replace('right_','R '):<12} {c:.2f}" if c!="" else f"{name.replace('left_','L ').replace('right_','R ')} --",x,y,color,.43)
            cv2.line(panel,(14,519),(392,519),(75,80,85),1)
            draw_line(panel,f"People: {person_count} | threshold: 0.50",14,540)
            if last_quality:
                draw_line(panel,f"Last: {last_quality['frames']} frames | {last_quality['detected_ratio']:.0%} detected",14,562)
                draw_line(panel,f"Shoulders/wrists: {last_quality['shoulders_wrists_ratio']:.0%}",14,584)
            canvas = np.full((620,1050,3),(20,23,27),dtype=np.uint8)
            canvas[:480,:640]=camera
            canvas[:,640:]=panel
            label=CLASSES[selected]
            msg=f"{state} | {label} | {'AUTO' if auto else 'MANUAL'}"
            if state=="COUNTDOWN":
                msg+=f" | {max(0,countdown_length-(capture-started)):.1f}s"
            elif state=="RECORDING":
                msg+=f" | {min(capture-started,args.duration):.1f}/{args.duration:.1f}s"
            if sum(counts.values()) >= len(CLASSES)*args.samples:
                msg="SESSION COMPLETE"
            draw_line(canvas,msg,14,507,(130,235,185),.66)
            draw_line(canvas,INSTRUCTIONS[selected],14,533,scale=.51)
            draw_line(canvas,status,14,559,(190,210,230),.49)
            draw_line(canvas,f"1-{len(CLASSES)} class | A auto/pause | SPACE single | S keep | X retry | Q quit",14,594,scale=.44)
            cv2.imshow(window,canvas)
            key=cv2.waitKey(1)&255
            if key in (ord("q"),27) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                break
            if key in (ord("a"),ord("A")):
                if auto:
                    auto = False
                    if state in ("COUNTDOWN","RECORDING"):
                        state,rows="READY",[]
                    status="AUTO paused. Press A to resume."
                elif state=="READY":
                    if sum(counts.values()) < len(CLASSES)*args.samples:
                        if counts[CLASSES[selected]] >= args.samples:
                            selected=select_first_unfinished(counts,args.samples)
                        auto=True
                        countdown_length=args.class_countdown
                        status="AUTO started. Get ready."
                elif state=="REVIEW":
                    auto=True
                    status="AUTO enabled; S keep / X retry."
            elif state=="READY" and not auto and ord("1")<=key<ord("1")+len(CLASSES):
                selected=key-ord("1")
                status="Class selected."
            elif key==32 and state=="READY" and not auto:
                if counts[CLASSES[selected]]>=args.samples:
                    status="Class complete; select another or quit."
                else:
                    clip_id=session.next_id(CLASSES[selected])
                    countdown_length=args.countdown
                    state,started,rows="COUNTDOWN",time.perf_counter(),[]
                    status="Get ready."
            elif key==ord("s") and state=="REVIEW":
                label=CLASSES[selected]
                path,last_quality=session.save(label,clip_id,rows)
                counts[label]+=1
                status=f"Kept flagged clip {label}/{path.stem}"
                print(status,flush=True)
                state,rows="READY",[]
                selected, changed = next_after_save(counts,selected,args.samples)
                countdown_length = args.class_countdown if changed else args.countdown
                if changed:
                    status = "Next class: reset your pose"
                if sum(counts.values()) >= len(CLASSES)*args.samples:
                    auto=False
            elif key==ord("x") and state in ("COUNTDOWN","RECORDING","REVIEW"):
                state,rows="READY",[]
                countdown_length=args.countdown
                status="Discarded. AUTO retrying." if auto else "Discarded. Press SPACE to retry."
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"Session: {session.id}\nResume: python collect_v2.py --resume {session.id}",flush=True)
        print(session.counts(),flush=True)

if __name__ == "__main__":
    main()
