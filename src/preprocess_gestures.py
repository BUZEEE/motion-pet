"""Motion Pet V2 -- preprocess gesture CSVs into time-aligned NumPy tensors.

Usage (from src): python preprocess_gestures.py
Also accepts a zip archive: --input path/to/gesture_dataset_v2.zip
No source CSV or JSON is modified.
"""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np

CLASSES = ("idle", "active", "head", "wave", "face_cover", "chin_rest")
JOINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear",
          "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_wrist", "right_wrist")
FEATURES = tuple(f"{joint}_{field}" for joint in JOINTS for field in ("x", "y", "conf"))
META_FIELDS = ("session_id", "label", "clip_id", "frame", "t_ms", "detected")
DEFAULT_FRAMES = 75
DEFAULT_DURATION_MS = 2500.
DEFAULT_CONFIDENCE = .5
DEFAULT_MAX_GAP_MS = 150.
DEFAULT_MIN_SHOULDER_PX = 20.


def numeric(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else np.nan
    except (TypeError, ValueError):
        return np.nan


def read_clip(text, expected_session, expected_label, expected_clip):
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None or not set(META_FIELDS + FEATURES).issubset(reader.fieldnames):
        raise ValueError("missing required CSV columns")
    rows = list(reader)
    if len(rows) < 12:
        raise ValueError("fewer than 12 frames")
    if any((r["session_id"], r["label"], r["clip_id"]) !=
           (expected_session, expected_label, expected_clip) for r in rows):
        raise ValueError("CSV identifiers differ from path")
    if [int(r["frame"]) for r in rows] != list(range(len(rows))):
        raise ValueError("frame numbers are not consecutive")
    timestamps = np.array([numeric(r["t_ms"]) for r in rows], dtype=np.float64)
    poses = np.array([[numeric(r[f]) for f in FEATURES] for r in rows],
                     dtype=np.float64).reshape(-1, len(JOINTS), 3)
    detected = np.array([int(r["detected"]) == 1 for r in rows])
    poses[~detected] = np.nan
    return timestamps, poses, detected


def preprocess_clip(timestamps, poses, *, frames=DEFAULT_FRAMES,
                    duration_ms=DEFAULT_DURATION_MS, confidence=DEFAULT_CONFIDENCE,
                    max_gap_ms=DEFAULT_MAX_GAP_MS, min_shoulder_px=DEFAULT_MIN_SHOULDER_PX):
    """Convert T timestamps (ms) and T x 11 x 3 pixel poses to frames x 33.

    Use a fixed median shoulder center and width per clip (not per frame),
    preserving displacement of the upper body during an active gesture.
    Coordinates are masked below confidence threshold; confidence is retained.
    Interpolation never bridges an invalid observation or a long gap.
    This function can also be called on a 2.5-second inference buffer.
    """
    t = np.asarray(timestamps, dtype=np.float64)
    p = np.asarray(poses, dtype=np.float64)
    if (t.ndim != 1 or len(t) < 12 or p.shape != (len(t), len(JOINTS), 3)
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
        raise ValueError("invalid pose sequence or timestamps")
    if frames < 2 or duration_ms <= 0 or not 0 < confidence <= 1 or max_gap_ms <= 0 or min_shoulder_px <= 0:
        raise ValueError("invalid preprocessing settings")
    t = t - t[0]
    if t[-1] < duration_ms * .9:
        raise ValueError("clip duration too short")
    xy = p[:, :, :2]
    c = np.clip(np.nan_to_num(p[:, :, 2], nan=0., posinf=0., neginf=0.), 0., 1.)
    valid = np.isfinite(xy).all(axis=2) & (c >= confidence)
    shoulders = valid[:, 5] & valid[:, 6]
    widths = np.linalg.norm(xy[:, 5] - xy[:, 6], axis=1)
    anchors = shoulders & np.isfinite(widths) & (widths >= min_shoulder_px)
    if anchors.sum() < max(3, int(np.ceil(len(t) * .2))):
        raise ValueError("too few valid shoulder reference frames")
    center = np.median((xy[anchors, 5] + xy[anchors, 6]) / 2., axis=0)
    scale = float(np.median(widths[anchors]))
    normalized = (xy - center) / scale

    # Uniform clock on the requested window, without squeezing long clips.
    grid = np.linspace(0., duration_ms, frames)
    nearest_right = np.searchsorted(t, grid, side="left")
    result = np.zeros((frames, len(JOINTS), 3), dtype=np.float32)
    mask = np.zeros((frames, len(JOINTS)), dtype=bool)
    for k, right in enumerate(nearest_right):
        if right < len(t) and abs(t[right] - grid[k]) < 1e-7:
            result[k, :, 2] = c[right]
            mask[k] = valid[right]
            result[k, mask[k], :2] = normalized[right, mask[k]]
        elif 0 < right < len(t):
            left = right - 1
            dt = t[right] - t[left]
            if dt > max_gap_ms:
                continue
            weight = (grid[k] - t[left]) / dt
            # Retain confidence even when coordinates are too unreliable.
            result[k, :, 2] = (1. - weight) * c[left] + weight * c[right]
            ok = valid[left] & valid[right]
            mask[k] = ok
            result[k, ok, :2] = ((1. - weight) * normalized[left, ok]
                                  + weight * normalized[right, ok])
    if not np.isfinite(result).all():
        raise ValueError("non-finite tensor after normalization")
    stats = {"raw_frames": len(t), "raw_duration_ms": float(t[-1]),
             "shoulder_reference_ratio": float(anchors.mean()),
             "shoulder_width_px": scale, "valid_joint_ratio": float(mask.mean())}
    return result.reshape(frames, len(FEATURES)), mask, stats


def iter_clips(source):
    """Read directory or ZIP without extracting or modifying it."""
    if source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as z:
            for name in sorted(z.namelist()):
                parts = PurePosixPath(name).parts
                if len(parts) < 3 or not name.endswith(".csv"):
                    continue
                session, label, filename = parts[-3:]
                if not session.startswith("session_") or label not in CLASSES or not filename.startswith("clip_"):
                    continue
                meta_name = name[:-4] + ".json"
                try:
                    text = z.read(name).decode("utf-8-sig")
                    meta = json.loads(z.read(meta_name)) if meta_name in z.namelist() else {}
                except (UnicodeError, ValueError, KeyError) as e:
                    yield session, label, Path(filename).stem, name, None, {"read_error": str(e)}
                    continue
                yield session, label, Path(filename).stem, name, text, meta
    elif source.is_dir():
        for path in sorted(source.glob("session_*/*/clip_*.csv")):
            session, label = path.parent.parent.name, path.parent.name
            if label not in CLASSES:
                continue
            try:
                text = path.read_text(encoding="utf-8-sig")
                meta_path = path.with_suffix(".json")
                meta = json.loads(meta_path.read_text(encoding="utf-8-sig")) if meta_path.is_file() else {}
            except (OSError, ValueError) as e:
                yield session, label, path.stem, str(path.relative_to(source)), None, {"read_error": str(e)}
                continue
            yield session, label, path.stem, str(path.relative_to(source)), text, meta
    else:
        raise ValueError(f"Input must be a dataset directory or ZIP: {source}")


def make_folds(sessions):
    """Leave-one-session-out; evaluate holding out entire acquisition sessions."""
    unique = sorted(set(sessions))
    folds = []
    if len(unique) < 2:
        return folds
    for eval_session in unique:
        train = [i for i, session in enumerate(sessions) if session != eval_session]
        evaluation = [i for i, session in enumerate(sessions) if session == eval_session]
        folds.append({"fold": len(folds)+1, "train_sessions": [s for s in unique if s != eval_session],
                      "eval_session": eval_session, "train_indices": train, "eval_indices": evaluation})
    return folds


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root/"logs"/"gesture_dataset_v2")
    parser.add_argument("--output", type=Path, default=root/"data"/"gesture_preprocessed_v2")
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--duration-ms", type=float, default=DEFAULT_DURATION_MS)
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--max-gap-ms", type=float, default=DEFAULT_MAX_GAP_MS)
    parser.add_argument("--min-shoulder-px", type=float, default=DEFAULT_MIN_SHOULDER_PX)
    parser.add_argument("--overwrite", action="store_true", help="Replace generated files only.")
    args = parser.parse_args()
    settings = dict(frames=args.frames, duration_ms=args.duration_ms, confidence=args.confidence,
                    max_gap_ms=args.max_gap_ms, min_shoulder_px=args.min_shoulder_px)
    if (args.frames < 2 or not all(np.isfinite(v) for v in settings.values())
            or args.duration_ms <= 0 or not 0 < args.confidence <= 1
            or args.max_gap_ms <= 0 or args.min_shoulder_px <= 0):
        parser.error("Invalid preprocessing parameters.")
    output_files = ("dataset.npz", "manifest.csv", "preprocess_report.json", "folds.json")
    if not args.overwrite and any((args.output/f).exists() for f in output_files):
        parser.error("Output files exist. Choose another --output or explicitly use --overwrite.")
    tensors, masks, labels, sessions, ids, manifest = [], [], [], [], [], []
    seen = set()
    for session, label, clip_id, relative, text, meta in iter_clips(args.input):
        record = {"index": "", "session": session, "label": label, "clip_id": clip_id,
                  "source": relative, "status": "excluded", "reason": "",
                  "raw_frames": "", "raw_duration_ms": "", "shoulder_reference_ratio": "",
                  "shoulder_width_px": "", "valid_joint_ratio": "",
                  "quality_flags": ";".join(meta.get("warnings", []))}
        key = (session, label, clip_id)
        try:
            if text is None:
                raise ValueError(meta.get("read_error", "read error"))
            if key in seen:
                raise ValueError("duplicate clip identifier")
            seen.add(key)
            t, p, detected = read_clip(text, *key)
            if detected.mean() < .8:
                raise ValueError("person detection ratio below 80%")
            x, mask, stats = preprocess_clip(t, p, **settings)
            record.update(stats)
            record.update(index=len(tensors), status="included")
            tensors.append(x)
            masks.append(mask)
            labels.append(CLASSES.index(label))
            sessions.append(session)
            ids.append("/".join(key))
        except (ValueError, TypeError, KeyError) as e:
            record["reason"] = str(e)
            print(f"EXCLUDED {relative}: {e}")
        manifest.append(record)
    if not tensors:
        parser.error("No usable clips. Check --input and raw data.")
    X = np.stack(tensors).astype(np.float32)
    mask = np.stack(masks).astype(bool)
    y = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(sessions, dtype=str)
    folds = make_folds(sessions)
    summary = {"settings": settings, "feature_order": list(FEATURES),
               "joint_order": list(JOINTS), "class_to_id": dict(zip(CLASSES, range(len(CLASSES)))),
               "shape": list(X.shape), "mask_shape": list(mask.shape),
               "included": len(tensors), "excluded": len(manifest)-len(tensors),
               "excluded_reasons": dict(Counter(r["reason"] for r in manifest if r["status"]=="excluded")),
               "per_class": {c: int((y == i).sum()) for i,c in enumerate(CLASSES)},
               "per_session": {s: int((groups == s).sum()) for s in sorted(set(sessions))},
               "per_session_class": {s: {c: int(((groups==s)&(y==i)).sum()) for i,c in enumerate(CLASSES)}
                                     for s in sorted(set(sessions))},
               "valid_joint_ratio": float(mask.mean()),
               "valid_ratio_by_joint": {j: float(mask[:,:,i].mean()) for i,j in enumerate(JOINTS)},
               "valid_ratio_by_class": {c: float(mask[y==i].mean()) if (y==i).any() else None
                                        for i,c in enumerate(CLASSES)},
               "split_method": "leave-one-session-out", "fold_count": len(folds),
               "normalization": "per-clip median valid shoulder midpoint and width",
               "missing_policy": "invalid coordinates zero; keep confidence; separate boolean mask; no long-gap interpolation"}
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output/"dataset.npz", X=X, y=y, mask=mask,
                        sessions=groups, clip_ids=np.asarray(ids, dtype=str),
                        classes=np.asarray(CLASSES), features=np.asarray(FEATURES))
    with (args.output/"manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    (args.output/"folds.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")
    (args.output/"preprocess_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Included: {len(tensors)} | Excluded: {len(manifest)-len(tensors)}")
    print(f"X: {X.shape} | y: {y.shape} | mask: {mask.shape}")
    print("Classes:", summary["per_class"])
    print("Sessions:", summary["per_session"])
    print(f"Valid joint ratio: {mask.mean():.2%} | Session folds: {len(folds)}")
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
