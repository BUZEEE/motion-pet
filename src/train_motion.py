from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)


# ==================================================
# Configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

LOG_DIR = ROOT / "logs"
MODEL_DIR = ROOT / "models"

WINDOW_SEC = 1.0
MIN_FRAMES = 10

CLASS_MAP = {
    "idle": "LOW",
    "typing": "LOW",
    "head": "NORMAL",
    "wave": "NORMAL",
    "active": "HIGH"
}

FEATURE_NAMES = [
    "mean",
    "std",
    "median",
    "max",
    "p95"
]

CLASS_NAMES = [
    "LOW",
    "NORMAL",
    "HIGH"
]


# ==================================================
# Feature extraction
# ==================================================

def extract_features(values):

    return [
        float(np.mean(values)),
        float(np.std(values)),
        float(np.median(values)),
        float(np.max(values)),
        float(np.percentile(values, 95))
    ]


# ==================================================
# Dataset loading
# ==================================================

def load_dataset():

    X = []
    y = []
    groups = []

    files = sorted(
        LOG_DIR.glob("session_*/*.csv")
    )

    for file in files:

        action = file.stem

        if action not in CLASS_MAP:
            continue

        label = CLASS_MAP[action]
        session = file.parent.name

        df = pd.read_csv(file)

        # 사람 미검출 및 초기화 프레임 제외
        detected = df["person_detected"].eq(1)

        valid = (
            detected
            & detected.shift(1, fill_value=False)
            & df["motion"].notna()
        )

        df = df.loc[valid].copy()

        # 1초 단위 구간 생성
        df["window_id"] = (
            df["elapsed_sec"] / WINDOW_SEC
        ).astype(int)

        sample_count = 0

        for _, window in df.groupby("window_id"):

            if len(window) < MIN_FRAMES:
                continue

            values = window["motion"].to_numpy(
                dtype=float
            )

            if not np.isfinite(values).all():
                continue

            features = extract_features(values)

            X.append(features)
            y.append(label)
            groups.append(session)

            sample_count += 1

        print(
            f"{session}/{file.name}"
            f" -> {sample_count} samples"
        )

    if not X:
        raise RuntimeError(
            "No valid training data found"
        )

    return (
        np.asarray(X),
        np.asarray(y),
        np.asarray(groups)
    )


# ==================================================
# Main
# ==================================================

def main():

    X, y, groups = load_dataset()

    print("\n" + "=" * 50)
    print("Dataset Summary")
    print("=" * 50)

    print(f"Samples: {len(X)}")
    print(f"Features: {X.shape[1]}")
    print(f"Sessions: {len(np.unique(groups))}")

    for label in CLASS_NAMES:

        count = int(
            np.sum(y == label)
        )

        print(f"{label}: {count}")

    # ----------------------------------------------
    # Model
    # ----------------------------------------------

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    # ----------------------------------------------
    # Session-independent validation
    # ----------------------------------------------

    if len(np.unique(groups)) < 2:
        raise RuntimeError(
            "At least two sessions are required"
        )

    cv = LeaveOneGroupOut()

    predictions = cross_val_predict(
        model,
        X,
        y,
        groups=groups,
        cv=cv
    )

    print("\n" + "=" * 50)
    print("Cross Validation Results")
    print("=" * 50)

    print(
        classification_report(
            y,
            predictions,
            labels=CLASS_NAMES,
            digits=4,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y,
        predictions,
        labels=CLASS_NAMES
    )

    print("Confusion Matrix:")
    print(CLASS_NAMES)
    print(cm)

    # ----------------------------------------------
    # Final training
    # ----------------------------------------------

    model.fit(X, y)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    save_path = (
        MODEL_DIR / "motion_classifier.joblib"
    )

    joblib.dump(
        {
            "model": model,
            "features": FEATURE_NAMES,
            "window_sec": WINDOW_SEC,
            "classes": CLASS_NAMES
        },
        save_path
    )

    print("\n" + "=" * 50)
    print("Training Complete")
    print(f"Model saved: {save_path}")

    print("\nFeature Importance:")

    for name, importance in zip(
        FEATURE_NAMES,
        model.feature_importances_
    ):

        print(f"{name}: {importance:.4f}")


if __name__ == "__main__":
    main()