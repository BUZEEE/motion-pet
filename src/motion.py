import numpy as np


class MotionAnalyzer:

    def __init__(self, threshold=0.5, alpha=0.3):
        self.previous = None
        self.previous_conf = None
        self.threshold = threshold
        self.alpha = alpha
        self.motion = 0.0

    def reset(self):
        self.previous = None
        self.previous_conf = None
        self.motion = 0.0

    def update(self, keypoints, confidence):

        if self.previous is None:
            self.previous = keypoints.copy()
            self.previous_conf = confidence.copy()
            return 0.0

        valid = (
            (confidence >= self.threshold)
            & (self.previous_conf >= self.threshold)
        )

        distances = np.linalg.norm(
            keypoints - self.previous,
            axis=1
        )

        raw_motion = (
            float(np.mean(distances[valid]))
            if np.any(valid)
            else 0.0
        )

        # EMA를 이용한 움직임 값 평활화
        self.motion = (
            self.alpha * raw_motion
            + (1 - self.alpha) * self.motion
        )

        self.previous = keypoints.copy()
        self.previous_conf = confidence.copy()

        return self.motion