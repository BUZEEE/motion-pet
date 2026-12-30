"""Time-based pose recognition and autonomous pet state; independent of YOLO/OpenCV."""
from collections import deque
from dataclasses import dataclass
import random
import numpy as np

@dataclass
class Observation:
    action: str = "idle"
    gaze: tuple = (0., 0.)
    present: bool = True

class PoseAnalyzer:
    """COCO 17 joints, pixel coordinates. Motion normalized by shoulder width."""
    def __init__(self, confidence=.5):
        self.confidence = confidence
        self.history = deque()
        self.last_center = None

    def reset(self):
        self.history.clear()
        self.last_center = None

    def update(self, points, confidence, frame_size, now):
        if points is None or confidence is None:
            self.reset()
            return Observation("away", present=False)
        p, c = np.asarray(points, float), np.asarray(confidence, float)
        if p.shape != (17, 2) or c.shape != (17,):
            self.reset()
            return Observation("away", present=False)
        valid = (c >= self.confidence) & np.isfinite(p).all(axis=1)
        w, h = frame_size
        if valid[0]:
            gaze = tuple(np.clip((p[0]/[w,h] - .5)*2, -1, 1))
        elif valid[5] and valid[6]:
            gaze = tuple(np.clip(((p[5]+p[6])/2/[w,h] - .5)*2, -1, 1))
        else:
            gaze = (0.,0.)
        if not (valid[5] and valid[6]):
            self.reset()
            return Observation("idle", gaze)
        center = (p[5]+p[6])/2
        scale = np.linalg.norm(p[5]-p[6])
        if scale < 20:
            self.reset()
            return Observation("idle", gaze)
        if self.history and (now-self.history[-1][0] > .55 or np.linalg.norm(center-self.last_center)>scale*.8):
            self.reset()
        self.last_center = center
        q = (p-center)/scale
        q[~valid] = np.nan
        self.history.append((now, q, center/scale))
        while self.history and now-self.history[0][0] > 1.3:
            self.history.popleft()
        if len(self.history)<3 or now-self.history[0][0]<.35:
            return Observation("idle", gaze)
        times = np.array([r[0] for r in self.history])
        joints = np.stack([r[1] for r in self.history])
        duration = times[-1]-times[0]

        def speed(i):
            xy = joints[:,i]
            good = np.isfinite(xy).all(axis=1)
            if good.sum()<3:
                return 0.
            dif = np.linalg.norm(np.diff(xy,axis=0),axis=1)
            dt = np.diff(times)
            ok = good[:-1]&good[1:]&(dt>.005)&(dt<.3)
            if not ok.any():
                return 0.
            return float(np.median(dif[ok]/dt[ok]))

        for wrist, shoulder in [(9,5),(10,6)]:
            xy = joints[:,wrist]-joints[:,shoulder]
            ok = np.isfinite(xy).all(axis=1)
            if ok.mean()<.75 or not ok[-1] or duration<.6:
                continue
            raised = xy[ok,1] < .12
            x = xy[ok,0]
            # Count direction changes only after a meaningful excursion.
            anchor = x[0]
            direction = 0
            turns = 0
            for value in x[1:]:
                if direction >= 0 and value > anchor:
                    if direction == 0 and value-anchor >= .075: direction = 1
                    if direction == 1: anchor = value
                elif direction <= 0 and value < anchor:
                    if direction == 0 and anchor-value >= .075: direction = -1
                    if direction == -1: anchor = value
                elif direction == 1 and anchor-value >= .075:
                    direction = -1; anchor = value; turns += 1
                elif direction == -1 and value-anchor >= .075:
                    direction = 1; anchor = value; turns += 1
            if raised.mean()>.65 and xy[-1,1]<.12 and np.ptp(x)>.20 and turns>=1:
                return Observation("wave", gaze)
        arms = [speed(i) for i in (7,8,9,10)]
        centers = np.stack([r[2] for r in self.history])
        center_speed = np.linalg.norm(np.diff(centers,axis=0),axis=1)/np.maximum(np.diff(times),.005)
        if sum(s>.45 for s in arms)>=2 or np.median(center_speed)>.65:
            return Observation("active", gaze)
        if speed(0)>.19:
            return Observation("head", gaze)
        # Wrist activity below the shoulder is only a working/typing-like cue.
        if any(valid[i] and q[i,1]>.22 and speed(i)>.095 for i in (9,10)):
            return Observation("working", gaze)
        return Observation("idle", gaze)

class PetBehavior:
    EXPRESSIONS = {"wave":"happy","active":"excited","head":"curious","working":"focused"}
    def __init__(self, now=0., seed=None):
        self.rng = random.Random(seed)
        self.expression = "neutral"
        self.candidate = "idle"
        self.candidate_since = now
        self.stable = "idle"
        self.last_reaction = {}
        self.until = now
        self.next_random = now+self.rng.uniform(8,15)
        self.next_blink = now+self.rng.uniform(2.5,5)
        self.blink_until = now
        self.last_seen = now
        self.last_update = now
        self.gaze = np.zeros(2)

    def update(self, obs, now):
        dt = max(0., min(now-self.last_update, .5))
        self.last_update = now
        if obs.present:
            self.last_seen = now
        action = obs.action
        if action != self.candidate:
            self.candidate, self.candidate_since = action, now
        if now-self.candidate_since >= (.12 if action=="wave" else .35):
            if self.stable != action:
                self.stable = action
                if action in self.EXPRESSIONS and now-self.last_reaction.get(action,-100)>3:
                    self.expression = self.EXPRESSIONS[action]
                    self.until = now+2.2
                    self.last_reaction[action] = now
                    self.next_random = now+self.rng.uniform(8,15)
        if now-self.last_seen >= 3:
            self.expression = "sleepy"
            self.until = now+.2
        elif now>=self.until:
            self.expression = "neutral"
            if now>=self.next_random and self.stable in ("idle","away"):
                self.expression = self.rng.choice(["happy","curious","sleepy","focused"])
                self.until = now+self.rng.uniform(1.5,3)
                self.next_random = now+self.rng.uniform(8,15)
        if now>=self.next_blink:
            self.blink_until = now+.14
            self.next_blink = now+self.rng.uniform(2.5,5.5)
        target = np.asarray(obs.gaze if obs.present else (0,0))
        alpha = 1-np.exp(-dt*9)
        self.gaze += alpha*(target-self.gaze)
        blink = now<self.blink_until
        return self.expression, tuple(self.gaze), blink
