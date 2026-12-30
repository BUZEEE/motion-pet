"""Motion Pet: four visible gestures + automatic sleep (GRU V2 hybrid).
Place in src alongside run_pet.py, pet_behavior.py, live_gesture.py,
preprocess_gestures.py, train_gru_v2.py and evaluate_hybrid.py.
"""
import argparse
from pathlib import Path
import random
import sys
import time
import numpy as np
from live_gesture import PoseWindow, Stabilizer, candidate, load_bundle
from preprocess_gestures import preprocess_clip, FEATURES, JOINTS
from train_gru import add_motion_features
from evaluate_hybrid import motion_scores
from run_pet import FaceAnimation, FACE_STATES

# The trained GRU retains six outputs for checkpoint compatibility.
# Only these four gestures are exposed; sleep is a pet state, not a GRU class.
ACTIONS = ("idle", "wave", "face_cover", "chin_rest")
FACE_STATES.update({
    "": FACE_STATES["neutral"],  # No confirmed supported action: no label.
    "idle": FACE_STATES["neutral"],
    "wave": FACE_STATES["happy"],
    "face_cover": (72,110,168,72,110,168,100,-24,0),
    "chin_rest": (75,120,165,86,147,143,50,-6,14),
    "sleep": FACE_STATES["sleepy"],
})

class PetController:
    def __init__(self, now, idle_sleep=15., away_sleep=3., seed=None):
        self.rng = random.Random(seed)
        self.idle_sleep = idle_sleep
        self.away_sleep = away_sleep
        self.last_seen = now
        self.idle_since = None
        self.next_blink = now + self.rng.uniform(2.5, 5.5)
        self.blink_until = now

    def update(self, action, present, now):
        if present:
            self.last_seen = now
            if action == "idle":
                if self.idle_since is None:
                    self.idle_since = now
                expression = "sleep" if now-self.idle_since >= self.idle_sleep else "idle"
            else:
                # Any non-idle outcome interrupts the idle timer. Legacy
                # active/head still indicate activity but are not displayed.
                self.idle_since = None
                expression = action if action in ACTIONS else ""
        else:
            self.idle_since = None
            expression = "sleep" if now-self.last_seen >= self.away_sleep else ""
        if expression == "sleep":
            return expression, False
        if now >= self.next_blink:
            self.blink_until = now + .14
            self.next_blink = now + self.rng.uniform(2.5, 5.5)
        return expression, now < self.blink_until

class PetFace(FaceAnimation):
    def __init__(self):
        super().__init__()
        self.brow=0.
        self.brow_time=None
    def draw(self,cv,expression,gaze,blink,now,action,present,fps,debug=False):
        img=super().draw(cv,expression,gaze,blink,now,action,present,fps,debug)
        dt=1/30 if self.brow_time is None else max(0.,min(now-self.brow_time,.25))
        self.brow_time=now
        self.brow+=(float(expression=="face_cover")-self.brow)*(1-np.exp(-dt/.1))
        if self.brow>.02:
            # Fade worried eyebrows in with the same mint color as the face.
            bg=np.array((30,25,17)); mint=np.array((186,230,112))
            color=tuple(map(int,bg+(mint-bg)*self.brow))
            dx,dy=self.gaze*np.array((30.,21.))
            def pt(x,y):return int(x+dx),int(y+dy)
            cv.line(img,pt(114,92),pt(180,68),color,8,cv.LINE_AA)
            cv.line(img,pt(358,68),pt(424,92),color,8,cv.LINE_AA)
        return img

def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path)
    parser.add_argument("--gate",type=Path)
    parser.add_argument("--fold",choices=("ensemble","1","2"),default="ensemble")
    parser.add_argument("--model",type=Path,default=root/"models"/"yolo11n-pose.pt")
    parser.add_argument("--device",default="auto")
    parser.add_argument("--camera",type=int,default=0)
    parser.add_argument("--interval",type=float,default=.25)
    parser.add_argument("--min-prob",type=float,default=.6)
    parser.add_argument("--idle-sleep",type=float,default=15.0,help="Seconds of continuous confirmed idle before sleep")
    parser.add_argument("--show-camera",action="store_true")
    parser.add_argument("--demo",action="store_true")
    parser.add_argument("--debug",action="store_true")
    args=parser.parse_args()
    if not np.isfinite(args.interval) or args.interval<=0 or not 0<=args.min_prob<=1:
        parser.error("Invalid interval or probability")
    if not np.isfinite(args.idle_sleep) or args.idle_sleep<=0:
        parser.error("--idle-sleep must be a positive finite number")
    import cv2
    face=PetFace()
    title="Motion Pet"
    if args.demo:
        states=(*ACTIONS,"sleep")
        start=time.perf_counter()
        while True:
            now=time.perf_counter()
            expression=states[int((now-start)/2.5)%len(states)]
            cv2.imshow(title,face.draw(cv2,expression,(0,0),False,now,expression,True,0))
            if cv2.waitKey(16)&255 in (ord("q"),27) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:break
        cv2.destroyAllWindows()
        return
    if not args.model.is_file():parser.error(f"YOLO model missing: {args.model}")
    import torch
    from ultralytics import YOLO
    device=("cuda:0" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    models,config,threshold=load_bundle(root,args.run,args.gate,args.fold,device)
    settings=config["preprocess_settings"]
    window=PoseWindow(settings["duration_ms"])
    stabilizer=Stabilizer()
    yolo=YOLO(str(args.model))
    cap=cv2.VideoCapture(args.camera,cv2.CAP_DSHOW if sys.platform=="win32" else cv2.CAP_ANY)
    if not cap.isOpened():
        cap.release();cap=cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release();raise RuntimeError("Camera unavailable; try --camera 1")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    control=PetController(time.perf_counter(),idle_sleep=args.idle_sleep)
    last_infer=-1e9; last_frame=None; last_seen=None; fps=0.
    raw=gated=stable="unknown";score=conf=None
    show=args.show_camera;debug=args.debug;gaze=(0.,0.)
    print(f"Device: {device} | Q quit | C camera | D debug | R reset",flush=True)
    try:
        while True:
            ok,frame=cap.read()
            now=time.perf_counter()
            if not ok:raise RuntimeError("Camera frame unavailable")
            if last_frame is not None:fps=.85*fps+.15/max(now-last_frame,.001)
            last_frame=now
            frame=cv2.flip(frame,1);h,w=frame.shape[:2]
            result=yolo.predict(frame,imgsz=640,conf=.25,device=device,verbose=False)[0]
            pose=np.full((len(JOINTS),3),np.nan)
            kp,boxes=result.keypoints,result.boxes
            present=kp is not None and kp.conf is not None and len(kp)>0 and boxes is not None and len(boxes)>0
            if present:
                i=int(boxes.conf.argmax().item())
                pose[:,:2]=kp.xy[i,:11].cpu().numpy()
                pose[:,2]=kp.conf[i,:11].cpu().numpy()
                last_seen=now
                if pose[0,2]>=.5 and np.isfinite(pose[0,:2]).all():
                    gaze=tuple(np.clip((pose[0,:2]/[w,h]-.5)*2,-1,1))
                elif np.all(pose[5:7,2]>=.5):
                    gaze=tuple(np.clip((np.mean(pose[5:7,:2],axis=0)/[w,h]-.5)*2,-1,1))
            else:
                gaze=(0.,0.)
            if last_seen is None or now-last_seen>.5:
                window.clear();stabilizer.reset()
                raw=gated=stable="unknown";score=conf=None
            else:
                window.add(now*1000,pose,present)
                if not window.ready():
                    raw=gated=stable="unknown";score=conf=None;stabilizer.reset()
                elif now-last_infer>=args.interval:
                    last_infer=now
                    t,p,det=window.arrays()
                    try:
                        if not present or det.mean()<.8:raise ValueError("Detection unreliable")
                        X,mask,_=preprocess_clip(t,p,**settings)
                        if (mask[:,5]&mask[:,6]).mean()<.65 or mask.mean()<.35:
                            raise ValueError("Pose unreliable")
                        feat,_=add_motion_features(X[None],mask[None],list(FEATURES),
                                                    settings["duration_ms"],config["velocity_clip"])
                        if config.get("use_mask"):feat=np.concatenate((feat,mask[None].astype(np.float32)),axis=-1)
                        with torch.inference_mode():
                            inp=torch.from_numpy(feat).to(device)
                            probs=np.mean([net(inp).softmax(1).cpu().numpy()[0] for net in models],axis=0)
                        score=motion_scores(X,mask,settings["duration_ms"])
                        raw,gated,label,conf=candidate(probs,score,threshold,args.min_prob)
                        stable=stabilizer.update(label)
                    except ValueError:
                        raw=gated=stable="unknown";score=conf=None;stabilizer.reset()
            expr,blink=control.update(stable,present,now)
            display_action=expr or "--"
            pet_gaze=(0.,0.) if expr=="sleep" else gaze
            img=face.draw(cv2,expr,pet_gaze,blink,now,display_action,present,fps,debug)
            cv2.imshow(title,img)
            if show:
                preview=result.plot()
                text=f"Action: {display_action}"
                cv2.rectangle(preview,(0,0),(preview.shape[1],57),(20,20,20),-1)
                cv2.putText(preview,text,(8,20),cv2.FONT_HERSHEY_SIMPLEX,.48,(130,235,185),1,cv2.LINE_AA)
                detail="warming up" if score is None else f"Motion {score:.3f} / {threshold:.3f} | P {conf:.0%}"
                cv2.putText(preview,detail,(8,44),cv2.FONT_HERSHEY_SIMPLEX,.48,(130,235,185),1,cv2.LINE_AA)
                cv2.imshow("Pose Preview",preview)
            key=cv2.waitKey(1)&255
            if key in (ord("q"),27) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:break
            if key==ord("d"):debug=not debug
            if key==ord("c"):
                show=not show
                if not show:
                    try:cv2.destroyWindow("Pose Preview")
                    except cv2.error:pass
            if key==ord("r"):
                window.clear();stabilizer.reset();raw=gated=stable="unknown";score=conf=None
                control=PetController(now,idle_sleep=args.idle_sleep)
    finally:
        cap.release();cv2.destroyAllWindows()

if __name__=="__main__":
    main()
