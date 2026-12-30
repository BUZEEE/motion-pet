"""Motion Pet: live GRU V2 + idle gate diagnostics; no video is saved.
Place beside preprocess_gestures.py, train_gru_v2.py, evaluate_hybrid.py.
Run from src: python live_gesture.py
"""
import argparse
from collections import deque
import json
from pathlib import Path
import sys
import time
import numpy as np

from preprocess_gestures import preprocess_clip, FEATURES, JOINTS
from train_gru import build_model, add_motion_features, CLASSES
from evaluate_hybrid import motion_scores, apply_gate

class PoseWindow:
    def __init__(self,duration_ms=2500.,max_gap_ms=550.):
        self.duration=duration_ms
        self.max_gap=max_gap_ms
        self.rows=deque()

    def clear(self):
        self.rows.clear()

    def add(self,t,pose,detected):
        if self.rows and (t<=self.rows[-1][0] or t-self.rows[-1][0]>self.max_gap):
            self.clear()
        self.rows.append((t,np.array(pose,dtype=float,copy=True),bool(detected)))
        target=t-self.duration
        # Keep the last sample before the start of the target window.
        while len(self.rows)>1 and self.rows[1][0]<=target:
            self.rows.popleft()

    def ready(self):
        return len(self.rows)>=12 and self.rows[-1][0]-self.rows[0][0]>=self.duration

    def arrays(self):
        t=np.array([r[0] for r in self.rows])
        p=np.stack([r[1] for r in self.rows])
        detected=np.array([r[2] for r in self.rows])
        return t,p,detected

class Stabilizer:
    def __init__(self,confirm=2):
        self.confirm=confirm
        self.reset()
    def reset(self):
        self.candidate="unknown";self.count=0;self.stable="unknown"
    def update(self,label):
        if label=="unknown":
            self.reset()
            return self.stable
        if label==self.candidate:
            self.count+=1
        else:
            self.candidate=label;self.count=1
        if self.count>=self.confirm:
            self.stable=label
        return self.stable

def candidate(probabilities,motion,threshold,min_prob):
    p=np.asarray(probabilities,dtype=float)
    raw=int(p.argmax())
    gated=int(apply_gate(np.array([raw]),np.array([motion]),threshold)[0])
    # An idle override is supported by motion even when GRU confidence is low.
    label=CLASSES[gated] if gated!=raw or p[raw]>=min_prob else "unknown"
    return CLASSES[raw],CLASSES[gated],label,float(p[raw])

def latest(root,marker):
    paths=sorted(p for p in root.glob("run_*") if p.is_dir() and (p/marker).is_file())
    if not paths:
        raise ValueError(f"No completed runs found under {root}")
    return paths[-1]

def load_bundle(root,run,gate,fold,device):
    import torch
    run=run or latest(root/"result"/"gesture_gru_v2","summary.json")
    if gate is None:
        # Select most recent completed hybrid evaluation of THIS V2 run.
        candidates=[]
        for p in sorted((root/"result"/"gesture_hybrid").glob("run_*")):
            try:
                summary=json.loads((p/"summary.json").read_text(encoding="utf-8-sig"))
                if str(summary["source_run"]).replace("\\","/").rstrip("/").split("/")[-1]==run.name:
                    candidates.append(p)
            except (OSError,ValueError,KeyError):
                continue
        if not candidates:
            raise ValueError(f"No matching hybrid evaluation for {run.name}; use --gate PATH")
        gate=candidates[-1]
    summary=json.loads((gate/"summary.json").read_text(encoding="utf-8-sig"))
    if str(summary["source_run"]).replace("\\","/").rstrip("/").split("/")[-1]!=run.name:
        raise ValueError("Hybrid thresholds are from a different V2 run")
    gc=json.loads((gate/"gate_config.json").read_text(encoding="utf-8-sig"))
    config=json.loads((run/"config.json").read_text(encoding="utf-8-sig"))
    if config.get("model")!="GRU_mean_last_velocity" or config.get("classes")!=list(CLASSES):
        raise ValueError("Expected a compatible GRU V2 checkpoint")
    thresholds={int(r["fold"]):float(r["idle_threshold"]) for r in gc["thresholds"]}
    requested=sorted(thresholds) if fold=="ensemble" else [int(fold)]
    models=[]
    for n in requested:
        if n not in thresholds: raise ValueError(f"No threshold for fold {n}")
        path=run/f"fold_{n:02}"/"best_gru.pt"
        ckpt=torch.load(path,map_location="cpu",weights_only=True)
        if ckpt.get("config")!=config or ckpt.get("fold")!=n:
            raise ValueError(f"Checkpoint configuration mismatch: {path}")
        net=build_model(config["input_size"],config["hidden_size"],config["dropout"])
        net.load_state_dict(ckpt["model_state_dict"])
        net.to(device).eval()
        models.append(net)
    threshold=float(np.mean([thresholds[n] for n in requested]))
    print(f"Run: {run}\nGate: {gate}\nFold(s): {requested}\nIdle threshold: {threshold:.4f}",flush=True)
    return models,config,threshold

def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=None)
    parser.add_argument("--gate",type=Path,default=None)
    parser.add_argument("--fold",choices=("ensemble","1","2"),default="ensemble")
    parser.add_argument("--model",type=Path,default=root/"models"/"yolo11n-pose.pt")
    parser.add_argument("--device",default="auto")
    parser.add_argument("--camera",type=int,default=0)
    parser.add_argument("--interval",type=float,default=.25)
    parser.add_argument("--min-prob",type=float,default=.60)
    args=parser.parse_args()
    if not np.isfinite(args.interval) or args.interval<=0 or not 0<=args.min_prob<=1:
        parser.error("Invalid interval or probability")
    if not args.model.is_file(): parser.error(f"YOLO model missing: {args.model}")
    import torch
    import cv2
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
    title="Motion Pet - Live Hybrid"
    last_infer=-1e9; last_frame=None; last_seen=None; fps=0.
    raw=gated=stable="unknown"; score=conf=None; probs=np.zeros(6)
    status="Warming up (2.5 seconds)"
    print(f"Device: {device} | Q: quit | R: reset buffer",flush=True)
    try:
        while True:
            ok,frame=cap.read()
            now=time.perf_counter()
            if not ok: raise RuntimeError("Camera frame unavailable")
            if last_frame is not None:
                fps=.85*fps+.15/max(now-last_frame,.001)
            last_frame=now
            frame=cv2.flip(frame,1)
            result=yolo.predict(frame,imgsz=640,conf=.25,device=device,verbose=False)[0]
            pose=np.full((len(JOINTS),3),np.nan)
            kp,boxes=result.keypoints,result.boxes
            present=kp is not None and kp.conf is not None and len(kp)>0 and boxes is not None and len(boxes)>0
            if present:
                i=int(boxes.conf.argmax().item())
                pose[:,:2]=kp.xy[i,:11].cpu().numpy()
                pose[:,2]=kp.conf[i,:11].cpu().numpy()
                last_seen=now
            if last_seen is None or now-last_seen>.5:
                window.clear();stabilizer.reset()
                raw=gated=stable="unknown";score=conf=None;probs.fill(0)
                status="No person detected"
            else:
                window.add(now*1000,pose,present)
                if not window.ready():
                    raw=gated=stable="unknown";score=conf=None;probs.fill(0)
                    stabilizer.reset()
                    status="Warming up (2.5 seconds)"
                elif now-last_infer>=args.interval:
                    last_infer=now
                    t,p,det=window.arrays()
                    try:
                        if not present or det.mean()<.8:
                            raise ValueError("Person detection unreliable")
                        X,mask,stats=preprocess_clip(t,p,**settings)
                        if (mask[:,5]&mask[:,6]).mean()<.65:
                            raise ValueError("Shoulder tracking unreliable")
                        # Avoid classifying an empty/occluded window as idle.
                        if mask.mean()<.35:
                            raise ValueError("Not enough visible joints")
                        features,_=add_motion_features(X[None],mask[None],list(FEATURES),
                                                        settings["duration_ms"],config["velocity_clip"])
                        if config.get("use_mask"):
                            features=np.concatenate((features,mask[None].astype(np.float32)),axis=-1)
                        with torch.inference_mode():
                            tensor=torch.from_numpy(features).to(device)
                            probs=np.mean([net(tensor).softmax(1).cpu().numpy()[0] for net in models],axis=0)
                        score=motion_scores(X,mask,settings["duration_ms"])
                        raw,gated,label,conf=candidate(probs,score,threshold,args.min_prob)
                        stable=stabilizer.update(label)
                        status="Idle corrected" if raw!=gated else ("Uncertain" if label=="unknown" else "Tracking")
                    except ValueError as e:
                        stabilizer.reset();raw=gated=stable="unknown";score=conf=None;probs.fill(0)
                        status=str(e)
            preview=cv2.resize(result.plot(),(640,480))
            canvas=np.full((560,980,3),(24,28,31),dtype=np.uint8)
            canvas[:480,:640]=preview
            def line(text,x,y,color=(225,230,235),scale=.53):
                cv2.putText(canvas,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
            line("LIVE HYBRID",658,31,(125,234,185),.75)
            line(f"FPS: {fps:.1f} | {args.fold}",658,59)
            line("GRU: "+raw,658,97)
            line("Gate: "+gated,658,124)
            line("Stable: "+stable,658,159,(125,234,185),.65)
            line("Confidence: "+("--" if conf is None else f"{conf:.1%}"),658,190)
            line("Motion: "+("--" if score is None else f"{score:.3f}"),658,220)
            line(f"Idle threshold: {threshold:.3f}",658,245)
            for i,c in enumerate(CLASSES):
                yy=278+i*40
                line(f"{c:<13} {probs[i]:.1%}",658,yy,scale=.48)
                cv2.rectangle(canvas,(658,yy+7),(950,yy+13),(65,69,73),-1)
                cv2.rectangle(canvas,(658,yy+7),(658+int(292*probs[i]),yy+13),(125,234,185),-1)
            line(status,15,511,(125,234,185),.63)
            line("Q: quit | R: reset buffer",15,540)
            cv2.imshow(title,canvas)
            key=cv2.waitKey(1)&255
            if key in (ord("q"),27) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1: break
            if key==ord("r"):
                window.clear();stabilizer.reset();raw=gated=stable="unknown";probs.fill(0)
                score=conf=None;status="Reset"
    finally:
        cap.release();cv2.destroyAllWindows()

if __name__=="__main__":
    main()
