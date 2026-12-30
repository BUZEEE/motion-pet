"""Run with: python src/run_pet.py (from existing Motion Pet project)."""
import argparse
from pathlib import Path
import sys
import time
import math
import numpy as np
from pet_behavior import PoseAnalyzer, PetBehavior

# Face geometry: left/right width, height, Y, mouth width, curve, opening.
# Coordinates are in a 520 x 440 logical canvas.
FACE_STATES = {
    "neutral": (80, 136, 156, 80, 136, 156, 116, 27, 0),
    "happy":   (91, 79, 148, 91, 79, 148, 142, 24, 34),
    "curious": (75, 122, 163, 84, 151, 144, 42, 0, 45),
    "excited": (102, 151, 142, 102, 151, 142, 150, 22, 61),
    "focused": (92, 84, 169, 92, 84, 169, 74, -4, 0),
    "sleepy":  (90, 18, 184, 90, 18, 184, 43, 0, 14),
}


class FaceAnimation:
    """Frame-rate-independent expression and blink smoothing."""
    def __init__(self):
        self.shape = np.array(FACE_STATES["neutral"], dtype=float)
        self.gaze = np.zeros(2)
        self.eyelid = 1.0
        self.last_time = None

    def update(self, expression, gaze, blink, now):
        dt = 1/30 if self.last_time is None else max(0, min(now-self.last_time, .25))
        self.last_time = now
        target = np.array(FACE_STATES.get(expression, FACE_STATES["neutral"]), dtype=float)
        # 95% of a new expression is reached in approximately .30 seconds.
        self.shape += (target-self.shape)*(1-math.exp(-dt/0.10))
        self.gaze += (np.clip(gaze,-1,1)-self.gaze)*(1-math.exp(-dt/0.075))
        blink_target = 0.035 if blink else 1.0
        tau = .027 if blink else .060
        self.eyelid += (blink_target-self.eyelid)*(1-math.exp(-dt/tau))
        return self.shape.copy(), self.gaze.copy(), self.eyelid

    @staticmethod
    def rounded_eye(cv, img, cx, cy, w, h, color):
        w,h=max(4,int(round(w))),max(4,int(round(h)))
        x0,y0=int(round(cx-w/2)),int(round(cy-h/2))
        x1,y1=x0+w,y0+h
        r=min(w,h)//2
        if r <= 0: return
        # Capsule shape, no pupils. Rounded geometry also works during blinks.
        if h>=w:
            cv.rectangle(img,(x0,y0+r),(x1,y1-r),color,-1)
            cv.circle(img,(x0+r,y0+r),r,color,-1,cv.LINE_AA)
            cv.circle(img,(x0+r,y1-r),r,color,-1,cv.LINE_AA)
        else:
            cv.rectangle(img,(x0+r,y0),(x1-r,y1),color,-1)
            cv.circle(img,(x0+r,y0+r),r,color,-1,cv.LINE_AA)
            cv.circle(img,(x1-r,y0+r),r,color,-1,cv.LINE_AA)

    def draw(self, cv, expression, gaze, blink, now, action, present, fps, debug=False):
        W,H=520,440
        frame=np.full((H,W,3),(30,25,17),dtype=np.uint8)
        mint=(186,230,112)  # BGR; same mint for every expression.
        shape,g,eyelid=self.update(expression,gaze,blink,now)
        lw,lh,ly,rw,rh,ry,mw,curve,opening=shape
        dx,dy=g* np.array([30.,21.])
        breathe=math.sin(now*2*math.pi/4.5)*1.8
        for cx,w,h,cy in ((150,lw,lh,ly),(388,rw,rh,ry)):
            # Eyes close toward their own center instead of vanishing instantly.
            self.rounded_eye(cv,frame,cx+dx,cy+dy+breathe,w,max(9,h*eyelid),mint)

        # Smile: same curve mesh for every expression. A closed mouth expands
        # into an open shape instead of switching between unrelated drawings.
        mx,my=269+dx*.7,264+dy*.7+breathe
        t=np.linspace(-1,1,60)
        x=mx+mw/2*t
        y=my+curve*(1-t*t)
        half=(opening/2)*np.sqrt(np.maximum(0,1-t*t))
        upper=np.column_stack((x,y-half))
        lower=np.column_stack((x,y+half))
        polygon=np.rint(np.concatenate((upper,lower[::-1]))).astype(np.int32)
        line=np.rint(np.column_stack((x,y))).astype(np.int32)
        if opening>2:
            cv.fillPoly(frame,[polygon],mint,lineType=cv.LINE_AA)
            cv.polylines(frame,[polygon],True,mint,7,cv.LINE_AA)
        else:
            cv.polylines(frame,[line],False,mint,11,cv.LINE_AA)
            for pt in (line[0],line[-1]):
                cv.circle(frame,tuple(map(int,pt)),5,mint,-1,cv.LINE_AA)

        label=expression.upper()
        font=cv.FONT_HERSHEY_SIMPLEX
        (tw,th),_=cv.getTextSize(label,font,.83,1)
        cv.putText(frame,label,((W-tw)//2,393),font,.83,mint,1,cv.LINE_AA)
        if debug:
            cv.putText(frame,f"{action} | {fps:.1f} FPS | {'PRESENT' if present else 'AWAY'}",
                       (17,423),font,.43,(151,169,164),1,cv.LINE_AA)
        return frame

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--camera",type=int,default=0)
    parser.add_argument("--model",type=Path,default=Path(__file__).resolve().parents[1]/"models"/"yolo11n-pose.pt")
    parser.add_argument("--device",default=None)
    parser.add_argument("--show-camera",action="store_true")
    parser.add_argument("--demo",action="store_true",help="Preview all expressions without camera or YOLO.")
    args=parser.parse_args()
    import cv2
    face=FaceAnimation()
    if args.demo:
        poses=["neutral","happy","curious","excited","focused","sleepy"]
        start=time.perf_counter()
        selected=None
        while True:
            now=time.perf_counter()
            expr=poses[int((now-start)/2)%len(poses)] if selected is None else poses[selected]
            img=face.draw(cv2,expr,(math.sin((now-start)*.7)*.5,0),(now-start)%3<.14,now,"demo",True,0)
            cv2.imshow("Motion Pet",img)
            key=cv2.waitKey(16)&255
            if key in (ord("q"),27): break
            if ord("1")<=key<=ord("6"): selected=key-ord("1")
            if key==ord("0"): selected=None
            if cv2.getWindowProperty("Motion Pet",cv2.WND_PROP_VISIBLE)<1: break
        cv2.destroyAllWindows()
        return
    import torch
    from ultralytics import YOLO
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}; use --model PATH")
    device=args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model=YOLO(str(args.model))
    backend=cv2.CAP_DSHOW if sys.platform=="win32" else cv2.CAP_ANY
    cap=cv2.VideoCapture(args.camera,backend)
    if not cap.isOpened():
        cap.release()
        cap=cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open camera. Close other camera apps or use --camera 1.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    analyzer=PoseAnalyzer()
    behavior=PetBehavior(time.perf_counter())
    previous=time.perf_counter()
    fps=0.
    show=args.show_camera
    debug=False
    print(f"Running on {device}. Q/ESC exits; C toggles camera preview; D toggles diagnostics.")
    try:
        while True:
            ret,frame=cap.read()
            if not ret: raise RuntimeError("Camera frame unavailable.")
            frame=cv2.flip(frame,1)
            result=model.predict(frame,imgsz=640,conf=.5,device=device,verbose=False)[0]
            now=time.perf_counter()
            fps=.85*fps+.15/max(now-previous,.001)
            previous=now
            kp=result.keypoints
            boxes=result.boxes
            points=conf=None
            if kp is not None and len(kp)>0 and kp.conf is not None and boxes is not None and len(boxes)>0:
                idx=int(boxes.conf.argmax().item())
                points=kp.xy[idx].cpu().numpy()
                conf=kp.conf[idx].cpu().numpy()
            h,w=frame.shape[:2]
            obs=analyzer.update(points,conf,(w,h),now)
            expr,gaze,blink=behavior.update(obs,now)
            cv2.imshow("Motion Pet",face.draw(cv2,expr,gaze,blink,now,behavior.stable,obs.present,fps,debug))
            if show: cv2.imshow("Pose Preview",result.plot())
            key=cv2.waitKey(1)&255
            if key in (ord("q"),27) or cv2.getWindowProperty("Motion Pet",cv2.WND_PROP_VISIBLE)<1: break
            if key==ord("d"): debug=not debug
            if key==ord("c"):
                show=not show
                if not show:
                    try: cv2.destroyWindow("Pose Preview")
                    except cv2.error: pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__=="__main__":
    main()
