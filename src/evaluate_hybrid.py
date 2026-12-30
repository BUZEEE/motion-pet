"""Motion Pet Experiment 03: GRU V2 + motion-based idle correction.

Run from src:
  python evaluate_hybrid.py
  python evaluate_hybrid.py --run PATH_TO_V2_RUN_DIRECTORY_OR_ZIP

Requires NumPy only. Does not retrain GRU or modify existing predictions.
The evaluation is exploratory; an independent new recording is needed.
"""
import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import zipfile
import numpy as np

CLASSES=("idle","active","head","wave","face_cover","chin_rest")
MOVING_CLASSES=(1,2,3)
GATED_CLASSES=(0,1,2,3)
PROTECTED_CLASSES=(4,5)

class Reader:
    """Read input directory or ZIP without extracting it."""
    def __init__(self,path):
        self.path=Path(path)
        self.archive=None
        if self.path.is_file() and zipfile.is_zipfile(self.path):
            self.archive=zipfile.ZipFile(self.path)
        elif not self.path.is_dir():
            raise ValueError(f"Input does not exist: {self.path}")
    def __enter__(self):
        return self
    def __exit__(self,*args):
        if self.archive is not None:
            self.archive.close()
    def read(self,name):
        if self.archive is None:
            return (self.path/name).read_bytes()
        hits=[n for n in self.archive.namelist() if n==name or n.endswith("/"+name)]
        if len(hits)!=1:
            raise ValueError(f"Expected exactly one {name} in {self.path}")
        return self.archive.read(hits[0])
    def json(self,name):
        return json.loads(self.read(name).decode("utf-8-sig"))
    def csv(self,name):
        return list(csv.DictReader(io.StringIO(self.read(name).decode("utf-8-sig"))))

def motion_scores(X,mask,duration_ms=2500.,quantile=.9):
    """90th percentile of per-frame max valid joint speed, shoulder-widths/sec.

    Input X can be (N,T,33) or one (T,33) clip.
    Missing adjacent observations contribute no movement; never bridge gaps.
    """
    X=np.asarray(X,dtype=np.float32); mask=np.asarray(mask,dtype=bool)
    single=X.ndim==2
    if single:
        X=X[None,...]; mask=mask[None,...]
    if X.ndim!=3 or X.shape[-1]!=33 or X.shape[1]<2 or mask.shape!=(*X.shape[:2],11):
        raise ValueError("Expected X=(N,T,33), mask=(N,T,11)")
    if not np.isfinite(X).all() or not np.isfinite(duration_ms) or duration_ms<=0 or not 0<quantile<=1:
        raise ValueError("Invalid data or motion settings")
    xy=X.reshape(len(X),X.shape[1],11,3)[...,:2]
    speed=np.linalg.norm(np.diff(xy,axis=1),axis=-1)*((X.shape[1]-1)/(duration_ms/1000.))
    valid=mask[:,1:]&mask[:,:-1]
    speed=np.where(valid,speed,0.)
    values=np.quantile(speed.max(axis=2),quantile,axis=1)
    return float(values[0]) if single else values

def fit_idle_threshold(scores,y):
    """Fit a threshold using only supplied TRAIN labels; maximize binary balanced accuracy."""
    scores=np.asarray(scores,dtype=float); y=np.asarray(y)
    idle=y==0; moving=np.isin(y,MOVING_CLASSES)
    if not idle.any() or not moving.any() or not np.isfinite(scores).all():
        raise ValueError("Threshold training requires idle and moving clips with finite scores")
    levels=np.unique(scores)
    candidates=np.r_[0.,(levels[:-1]+levels[1:])/2,levels[-1]+.001]
    # Ascending search, choose the lower threshold in a tie (conservative).
    best=max(candidates,key=lambda t:((scores[idle]<=t).mean()+(scores[moving]>t).mean())/2)
    return float(best)

def apply_gate(predictions,scores,threshold):
    """Only allow idle correction for idle/active/head/wave; preserve face/chin."""
    pred=np.asarray(predictions,dtype=np.int64)
    scores=np.asarray(scores,dtype=float)
    if pred.shape!=scores.shape or not np.isfinite(scores).all() or not np.isfinite(threshold) or threshold<0:
        raise ValueError("Invalid gate inputs")
    return np.where(np.isin(pred,GATED_CLASSES)&(scores<=threshold),0,pred)

def metrics(y,p):
    cm=np.zeros((6,6),dtype=np.int64)
    np.add.at(cm,(y,p),1)
    tp=np.diag(cm)
    precision=np.divide(tp,cm.sum(0),out=np.zeros(6),where=cm.sum(0)>0)
    recall=np.divide(tp,cm.sum(1),out=np.zeros(6),where=cm.sum(1)>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(6),where=(precision+recall)>0)
    return {"accuracy":float(tp.sum()/max(cm.sum(),1)),"macro_f1":float(f1.mean()),
            "balanced_accuracy":float(recall.mean()),"confusion_matrix":cm.tolist(),
            "per_class":{c:{"precision":float(precision[i]),"recall":float(recall[i]),
                           "f1":float(f1[i]),"support":int(cm.sum(1)[i])} for i,c in enumerate(CLASSES)}}

def save_json(path,x):
    path.write_text(json.dumps(x,indent=2),encoding="utf-8")

def save_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows)

def write_cm(path,m):
    save_csv(path,[["actual/predicted",*CLASSES]]+[[c,*r] for c,r in zip(CLASSES,m["confusion_matrix"])])

def latest_run(root):
    completed=sorted(p for p in root.glob("run_*") if p.is_dir() and (p/"summary.json").is_file())
    if not completed:
        raise ValueError(f"No completed V2 run under {root}; provide --run PATH")
    return completed[-1]

def validate_labels(data):
    X,y,mask,groups,ids=(data[k] for k in ("X","y","mask","sessions","clip_ids"))
    if X.ndim!=3 or X.shape[-1]!=33 or y.shape!=(len(X),) or mask.shape!=(*X.shape[:2],11):
        raise ValueError("Wrong preprocessed dataset shapes")
    if tuple(data["classes"].tolist())!=CLASSES or not np.isin(y,np.arange(6)).all():
        raise ValueError("Wrong class map")
    if groups.shape!=(len(X),) or ids.shape!=(len(X),) or len(set(ids))!=len(X):
        raise ValueError("Invalid session or clip identifiers")
    return X,y,mask,groups,ids

def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=root/"data"/"gesture_preprocessed_v2")
    parser.add_argument("--run",type=Path,default=None)
    parser.add_argument("--output",type=Path,default=root/"result"/"gesture_hybrid")
    args=parser.parse_args()
    run=args.run or latest_run(root/"result"/"gesture_gru_v2")
    with Reader(args.dataset) as ds, Reader(run) as source:
        with np.load(io.BytesIO(ds.read("dataset.npz")),allow_pickle=False) as raw:
            data={k:raw[k] for k in raw.files}
        X,y,mask,groups,ids=validate_labels(data)
        preprocess=ds.json("preprocess_report.json")
        dataset_folds=ds.json("folds.json")
        config=source.json("config.json")
        baseline_summary=source.json("summary.json")
        if config.get("model")!="GRU_mean_last_velocity" or config.get("classes")!=list(CLASSES):
            raise ValueError("Expected GRU V2 run and matching label map.")
        if config.get("preprocess_settings")!=preprocess["settings"]:
            raise ValueError("Preprocessing settings differ from the training run")
        duration=float(preprocess["settings"]["duration_ms"])
        scores=motion_scores(X,mask,duration)
        lookup={str(cid):i for i,cid in enumerate(ids)}
        all_truth,all_base,all_corrected=[],[],[]
        seen=set(); results=[]; csv_by_fold={}
        print(f"Dataset: {args.dataset}\nV2 run: {run}")
        for fold in dataset_folds:
            num=int(fold["fold"]); folder=f"fold_{num:02}"
            split=source.json(f"{folder}/split.json")
            train=np.asarray(split["train_indices"],dtype=np.int64)
            val=np.asarray(split["val_indices"],dtype=np.int64)
            evaluation=np.asarray(split["eval_indices"],dtype=np.int64)
            if (sorted(np.r_[train,val].tolist())!=sorted(fold["train_indices"])
                    or sorted(evaluation.tolist())!=sorted(fold["eval_indices"])
                    or sorted(np.r_[train,val,evaluation].tolist())!=list(range(len(X)))
                    or set(groups[train])&set(groups[evaluation])):
                raise ValueError(f"Invalid or incompatible split: {folder}")
            threshold=fit_idle_threshold(scores[train],y[train])
            rows=source.csv(f"{folder}/predictions.csv")
            idx=np.array([lookup[r["clip_id"]] for r in rows],dtype=np.int64)
            if sorted(idx.tolist())!=sorted(evaluation.tolist()) or seen.intersection(idx.tolist()):
                raise ValueError("Prediction IDs differ from fold partition or repeat")
            seen.update(idx.tolist())
            truth=np.array([CLASSES.index(r["actual"]) for r in rows],dtype=np.int64)
            if not np.array_equal(truth,y[idx]):
                raise ValueError("Prediction ground truth differs from dataset")
            before=np.array([CLASSES.index(r["predicted"]) for r in rows],dtype=np.int64)
            after=apply_gate(before,scores[idx],threshold)
            m0,m1=metrics(truth,before),metrics(truth,after)
            if not np.array_equal(before[np.isin(before,PROTECTED_CLASSES)],after[np.isin(before,PROTECTED_CLASSES)]):
                raise RuntimeError("Protected gestures changed")
            results.append({"fold":num,"eval_session":fold["eval_session"],"idle_threshold":threshold,
                            "threshold_fit_count":int(len(train)),"before":m0,"after":m1,
                            "changed_count":int((before!=after).sum())})
            table=[["clip_id","actual","gru_prediction","hybrid_prediction","motion_score","idle_threshold","changed"]]
            table.extend([[ids[i],CLASSES[a],CLASSES[b],CLASSES[c],float(scores[i]),threshold,int(b!=c)]
                          for i,a,b,c in zip(idx,truth,before,after)])
            csv_by_fold[folder]=table
            all_truth.extend(truth);all_base.extend(before);all_corrected.extend(after)
            print(f"Fold {num} | threshold={threshold:.4f} | {m0['accuracy']:.2%} -> {m1['accuracy']:.2%} | idle recall {m1['per_class']['idle']['recall']:.2%}")
        if seen!=set(range(len(X))):
            raise ValueError("Not every sample was evaluated exactly once")
        y_all=np.asarray(all_truth,dtype=np.int64)
        b=metrics(y_all,np.asarray(all_base,dtype=np.int64))
        a=metrics(y_all,np.asarray(all_corrected,dtype=np.int64))
        if b["confusion_matrix"]!=baseline_summary["combined_held_out"]["confusion_matrix"]:
            raise ValueError("Reconstructed baseline differs from V2 summary")
        out=args.output/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True,exist_ok=False)
        gate_config={"method":"valid_joint_speed_p90","quantile":.9,"duration_ms":duration,
                     "score_unit":"shoulder_widths_per_second","gated_classes":[CLASSES[i] for i in GATED_CLASSES],
                     "protected_classes":[CLASSES[i] for i in PROTECTED_CLASSES],
                     "threshold_fit":"train clips only, balanced idle vs active/head/wave recall",
                     "thresholds":[{"fold":r["fold"],"idle_threshold":r["idle_threshold"]} for r in results]}
        save_json(out/"gate_config.json",gate_config)
        for r in results:
            folder=out/f"fold_{r['fold']:02}"; folder.mkdir()
            save_json(folder/"metrics.json",r)
            save_csv(folder/"predictions.csv",csv_by_fold[folder.name])
            write_cm(folder/"confusion_matrix.csv",r["after"])
        summary={"experiment":"03_GRU_V2_idle_gate","source_run":str(run),"dataset":str(args.dataset),
                 "gate_config":gate_config,"folds":results,"combined_before":b,"combined_after":a,
                 "accuracy_change_pp":100*(a["accuracy"]-b["accuracy"]),
                 "macro_f1_change_pp":100*(a["macro_f1"]-b["macro_f1"]),
                 "note":"Exploratory rule designed after observing earlier held-out results; requires a new independent recording. No new GRU weights produced."}
        save_json(out/"summary.json",summary)
        write_cm(out/"combined_confusion_matrix.csv",a)
        save_csv(out/"class_comparison.csv",[["class","before_precision","after_precision","before_recall","after_recall","before_f1","after_f1"]]+
                 [[c,b["per_class"][c]["precision"],a["per_class"][c]["precision"],b["per_class"][c]["recall"],a["per_class"][c]["recall"],b["per_class"][c]["f1"],a["per_class"][c]["f1"]] for c in CLASSES])
        print(f"Combined accuracy: {b['accuracy']:.2%} -> {a['accuracy']:.2%}")
        print(f"Combined macro F1: {b['macro_f1']:.2%} -> {a['macro_f1']:.2%}")
        print("Results:",out.resolve())

if __name__=="__main__":
    main()
