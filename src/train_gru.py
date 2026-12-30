"""Motion Pet: Experiment 02, GRU with coordinate velocity and session-held-out evaluation.
Run from src: python train_gru_v2.py
Requires NumPy and PyTorch. Supports a preprocessed directory or ZIP.
"""
import argparse
import csv
import io
import json
import random
from datetime import datetime
from pathlib import Path
import zipfile
import numpy as np

CLASSES = ("idle", "active", "head", "wave", "face_cover", "chin_rest")

def load_dataset(path):
    if path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            def fetch(name):
                hits = [n for n in z.namelist() if n.rsplit("/",1)[-1]==name]
                if len(hits)!=1:
                    raise ValueError(f"expected exactly one {name} in ZIP")
                return z.read(hits[0])
            with np.load(io.BytesIO(fetch("dataset.npz")), allow_pickle=False) as d:
                data = {k:d[k] for k in d.files}
            folds=json.loads(fetch("folds.json"))
            report=json.loads(fetch("preprocess_report.json"))
    elif path.is_dir():
        with np.load(path/"dataset.npz",allow_pickle=False) as d:
            data={k:d[k] for k in d.files}
        folds=json.loads((path/"folds.json").read_text(encoding="utf-8"))
        report=json.loads((path/"preprocess_report.json").read_text(encoding="utf-8"))
    else:
        raise ValueError(f"dataset not found: {path}")
    X,y,mask,sessions=data["X"],data["y"],data["mask"],data["sessions"]
    if X.ndim!=3 or X.shape[-1]!=33 or len(y)!=len(X) or mask.shape!=(*X.shape[:2],11):
        raise ValueError("expected X=(N,T,33), y=(N,), mask=(N,T,11)")
    if y.ndim!=1 or not np.issubdtype(y.dtype,np.integer) or not np.isfinite(X).all():
        raise ValueError("bad labels or nonfinite features")
    if tuple(data["classes"].tolist())!=CLASSES or not np.isin(y,np.arange(6)).all():
        raise ValueError("unexpected class mapping")
    if sessions.shape!=(len(X),) or data["clip_ids"].shape!=(len(X),) or len(set(data["clip_ids"]))!=len(X):
        raise ValueError("invalid sessions or duplicate clip IDs")
    if len(set(sessions))<2 or not folds:
        raise ValueError("at least two sessions and folds are required")
    if len(folds)!=len(set(sessions)):
        raise ValueError("expected one held-out fold per session")
    checked=set()
    for f in folds:
        a=np.asarray(f["train_indices"],dtype=np.int64)
        b=np.asarray(f["eval_indices"],dtype=np.int64)
        if sorted(np.r_[a,b].tolist())!=list(range(len(X))):
            raise ValueError("fold partition is incomplete or duplicated")
        if set(sessions[a])&set(sessions[b]) or len(set(sessions[b]))!=1:
            raise ValueError("session leakage or multiple held-out sessions")
        group=str(sessions[b][0])
        if group in checked or group!=f["eval_session"]:
            raise ValueError("invalid held-out session")
        checked.add(group)
        if len(np.unique(y[a]))!=6 or len(np.unique(y[b]))!=6:
            raise ValueError("a fold is missing classes")
    return data, folds, report

def add_motion_features(X, mask, features, duration_ms, velocity_clip=10.):
    """Append normalized dX/dt, dY/dt (shoulder widths/sec) for valid joint pairs.
    The first frame and invalid adjacent pairs have zero motion. No cross-clip
    differencing, and no train/evaluation statistics are fit here.
    """
    X=np.asarray(X,dtype=np.float32)
    mask=np.asarray(mask,dtype=bool)
    if X.ndim!=3 or X.shape[-1]!=33 or mask.shape!=(*X.shape[:2],11):
        raise ValueError("expected X=(N,T,33) and mask=(N,T,11)")
    if X.shape[1]<2 or not np.isfinite(duration_ms) or duration_ms<=0 or not np.isfinite(velocity_clip) or velocity_clip<=0:
        raise ValueError("invalid duration or velocity clip")
    expected=list(features)
    if len(expected)!=33 or any(expected[i*3:i*3+3]!=[expected[i*3][:-2]+suffix for suffix in ("_x","_y","_conf")] for i in range(11)):
        raise ValueError("feature order is not joint-wise x,y,conf")
    xy=X.reshape(len(X),X.shape[1],11,3)[...,:2]
    velocity=np.zeros_like(xy)
    valid=mask[:,1:]&mask[:,:-1]
    rate=(X.shape[1]-1)/(duration_ms/1000.)
    delta=(xy[:,1:]-xy[:,:-1])*rate
    velocity[:,1:]=np.where(valid[...,None],np.clip(delta,-velocity_clip,velocity_clip),0.)
    names=expected+[f"{expected[i*3][:-2]}_v{axis}" for i in range(11) for axis in ("x","y")]
    return np.concatenate((X,velocity.reshape(len(X),X.shape[1],22)),axis=2),names

def inner_split(indices, y, fraction, seed):
    rng=np.random.default_rng(seed)
    train,val=[],[]
    for cls in range(len(CLASSES)):
        ix=rng.permutation(indices[y[indices]==cls])
        if len(ix)<2:
            raise ValueError("need at least two development examples per class")
        n=max(1,min(len(ix)-1,round(len(ix)*fraction)))
        val.extend(ix[:n]); train.extend(ix[n:])
    return np.asarray(sorted(train),dtype=np.int64),np.asarray(sorted(val),dtype=np.int64)

def metrics(y,pred):
    cm=np.zeros((len(CLASSES),len(CLASSES)),dtype=np.int64)
    np.add.at(cm,(y,pred),1)
    tp=np.diag(cm)
    precision=np.divide(tp,cm.sum(0),out=np.zeros(6),where=cm.sum(0)>0)
    recall=np.divide(tp,cm.sum(1),out=np.zeros(6),where=cm.sum(1)>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(6),where=(precision+recall)>0)
    return {"accuracy":float(tp.sum()/max(1,cm.sum())),"macro_f1":float(f1.mean()),
            "balanced_accuracy":float(recall.mean()),"confusion_matrix":cm.tolist(),
            "per_class":{c:{"precision":float(precision[i]),"recall":float(recall[i]),
                            "f1":float(f1[i]),"support":int(cm.sum(1)[i])} for i,c in enumerate(CLASSES)}}

def build_model(input_size=33,hidden_size=64,dropout=.25):
    import torch
    from torch import nn
    class GestureGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru=nn.GRU(input_size,hidden_size,batch_first=True)
            self.classifier=nn.Sequential(nn.LayerNorm(hidden_size*2),nn.Dropout(dropout),
                                          nn.Linear(hidden_size*2,len(CLASSES)))
        def forward(self,x):
            sequence,_=self.gru(x)
            pooled=torch.cat((sequence[:,-1,:],sequence.mean(dim=1)),dim=1)
            return self.classifier(pooled)
    return GestureGRU()

def save_json(path,data):
    path.write_text(json.dumps(data,indent=2),encoding="utf-8")

def save_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerows(rows)

def run_epoch(model,loader,device,loss_fn,optimizer=None):
    import torch
    model.train(optimizer is not None)
    loss_sum,n=0.,0
    truth,pred,probs=[],[],[]
    with torch.set_grad_enabled(optimizer is not None):
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            if optimizer is not None: optimizer.zero_grad(set_to_none=True)
            logits=model(x)
            loss=loss_fn(logits,y)
            if optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            loss_sum+=loss.item()*len(y); n+=len(y)
            p=logits.detach().softmax(dim=1)
            truth.extend(y.detach().cpu().tolist())
            pred.extend(p.argmax(1).cpu().tolist())
            probs.extend(p.cpu().tolist())
    truth=np.asarray(truth,dtype=np.int64)
    pred=np.asarray(pred,dtype=np.int64)
    return loss_sum/n,metrics(truth,pred),truth,pred,np.asarray(probs)

def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=root/"data"/"gesture_preprocessed_v2")
    parser.add_argument("--output",type=Path,default=root/"result"/"gesture_gru_v2")
    parser.add_argument("--epochs",type=int,default=60)
    parser.add_argument("--batch-size",type=int,default=16)
    parser.add_argument("--hidden-size",type=int,default=64)
    parser.add_argument("--lr",type=float,default=.001)
    parser.add_argument("--weight-decay",type=float,default=.0001)
    parser.add_argument("--patience",type=int,default=12)
    parser.add_argument("--val-fraction",type=float,default=.2)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--device",default="auto")
    parser.add_argument("--velocity-clip",type=float,default=10.,help="Clip normalized velocity to +/- this many shoulder widths/sec.")
    parser.add_argument("--use-mask",action="store_true",help="Append 11 validity features per frame.")
    parser.add_argument("--check-data",action="store_true",help="Validate dataset and splits without PyTorch.")
    args=parser.parse_args()
    if min(args.epochs,args.batch_size,args.hidden_size,args.patience)<1 or not 0<args.val_fraction<1 or not np.isfinite(args.lr) or args.lr<=0 or not np.isfinite(args.weight_decay) or args.weight_decay<0:
        parser.error("invalid training parameters")
    data,folds,report=load_dataset(args.input)
    X=data["X"].astype(np.float32); y=data["y"].astype(np.int64)
    X, feature_names=add_motion_features(X,data["mask"],data["features"].tolist(),
                                         report["settings"]["duration_ms"],args.velocity_clip)
    if args.use_mask:
        X=np.concatenate((X,data["mask"].astype(np.float32)),axis=2)
        feature_names += [data["features"][i*3][:-2]+"_valid" for i in range(11)]
    print("X:",X.shape,"classes:",dict(zip(CLASSES,np.bincount(y).tolist())))
    for f in folds:
        tr,va=inner_split(np.array(f["train_indices"]),y,args.val_fraction,args.seed+f["fold"])
        print(f"Fold {f['fold']}: train={len(tr)} val={len(va)} held-out={len(f['eval_indices'])}")
    if args.check_data: return
    try:
        import torch
        from torch.utils.data import DataLoader,TensorDataset
    except ImportError:
        parser.error("PyTorch not installed in this environment. Use your existing YOLO environment.")
    device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if args.device=="auto" else torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but not available.")
    print("Device:",device)
    run=args.output/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True,exist_ok=False)
    config={"model":"GRU_mean_last_velocity","experiment":"02_coordinate_velocity","input_size":int(X.shape[-1]),"hidden_size":args.hidden_size,
            "dropout":.25,"use_mask":args.use_mask,"epochs":args.epochs,"batch_size":args.batch_size,
            "lr":args.lr,"weight_decay":args.weight_decay,"patience":args.patience,"seed":args.seed,
            "val_fraction":args.val_fraction,"classes":list(CLASSES),
            "features":feature_names,"velocity_clip":args.velocity_clip,"velocity_unit":"shoulder_widths_per_second",
            "velocity_mask_policy":"zero first frame and invalid adjacent pairs","preprocess_settings":report["settings"],
            "device":str(device),"time_frames":int(X.shape[1])}
    save_json(run/"config.json",config)
    all_truth,all_pred=[],[]
    fold_results=[]
    for f in folds:
        number=f["fold"]; seed=args.seed+number
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        tr,va=inner_split(np.array(f["train_indices"]),y,args.val_fraction,seed)
        ev=np.asarray(f["eval_indices"],dtype=np.int64)
        folder=run/f"fold_{number:02}"; folder.mkdir()
        gen=torch.Generator().manual_seed(seed)
        def loader(ix,shuffle=False):
            return DataLoader(TensorDataset(torch.from_numpy(X[ix]),torch.from_numpy(y[ix])),
                              batch_size=args.batch_size,shuffle=shuffle,num_workers=0,
                              generator=gen if shuffle else None)
        train_loader,val_loader,eval_loader=loader(tr,True),loader(va),loader(ev)
        model=build_model(X.shape[-1],args.hidden_size).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
        loss_fn=torch.nn.CrossEntropyLoss()
        best_loss=float("inf"); best_epoch=0; best_state=None
        history=[["epoch","train_loss","train_accuracy","train_macro_f1","val_loss","val_accuracy","val_macro_f1"]]
        for ep in range(1,args.epochs+1):
            tl,tm,*_=run_epoch(model,train_loader,device,loss_fn,opt)
            vl,vm,*_=run_epoch(model,val_loader,device,loss_fn)
            history.append([ep,tl,tm["accuracy"],tm["macro_f1"],vl,vm["accuracy"],vm["macro_f1"]])
            print(f"Fold {number} | {ep:03}/{args.epochs} | train {tl:.4f} {tm['accuracy']:.2%} | val {vl:.4f} {vm['accuracy']:.2%} F1 {vm['macro_f1']:.2%}",flush=True)
            if vl<best_loss-1e-5:
                best_loss=vl;best_epoch=ep
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if ep-best_epoch>=args.patience:
                print("Early stopping.");break
        if best_state is None: raise RuntimeError("No valid checkpoint.")
        model.load_state_dict(best_state)
        # Held-out session is never used to choose checkpoint or train.
        el,em,yt,yp,pr=run_epoch(model,eval_loader,device,loss_fn)
        all_truth.extend(yt);all_pred.extend(yp)
        em.update(loss=el,fold=number,best_epoch=best_epoch,best_val_loss=best_loss,
                  train_count=len(tr),val_count=len(va),eval_count=len(ev),
                  eval_session=f["eval_session"],train_sessions=f["train_sessions"])
        fold_results.append(em)
        torch.save({"model_state_dict":best_state,"config":config,"fold":number,
                    "best_epoch":best_epoch,"train_sessions":f["train_sessions"],
                    "eval_session":f["eval_session"]},folder/"best_gru.pt")
        save_csv(folder/"history.csv",history)
        save_json(folder/"metrics.json",em)
        save_json(folder/"split.json",{"train_indices":tr.tolist(),"val_indices":va.tolist(),"eval_indices":ev.tolist()})
        save_csv(folder/"confusion_matrix.csv",[["actual/predicted",*CLASSES]]+
                 [[c,*r] for c,r in zip(CLASSES,em["confusion_matrix"])])
        save_csv(folder/"predictions.csv",[["clip_id","actual","predicted",*[f"p_{c}" for c in CLASSES]]]+
                 [[data["clip_ids"][i],CLASSES[a],CLASSES[b],*p.tolist()] for i,a,b,p in zip(ev,yt,yp,pr)])
        print(f"Held-out fold {number}: accuracy={em['accuracy']:.2%}, macro F1={em['macro_f1']:.2%}")
    combined=metrics(np.asarray(all_truth,dtype=np.int64),np.asarray(all_pred,dtype=np.int64))
    summary={"folds":fold_results,"combined_held_out":combined,
             "mean_fold_accuracy":float(np.mean([f["accuracy"] for f in fold_results])),
             "mean_fold_macro_f1":float(np.mean([f["macro_f1"] for f in fold_results])),
             "note":"Cross-session evaluation on two recordings of one person; not independent external test. Fold models are not a full-data deployment model."}
    save_json(run/"summary.json",summary)
    save_csv(run/"combined_confusion_matrix.csv",[["actual/predicted",*CLASSES]]+
             [[c,*r] for c,r in zip(CLASSES,combined["confusion_matrix"])])
    print(f"Combined held-out accuracy: {combined['accuracy']:.2%} | macro F1: {combined['macro_f1']:.2%}")
    print("Results:",run.resolve())

if __name__=="__main__":
    main()
