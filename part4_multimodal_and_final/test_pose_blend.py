"""Fixed late fusion: supervised pose-only geometry + stored layer4 RGB probabilities."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from course_data import data_file
from rgb_model import f1_per_label


def summarize(series):
    """Summarize a single video signal without taking differences across missing frames."""
    valid = np.isfinite(series)
    if not valid.any():
        return [0.] * 6
    observed = series[valid]
    delta = np.diff(series)[valid[1:] & valid[:-1]]
    return [float(valid.mean()),np.median(observed),np.std(observed),
            np.quantile(observed,.9)-np.quantile(observed,.1),
            np.mean(abs(delta)) if len(delta) else 0.,
            np.quantile(abs(delta),.9) if len(delta) else 0.]


def signals(video_id, cache=Path("part4_pilot")):
    d = torch.load(cache/(video_id+".pt"),map_location="cpu",weights_only=True)
    if d["video_id"]!=video_id or d["frame_stride"]!=2:
        raise ValueError("Pose cache mismatch: "+video_id)
    p=d["pose"].reshape(-1,17,3)[:d["sampled_frames"]].numpy().astype(float)
    xy=p[:,:,:2].copy()
    xy[:,:,0] *= 854/480
    xy[p[:,:,2]<0.5]=np.nan
    shoulders=(xy[:,5]+xy[:,6])/2
    hips=(xy[:,11]+xy[:,12])/2
    lengths=np.linalg.norm(shoulders-hips,axis=-1)
    lengths=lengths[np.isfinite(lengths) & (lengths>.03)]
    scale=np.median(lengths) if len(lengths) else .25
    series=[]
    for joint in range(5,17):
        series.extend(((xy[:,joint]-hips)/scale).T)
    for joint in (5,6,7,8,9,10,11,12):
        vertical=xy[:,joint,1]
        base=np.median(vertical[np.isfinite(vertical)]) if np.isfinite(vertical).any() else 0.
        series.append((vertical-base)/scale)
    for j,k in ((9,10),(5,6),(11,12),(9,11),(10,12)):
        series.append(np.linalg.norm(xy[:,j]-xy[:,k],axis=-1)/scale)
    for a,b,c in ((5,7,9),(6,8,10),(7,5,11),(8,6,12),(5,11,13),(6,12,14),
                  (11,13,15),(12,14,16)):
        u,v=xy[:,a]-xy[:,b],xy[:,c]-xy[:,b]
        denom=np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)
        series.append(np.divide((u*v).sum(axis=-1),denom,out=np.full(len(u),np.nan),where=denom>1e-6))
    return np.asarray([f for s in series for f in summarize(s)],dtype=np.float32)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiment",type=Path)
    ex=ap.parse_args().experiment
    out=ex/"pose_blend"
    out.mkdir(exist_ok=False)
    labels=pd.read_csv(data_file("sample_submission.csv"),nrows=0).columns[1:].tolist()
    rows=pd.read_csv(data_file("train.csv")).merge(pd.read_csv("baseline_split.csv",
          usecols=["video_id","split"]),on="video_id",validate="one_to_one")
    if len(rows)!=1008 or not rows.groupby("take").split.nunique().eq(1).all():
        raise ValueError("Invalid split")
    features=np.stack([signals(vid) for vid in rows.video_id])
    records=[]
    for view,dirname in [("standard",ex/"standard"),("ch2",Path("layer4_ch2_9141691"))]:
        train=rows.split.eq("train")
        val=rows.split.eq("validation")
        if view=="ch2":
            train &= rows.view.ne(view)
            val &= rows.view.eq(view)
        scaler=StandardScaler()
        x=scaler.fit_transform(features[train])
        v=scaler.transform(features[val])
        pose=[]
        for k in labels:
            model=LogisticRegression(C=0.1,class_weight="balanced",max_iter=1500,solver="liblinear")
            model.fit(x,rows.loc[train,k])
            pose.append(model.predict_proba(v)[:,1])
        pose=np.stack(pose,axis=1)
        held=rows[val]
        rgb_table=pd.read_csv(dirname/"validation.csv").set_index("video_id",verify_integrity=True)
        if set(held.video_id)!=set(rgb_table.index):
            raise ValueError("Validation ID mismatch")
        rgb_table=rgb_table.loc[held.video_id]
        truth=held[labels].to_numpy()
        if not np.array_equal(truth,rgb_table[labels].to_numpy()):
            raise ValueError("Validation label mismatch")
        rgb=rgb_table[["score_"+k for k in labels]].to_numpy(dtype=np.float32)
        combined=.8*rgb+.2*pose
        clean=truth.sum(1)==0
        per=pd.DataFrame({"error":labels,"support":truth.sum(0)})
        for name,scores,cut in [("rgb",rgb,.8),("pose",pose,.5),("rgb_pose",combined,.8)]:
            per[name]=f1_per_label(truth,scores,cut)
            records.append(dict(view=view,model=name,macro_f1=per[name].mean(),threshold=cut,
                                correct_flagged=int((scores[clean]>=cut).any(1).sum()),
                                correct_videos=int(clean.sum())))
        per["change"]=per.rgb_pose-per.rgb
        per.to_csv(out/(view+"_per_error.csv"),index=False)
    report=pd.DataFrame(records)
    report.to_csv(out/"summary.csv",index=False)
    print(report.to_string(index=False))


if __name__=="__main__":
    main()
