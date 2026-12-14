"""Causal, per-channel baselines. No test-label threshold tuning."""
import argparse, json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
MODELS=('Z-score','Isolation Forest','PCA')
def windows(x,w):
    return np.lib.stride_tricks.sliding_window_view(x[:,0],w).copy()
def runs(mask):
    edges=np.diff(np.r_[False,np.asarray(mask,dtype=bool),False].astype(int))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))
def evaluate(y,pred):
    y,pred=np.asarray(y,bool),np.asarray(pred,bool)
    events,alarms=runs(y),runs(pred)
    delays=[int(np.flatnonzero(pred[a:b])[0]) for a,b in events if pred[a:b].any()]
    return dict(tp=int((y&pred).sum()),fp=int((~y&pred).sum()),fn=int((y&~pred).sum()),tn=int((~y&~pred).sum()),events=len(events),events_hit=len(delays),alarms=len(alarms),alarms_hit=sum(bool(y[a:b].any()) for a,b in alarms),delay_sum=sum(delays))
def ratio(a,b): return float(a/b) if b else 0.0
def aggregate(df):
    d=df[['tp','fp','fn','tn','events','events_hit','alarms','alarms_hit','delay_sum']].sum().to_dict()
    tp,fp,fn,tn=(d[k] for k in ['tp','fp','fn','tn'])
    d.update(precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),false_positive_rate=ratio(fp,fp+tn),event_recall=ratio(d['events_hit'],d['events']),alarm_precision=ratio(d['alarms_hit'],d['alarms']),mean_detected_delay_steps=ratio(d['delay_sum'],d['events_hit']) if d['events_hit'] else None,macro_channel_ap=float(df.ap.mean()),channels=len(df))
    return d
def run(processed,output,window=16,quantile=.99,seed=42):
    start=time.monotonic(); processed=Path(processed); output=Path(output); output.mkdir(parents=True,exist_ok=True); (output/'scores').mkdir(exist_ok=True)
    audit=pd.read_csv(processed/'channel_audit.csv').set_index('channel'); rows=[]; calibration=[]
    for f in sorted(processed.glob('*.npz')):
        ch=f.stem
        with np.load(f,allow_pickle=False) as p: fit,val,test,labels=[p[k] for k in ('train','validation','test','labels')]
        X,V,T=[windows(x,window) for x in (fit,val,test)]
        y=labels[window-1:]; idx=np.arange(window-1,len(test))
        iso=IsolationForest(n_estimators=64,max_samples=min(256,len(X)),random_state=seed,n_jobs=1).fit(X)
        constant=bool(np.max(np.ptp(X,axis=0))==0)
        pca=None if constant else PCA(n_components=4,svd_solver='full').fit(X)
        def recon(a):
            reconstructed=X.mean(axis=0) if constant else pca.inverse_transform(pca.transform(a))
            return np.mean((a-reconstructed)**2,axis=1)
        vs=[np.abs(V[:,-1]),-iso.score_samples(V),recon(V)]
        ts=[np.abs(T[:,-1]),-iso.score_samples(T),recon(T)]
        saved={'index':idx,'telemetry_z':test[window-1:,0],'labels':y}
        for m,v,t in zip(MODELS,vs,ts):
            assert np.isfinite(v).all() and np.isfinite(t).all()
            threshold=float(np.quantile(v,quantile)); pred=t>threshold
            key=m.lower().replace(' ','_').replace('-','_'); saved[key+'_score']=t; saved[key+'_alert']=pred; saved[key+'_threshold']=threshold
            calibration.append(dict(channel=ch,mission=audit.loc[ch,'mission'],model=m,threshold=threshold,validation_points=len(v),validation_alert_rate=float((v>threshold).mean()),test_points=len(t),label_available=bool((y>=0).all()),constant_training=constant))
            if (y>=0).all(): rows.append(dict(channel=ch,mission=audit.loc[ch,'mission'],model=m,ap=float(average_precision_score(y,t)) if y.any() else np.nan,**evaluate(y,pred)))
        np.savez_compressed(output/'scores'/f'{ch}.npz',**saved)
    df=pd.DataFrame(rows); df.to_csv(output/'channel_metrics.csv',index=False); pd.DataFrame(calibration).to_csv(output/'thresholds.csv',index=False)
    summaries=[]
    for m in MODELS:
        subset=df[df.model==m]
        for mission in ['ALL',*sorted(subset.mission.unique())]:
            d=subset if mission=='ALL' else subset[subset.mission==mission]
            summaries.append(dict(model=m,mission=mission,**aggregate(d)))
    pd.DataFrame(summaries).to_csv(output/'summary.csv',index=False)
    meta=dict(window=window,quantile=quantile,seed=seed,trees=64,pca_components=4,channels_scored=len(calibration)//3,channels_evaluated=int(df.channel.nunique()),warmup_excluded_per_channel=window-1,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,seconds=round(time.monotonic()-start,2))
    (output/'run_metadata.json').write_text(json.dumps(meta,indent=2)); print(pd.DataFrame(summaries).to_string(index=False)); print(meta)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('processed'); p.add_argument('output'); a=p.parse_args(); run(a.processed,a.output)
