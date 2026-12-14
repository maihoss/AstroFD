"""Frozen model fusion and causal persistence; validation-only calibration."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from baselines import windows,runs,evaluate,aggregate
from lstm_autoencoder import LSTMAutoencoder
from transformer_autoencoder import TransformerAutoencoder
VARIANTS={'Fusion q99':(1,1,.99),'Fusion persistence q99':(3,5,.99),'AstroFD Hybrid':(3,5,.995)}
EPS=1e-8

def fuse(l,t,scales):
    return .5*(np.log1p(np.asarray(l,dtype=float)/scales[0])+np.log1p(np.asarray(t,dtype=float)/scales[1]))

def persistence(s,k,n):
    w=np.lib.stride_tricks.sliding_window_view(np.pad(np.asarray(s,dtype=float),(n-1,0)),n)
    return np.partition(w,n-k,axis=1)[:,n-k]

def load_model(path,kind):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['constant']: return ck['mean'].numpy(),True
    model=LSTMAutoencoder(ck['hidden'],ck['latent']) if kind=='lstm' else TransformerAutoencoder(ck['window'],ck['dim'],ck['heads'],ck['latent'])
    model.load_state_dict(ck['state_dict']); model.eval(); return model,False

def residual(model,constant,x):
    if constant: return (x-model)**2
    with torch.inference_mode():
        return np.concatenate([((model(b)-b)**2).squeeze(-1).numpy() for b in torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))[:,:,None].split(512)])

def run(processed,lstm,transformer,output):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); start=time.monotonic()
    processed,lstm,transformer,output=map(Path,(processed,lstm,transformer,output)); (output/'scores').mkdir(parents=True,exist_ok=True)
    audit=pd.read_csv(processed/'channel_audit.csv').set_index('channel'); rows=[]; cal=[]; alarms=[]; checks=[]
    for p in sorted(processed.glob('*.npz')):
        ch=p.stem; mission=audit.loc[ch,'mission']
        with np.load(p) as d: v,x,y=d['validation'],d['test'],d['labels'][15:]
        V,T=windows(v,16),windows(x,16); idx=np.arange(15,len(x)); valid=bool((y>=0).all())
        val=[]; test=[]; models=[]; const=[]; thresholds=[]
        for kind,root in [('lstm',lstm),('transformer',transformer)]:
            path=root/'models'/f'{ch}.pt'; model,c=load_model(path,kind); const.append(c); models.append(model)
            vs=residual(model,c,V).mean(1)
            with np.load(root/'scores'/f'{ch}.npz') as old:
                assert np.array_equal(old['index'],idx) and np.array_equal(old['labels'],y) and np.array_equal(old['telemetry_z'],x[15:,0]); ts=old[kind+'_score'].copy()
                thr=float(np.quantile(vs,.99)); np.testing.assert_allclose(thr,old[kind+'_threshold'],rtol=2e-5,atol=1e-7)
                checks.append(dict(channel=ch,model=kind,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),validation_threshold=thr))
            val.append(vs); test.append(ts); thresholds.append(thr)
        scales=np.maximum(thresholds,EPS); vf=fuse(*val,scales); tf=fuse(*test,scales)
        agree=(test[0]>thresholds[0]).astype(np.int8)+(test[1]>thresholds[1]).astype(np.int8)
        saved=dict(index=idx,labels=y,telemetry_z=x[15:,0],lstm_score=test[0],transformer_score=test[1],lstm_threshold=thresholds[0],transformer_threshold=thresholds[1],agreement=agree,fusion_score=tf,constant_fallback=const[0])
        for name,(k,n,q) in VARIANTS.items():
            a,b=persistence(vf,k,n),persistence(tf,k,n); threshold=float(np.quantile(a,q)); pred=b>threshold
            key={'Fusion q99':'fusion','Fusion persistence q99':'persist','AstroFD Hybrid':'hybrid'}[name]
            saved.update({key+'_score':b,key+'_alert':pred,key+'_threshold':threshold})
            cal.append(dict(channel=ch,mission=mission,model=name,k=k,n=n,quantile=q,threshold=threshold,lstm_scale=scales[0],transformer_scale=scales[1],validation_points=len(a),validation_alert_rate=float((a>threshold).mean()),test_points=len(b),constant_fallback=const[0],label_available=valid))
            if valid: rows.append(dict(channel=ch,mission=mission,model=name,ap=float(average_precision_score(y,b)) if y.any() else np.nan,**evaluate(y,pred)))
            if key=='hybrid':
                priority=np.where(pred,np.where((agree==2)&(not const[0]),2,1),0).astype(np.int8); saved['priority']=priority
                intervals=runs(pred); ats=[]
                for lo,hi in intervals:
                    support=np.arange(max(0,lo-4),lo+1); ats.append(int(support[np.argsort(-tf[support],kind='stable')[2]]))
                if ats:
                    r=[residual(m,c,T[ats]) for m,c in zip(models,const)]
                    for z in range(2): np.testing.assert_allclose(r[z].mean(1),test[z][ats],rtol=3e-5,atol=1e-7)
                    for i,(lo,hi) in enumerate(intervals):
                        at=ats[i]; weights=.5*(r[0][i]/scales[0]+r[1][i]/scales[1]); j=int(np.argmax(weights)); total=float(weights.sum())
                        alarms.append(dict(channel=ch,mission=mission,start_index=int(idx[lo]),end_index_inclusive=int(idx[hi-1]),duration_steps=hi-lo,priority='high' if priority[lo]==2 else 'warning',onset_agreement=int(agree[lo]),constant_fallback=const[0],support_window_end=int(idx[at]),top_residual_index=int(idx[at]-15+j),top_residual_share=float(weights[j]/total) if total else 0.,lstm_mse=float(test[0][at]),transformer_mse=float(test[1][at]),onset_persistence_score=float(b[lo]),threshold=threshold,overlaps_label=bool(y[lo:hi].any()) if valid else None))
        np.savez_compressed(output/'scores'/f'{ch}.npz',**saved); print(ch,flush=True)
    df=pd.DataFrame(rows); df.to_csv(output/'channel_metrics.csv',index=False); pd.DataFrame(cal).to_csv(output/'calibration.csv',index=False); pd.DataFrame(alarms).to_csv(output/'alert_explanations.csv',index=False); pd.DataFrame(checks).to_csv(output/'checkpoint_verification.csv',index=False)
    sums=[dict(model=m,mission=g,**aggregate(d if g=='ALL' else d[d.mission==g])) for m,d in df.groupby('model',sort=False) for g in ['ALL','MSL','SMAP']]; out=pd.DataFrame(sums);out.to_csv(output/'summary.csv',index=False)
    prev=pd.read_csv(Path(__file__).with_name('previous_comparison.csv')); pd.concat([prev,out],ignore_index=True).to_csv(output/'comparison.csv',index=False)
    (output/'run_metadata.json').write_text(json.dumps(dict(variants=VARIANTS,primary='AstroFD Hybrid',scale_floor=EPS,window=16,channels_scored=len(checks)//2,channels_evaluated=df.channel.nunique(),test_labels_used_for='evaluation only',torch=torch.__version__,seconds=time.monotonic()-start),indent=2)); print(out[out.mission=='ALL'].to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(); [p.add_argument(n) for n in ('processed','lstm_results','transformer_results','output')]; a=p.parse_args();run(a.processed,a.lstm_results,a.transformer_results,a.output)
