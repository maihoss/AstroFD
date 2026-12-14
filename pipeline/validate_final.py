"""Re-infer frozen checkpoints, rebuild all saved masks and recompute metrics."""
import hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from baselines import windows,evaluate,aggregate
from hybrid import load_model,residual,fuse,persistence,VARIANTS,EPS
from sklearn.metrics import average_precision_score
from lstm_autoencoder import scores as lstm_scores
from transformer_autoencoder import scores as transformer_scores
ROOT=Path(__file__).resolve().parents[1]
MODELS={'Z-score':('02','z_score'),'Isolation Forest':('02','isolation_forest'),'PCA':('02','pca'),'LSTM AE':('03','lstm'),'Transformer AE':('04','transformer'),'Fusion q99':('05','fusion'),'Fusion persistence q99':('05','persist'),'AstroFD Hybrid':('05','hybrid')}
def run():
    start=time.monotonic(); torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    data=ROOT/'data/processed'; out=ROOT/'validation'; out.mkdir(exist_ok=True); results=ROOT/'results'; audit=pd.read_csv(data/'channel_audit.csv').set_index('channel'); hashes=pd.read_csv(results/'phase05/checkpoint_verification.csv').set_index(['channel','model']); rows=[]; checks=[]; causal=[]; sensitivity=[]; alternate_rows=[]
    for ch in audit.index:
        print(ch,flush=True)
        with np.load(data/f'{ch}.npz') as f: x,v,y=f['test'],f['validation'],f['labels'][15:]
        T,V=windows(x,16),windows(v,16); idx=np.arange(15,len(x)); ds={p:dict(np.load(results/f'phase{p}/scores/{ch}.npz')) for p in ('02','03','04','05')}
        for d in ds.values():
            np.testing.assert_array_equal(d['index'],idx); np.testing.assert_array_equal(d['labels'],y); np.testing.assert_array_equal(d['telemetry_z'],x[15:,0]);
        vv=[]; tt=[]; alt=[]; th=[]
        for p,k in [('03','lstm'),('04','transformer')]:
            path=results/f'phase{p}/models/{ch}.pt'; sha=hashlib.sha256(path.read_bytes()).hexdigest(); assert sha==hashes.loc[(ch,k),'checkpoint_sha256']; model,c=load_model(path,k)
            vs=residual(model,c,V).mean(1); alternative=residual(model,c,T).mean(1); ts=alternative if c else (lstm_scores if k=='lstm' else transformer_scores)(model,T); threshold=float(np.quantile(vs,.99)); original_v=vs if c else (lstm_scores if k=='lstm' else transformer_scores)(model,V); original_threshold=float(np.quantile(original_v,.99)); d=ds[p]; np.testing.assert_allclose(original_threshold,d[k+'_threshold'],rtol=2e-5,atol=1e-7); np.testing.assert_allclose(ts,d[k+'_score'],rtol=3e-5,atol=1e-7); np.testing.assert_array_equal(ts>original_threshold,d[k+'_alert']);
            vv.append(vs); tt.append(ts); alt.append(alternative); th.append(threshold); checks.append(dict(channel=ch,model=k,constant_fallback=c,windows=len(ts),max_abs_score_diff=float(np.max(np.abs(ts-d[k+'_score']))),sha256=sha))
        fv,ft=fuse(*vv,np.maximum(th,EPS)),fuse(*tt,np.maximum(th,EPS));
        for name,(k,n,q) in VARIANTS.items():
            key=MODELS[name][1]; a,b=persistence(fv,k,n),persistence(ft,k,n); t=np.quantile(a,q); d=ds['05']; np.testing.assert_allclose(t,d[key+'_threshold'],rtol=3e-5,atol=1e-7); np.testing.assert_allclose(b,d[key+'_score'],rtol=3e-5,atol=1e-7); 
            np.testing.assert_array_equal(b>t,d[key+'_alert']); alt_b=persistence(fuse(*alt,np.maximum(th,EPS)),k,n); diff=int(np.sum((alt_b>t)!=d[key+'_alert']));
            if diff: sensitivity.append(dict(channel=ch,model=name,changed_points=diff,threshold=float(t),max_abs_fusion_score_diff=float(np.max(np.abs(alt_b-b)))))
            if (y>=0).all(): alternate_rows.append(dict(channel=ch,mission=audit.loc[ch,'mission'],model=name,ap=average_precision_score(y,alt_b) if y.any() else np.nan,**evaluate(y,alt_b>t)))
            cut=len(ft)//2; np.testing.assert_allclose(persistence(ft[:cut],k,n),b[:cut]);
        causal.append(ch)
        for model,(p,key) in MODELS.items():
            d=ds[p]; score=d[key+'_score']; pred=d[key+'_alert']; assert np.isfinite(score).all(); np.testing.assert_array_equal(score>d[key+'_threshold'],pred)
            if (y>=0).all(): rows.append(dict(channel=ch,mission=audit.loc[ch,'mission'],model=model,ap=average_precision_score(y,score) if y.any() else np.nan,**evaluate(y,pred)))
    df=pd.DataFrame(rows); summaries=pd.DataFrame([dict(model=m,mission=g,**aggregate(z if g=='ALL' else z[z.mission==g])) for m,z in df.groupby('model',sort=False) for g in ['ALL','MSL','SMAP']]); old=pd.read_csv(results/'phase05/comparison.csv'); cols=[c for c in summaries if c not in ['model','mission']]; np.testing.assert_allclose(summaries.set_index(['model','mission']).sort_index()[cols],old.set_index(['model','mission']).sort_index()[cols],rtol=1e-9,atol=1e-9,equal_nan=True)
    ex=pd.read_csv(results/'phase05/alert_explanations.csv'); assert (ex.top_residual_index<=ex.support_window_end).all() and (ex.support_window_end<=ex.start_index).all() and ex.top_residual_share.between(0,1).all()
    pd.DataFrame(checks).to_csv(out/'checkpoint_replay.csv',index=False); df.to_csv(out/'recomputed_channel_metrics.csv',index=False); summaries.to_csv(out/'recomputed_summary.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(out/'threshold_sensitivity.csv',index=False); alt_df=pd.DataFrame(alternate_rows); pd.DataFrame([dict(model=m,mission='ALL',**aggregate(z)) for m,z in alt_df.groupby('model')]).to_csv(out/'alternate_reduction_summary.csv',index=False)
    meta=dict(status='PASS_WITH_NUMERICAL_CAVEAT' if sensitivity else 'PASS',threshold_sensitive_configurations=len(sensitivity),channels=len(audit),labeled_channels=df.channel.nunique(),checkpoints=len(checks),neural_windows=sum(i['windows'] for i in checks),causal_fusion_prefix_channels=len(causal),model_mission_rows=len(summaries),explanations=len(ex),max_abs_score_difference=max(i['max_abs_score_diff'] for i in checks),seconds=round(time.monotonic()-start,2),scope='Original scoring-path frozen checkpoint re-inference, saved masks and metric recomputation. Alternate NumPy reduction sensitivity reported separately. Not independent data validation. Baselines use saved scores, not refit in this audit.')
    (out/'audit.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
if __name__=='__main__':run()
