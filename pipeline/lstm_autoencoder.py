"""Per-channel causal LSTM autoencoder; validation-only calibration."""
import argparse,json,time,platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score
from baselines import windows,evaluate,aggregate

class LSTMAutoencoder(nn.Module):
    def __init__(self,hidden=12,latent=4):
        super().__init__(); self.encoder=nn.LSTM(1,hidden,batch_first=True); self.compress=nn.Linear(hidden,latent); self.decoder=nn.LSTM(latent,hidden,batch_first=True); self.output=nn.Linear(hidden,1)
    def forward(self,x):
        _,(h,_)=self.encoder(x); z=self.compress(h[-1]); d,_=self.decoder(z[:,None,:].expand(-1,x.shape[1],-1).contiguous()); return self.output(d)

def tensor(x): return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))[:,:,None]
def scores(model,x):
    model.eval()
    with torch.inference_mode(): return np.concatenate([((model(v)-v)**2).mean(dim=(1,2)).numpy() for v in tensor(x).split(512)])

def run(processed,output,window=16,quantile=.99,seed=42,epochs=8,batch=256):
    start=time.monotonic(); torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    processed,output=Path(processed),Path(output); output.mkdir(parents=True,exist_ok=True)
    for p in ('scores','models'): (output/p).mkdir(exist_ok=True)
    audit=pd.read_csv(processed/'channel_audit.csv').set_index('channel'); rows=[]; cal=[]; losses=[]
    for n,f in enumerate(sorted(processed.glob('*.npz')),1):
        ch=f.stem; torch.manual_seed(seed); rng=torch.Generator().manual_seed(seed)
        with np.load(f,allow_pickle=False) as p: fit,val,test,labels=[p[k] for k in ('train','validation','test','labels')]
        X,V,T=[windows(x,window) for x in (fit,val,test)]; y=labels[window-1:]; idx=np.arange(window-1,len(test)); constant=bool(np.max(np.ptp(X,axis=0))==0)
        if constant:
            mean=X.mean(axis=0); vs,ts=[np.mean((a-mean)**2,axis=1) for a in (V,T)]; torch.save({'constant':True,'mean':torch.tensor(mean),'window':window},output/'models'/f'{ch}.pt')
        else:
            model=LSTMAutoencoder(); opt=torch.optim.Adam(model.parameters(),lr=.003); data=tensor(X)
            for epoch in range(1,epochs+1):
                model.train(); total=0.
                for ids in torch.randperm(len(data),generator=rng).split(batch):
                    b=data[ids]; opt.zero_grad(set_to_none=True); loss=((model(b)-b)**2).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); total+=float(loss.detach())*len(b)
                losses.append(dict(channel=ch,epoch=epoch,train_mse=total/len(data)))
            vs,ts=scores(model,V),scores(model,T); torch.save({'constant':False,'state_dict':model.state_dict(),'window':window,'hidden':12,'latent':4},output/'models'/f'{ch}.pt')
        assert np.isfinite(vs).all() and np.isfinite(ts).all()
        threshold=float(np.quantile(vs,quantile)); pred=ts>threshold; available=bool((y>=0).all()); mission=audit.loc[ch,'mission']
        np.savez_compressed(output/'scores'/f'{ch}.npz',index=idx,telemetry_z=test[window-1:,0],labels=y,lstm_score=ts,lstm_alert=pred,lstm_threshold=threshold)
        cal.append(dict(channel=ch,mission=mission,model='LSTM AE',threshold=threshold,validation_points=len(vs),validation_alert_rate=float((vs>threshold).mean()),test_points=len(ts),label_available=available,constant_training=constant))
        if available: rows.append(dict(channel=ch,mission=mission,model='LSTM AE',ap=float(average_precision_score(y,ts)) if y.any() else np.nan,**evaluate(y,pred)))
        print(f'{n:02d} {ch} constant={constant} threshold={threshold:.6g}',flush=True)
    df=pd.DataFrame(rows); df.to_csv(output/'channel_metrics.csv',index=False); pd.DataFrame(cal).to_csv(output/'thresholds.csv',index=False); pd.DataFrame(losses).to_csv(output/'training_loss.csv',index=False)
    summaries=[dict(model='LSTM AE',mission=m,**aggregate(df if m=='ALL' else df[df.mission==m])) for m in ['ALL',*sorted(df.mission.unique())]]; pd.DataFrame(summaries).to_csv(output/'summary.csv',index=False)
    meta=dict(window=window,quantile=quantile,seed=seed,epochs=epochs,batch=batch,hidden=12,latent=4,learning_rate=.003,channels_scored=len(cal),channels_evaluated=int(df.channel.nunique()),constant_channels=sum(c['constant_training'] for c in cal),python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,device='cpu',seconds=round(time.monotonic()-start,2)); (output/'run_metadata.json').write_text(json.dumps(meta,indent=2)); print(pd.DataFrame(summaries).to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('processed'); p.add_argument('output'); a=p.parse_args(); run(a.processed,a.output)
