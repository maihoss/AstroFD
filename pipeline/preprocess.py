import argparse, ast, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

def run(archive, output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    records=[]
    with zipfile.ZipFile(archive) as z:
        labels=pd.read_csv(z.open('labeled_anomalies.csv'))
        arrays={s:{Path(n).stem:np.load(io.BytesIO(z.read(n)),allow_pickle=False) for n in z.namelist() if f'/{s}/' in n and n.endswith('.npy')} for s in ('train','test')}
        assert arrays['train'].keys()==arrays['test'].keys()
        for channel,train in sorted(arrays['train'].items()):
            test=arrays['test'][channel]; rows=labels[labels.chan_id==channel]
            assert train.shape[1]==test.shape[1] and np.isfinite(train).all() and np.isfinite(test).all()
            split=int(.8*len(train)); fit=train[:split]; val=train[split:]
            mean=fit.mean(axis=0); scale=fit.std(axis=0); scale=np.where(scale<1e-8,1,scale)
            mask=np.zeros(len(test),dtype=np.int8) if len(rows) else np.full(len(test),-1,dtype=np.int8)
            for _,r in rows.iterrows():
                assert r.num_values==len(test)
                for a,b in ast.literal_eval(r.anomaly_sequences):
                    assert 0<=a<=b<len(test); mask[a:b+1]=1
            np.savez_compressed(output/f'{channel}.npz',train=((fit-mean)/scale).astype('float32'),validation=((val-mean)/scale).astype('float32'),test=((test-mean)/scale).astype('float32'),labels=mask,mean=mean,scale=scale)
            records.append(dict(channel=channel,mission=rows.spacecraft.iloc[0] if len(rows) else 'unknown',train=len(fit),validation=len(val),test=len(test),features=train.shape[1],label_rows=len(rows),anomalous_steps=int((mask==1).sum())))
    pd.DataFrame(records).to_csv(output/'channel_audit.csv',index=False)
    print(f'Processed {len(records)} channels')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('archive'); p.add_argument('output'); a=p.parse_args(); run(a.archive,a.output)
