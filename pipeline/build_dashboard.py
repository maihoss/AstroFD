"""Generate a self-contained offline HTML dashboard from frozen scores."""
from pathlib import Path
import gzip,base64,json
import numpy as np,pandas as pd
from plotly.offline import get_plotlyjs
from validate_final import MODELS,ROOT

def build():
    root=ROOT; results=root/'results'; audit=pd.read_csv(root/'data/processed/channel_audit.csv'); ex=pd.read_csv(results/'phase05/alert_explanations.csv'); payload={'models':{k:m for m,(p,k) in MODELS.items()},'channels':{},'metrics':pd.read_csv(results/'phase05/comparison.csv').to_dict('records')}
    for row in audit.itertuples():
        c=row.channel; ds={p:dict(np.load(results/f'phase{p}/scores/{c}.npz')) for p in ('02','03','04','05')}; h=ds['05']; d={'x':h['index'].tolist(),'z':h['telemetry_z'].tolist(),'labels':h['labels'].tolist(),'agreement':h['agreement'].tolist(),'priority':h['priority'].tolist(),'constant':bool(h['constant_fallback']),'s':{},'a':{},'t':{},'explanations':{}}
        for model,(p,k) in MODELS.items():
            v=ds[p];d['s'][k]=v[k+'_score'].tolist();d['a'][k]=v[k+'_alert'].astype(int).tolist();d['t'][k]=float(v[k+'_threshold'])
        for e in ex[ex.channel==c].itertuples():d['explanations'][str(e.start_index)]={k:getattr(e,k) for k in ['support_window_end','top_residual_index','top_residual_share','lstm_mse','transformer_mse']}
        payload['channels'][c]={'mission':row.mission,'data':base64.b64encode(gzip.compress(json.dumps(d,separators=(',',':'),allow_nan=False).encode(),mtime=0)).decode()}
    template=(root/'dashboard/template.html').read_text();(root/'dashboard/AstroFD_Mission_Control.html').write_text(template.replace('__PLOTLY__',get_plotlyjs()).replace('__DATA__',json.dumps(payload,separators=(',',':'),allow_nan=False)))
    print('Built dashboard:',len(payload['channels']),'channels,',len(payload['models']),'models')
if __name__=='__main__':build()
