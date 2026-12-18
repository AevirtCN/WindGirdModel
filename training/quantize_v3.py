#!/usr/bin/env python3
import argparse, json, os, time
import numpy as np, torch
from model_v3 import build_v3, count_params
from train_ember import binary_metrics

def load(path):
    ck=torch.load(path,map_location='cpu',weights_only=False); cfg=ck.get('config',{})
    m=build_v3(cfg.get('kind','base')); m.load_state_dict(ck['model']); return m,ck

def ev(m, feat, lab, idx, bs=8192):
    m.eval(); s=np.empty(len(idx),dtype=np.float32); t0=time.time()
    with torch.no_grad():
        for i in range(0,len(idx),bs):
            j=idx[i:i+bs]; x=torch.from_numpy(np.asarray(feat[j],dtype=np.float32)); s[i:i+len(j)]=torch.sigmoid(m(x)).numpy()
    dt=time.time()-t0
    return binary_metrics(np.asarray(lab[idx]).astype(np.int8),s), dt/len(idx)*1000

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',required=True); ap.add_argument('--out',required=True); ap.add_argument('--cache',default='cache/v3_1220'); ap.add_argument('--sample',type=int,default=16573); a=ap.parse_args()
    m,ck=load(a.ckpt); meta=json.load(open(os.path.join(a.cache,'meta.json'))); feat=np.load(os.path.join(a.cache,'features.f16'),mmap_mode='r'); lab=np.load(os.path.join(a.cache,'labels.u8'),mmap_mode='r')
    vs=int(meta['files'][-1]['offset']); idx=np.arange(vs,len(lab))[:a.sample]
    r,ms=ev(m,feat,lab,idx); print(f'[fp32] auc={r["auc"]:.5f} acc={r["acc"]:.4f} tpr@1e-3={r["tpr_at_fpr_1e3"]:.4f} {ms:.2f} ms/1k',flush=True)
    qm=torch.quantization.quantize_dynamic(m,{torch.nn.Linear},dtype=torch.qint8); rq,msq=ev(qm,feat,lab,idx)
    print(f'[int8] auc={rq["auc"]:.5f} acc={rq["acc"]:.4f} tpr@1e-3={rq["tpr_at_fpr_1e3"]:.4f} {msq:.2f} ms/1k',flush=True)
    torch.save({'model':qm.state_dict(),'config':ck['config'],'quantized':'dynamic_int8','fp32_metrics':r,'int8_metrics':rq},a.out)
    print('[save]',a.out,round(os.path.getsize(a.out)/1024**2,2),'MB',flush=True)
if __name__=='__main__': main()
