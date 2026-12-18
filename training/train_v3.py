#!/usr/bin/env python3
"""Train Availtr V3 on the 1220-dim dataset (log1p-f16 cache)."""
from __future__ import annotations
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn
from model_v3 import build_v3, count_params
from train_ember import binary_metrics

class Cache:
    def __init__(self, path):
        self.meta=json.load(open(os.path.join(path,'meta.json'),encoding='utf-8'))
        self.feat=np.load(os.path.join(path,'features.f16'),mmap_mode='r')
        self.lab=np.load(os.path.join(path,'labels.u8'),mmap_mode='r')
        self.n=int(self.lab.shape[0])
        self.dim=int(self.feat.shape[1])
    def batch(self, idx):
        return (torch.from_numpy(np.asarray(self.feat[idx],dtype=np.float32)),
                torch.from_numpy(np.asarray(self.lab[idx],dtype=np.float32)))

@torch.no_grad()
def evaluate(m, data, idx, batch=8192):
    m.eval(); s=np.empty(len(idx),dtype=np.float32)
    for i in range(0,len(idx),batch):
        x,_=data.batch(idx[i:i+batch]); s[i:i+len(x)]=torch.sigmoid(m(x)).numpy()
    return binary_metrics(np.asarray(data.lab[idx]).astype(np.int8), s)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',default='v3'); ap.add_argument('--kind',default='base',choices=['base','mini'])
    ap.add_argument('--cache',default='cache/v3_1220'); ap.add_argument('--out-dir',default='models/v3')
    ap.add_argument('--epochs',type=int,default=8); ap.add_argument('--batch',type=int,default=1024)
    ap.add_argument('--lr',type=float,default=1e-3); ap.add_argument('--wd',type=float,default=1e-4)
    ap.add_argument('--threads',type=int,default=0); ap.add_argument('--seed',type=int,default=20261218)
    ap.add_argument('--backup-every',type=int,default=5); ap.add_argument('--max-backups',type=int,default=750)
    ap.add_argument('--patience',type=int,default=3); ap.add_argument('--resume',action='store_true')
    ap.add_argument('--init',default=''); ap.add_argument('--teacher',default='')
    ap.add_argument('--temperature',type=float,default=2.0); ap.add_argument('--alpha',type=float,default=0.7)
    args=ap.parse_args()
    os.makedirs(args.out_dir,exist_ok=True); os.makedirs(os.path.join(args.out_dir,'logs'),exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(args.threads or min(8,os.cpu_count() or 4))
    data=Cache(args.cache)
    files=data.meta['files']; val_start=int(files[-1]['offset'])
    train_idx=np.arange(0,val_start,dtype=np.int64); val_idx=np.arange(val_start,data.n,dtype=np.int64)
    m=build_v3(args.kind)
    if args.init:
        ck=torch.load(args.init,map_location='cpu',weights_only=False); m.load_state_dict(ck['model'])
    teacher=None
    if args.teacher:
        tck=torch.load(args.teacher,map_location='cpu',weights_only=False)
        teacher=build_v3(tck.get('config',{}).get('kind','base')); teacher.load_state_dict(tck['model']); teacher.eval()
        for p in teacher.parameters(): p.requires_grad_(False)
        all_idx=np.concatenate([train_idx,val_idx]); soft=np.empty(len(all_idx),dtype=np.float32)
        with torch.no_grad():
            for i in range(0,len(all_idx),8192):
                x,_=data.batch(all_idx[i:i+8192]); soft[i:i+len(x)]=torch.sigmoid(teacher(x)).numpy()
        full=np.zeros(data.n,dtype=np.float32); full[all_idx]=soft
        print(f'[teacher] {args.teacher} precomputed soft targets',flush=True)
    else:
        full=None
    print(f'[v3] name={args.name} kind={args.kind} params={count_params(m):,} dim={data.dim} train={len(train_idx)} val={len(val_idx)}',flush=True)
    opt=torch.optim.AdamW(m.parameters(),lr=args.lr,weight_decay=args.wd)
    steps=math.ceil(len(train_idx)/args.batch); total=steps*args.epochs
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:0.5*(1+math.cos(math.pi*min(1.0,s/max(1,total)))))
    bce=nn.BCEWithLogitsLoss(); rng=np.random.default_rng(args.seed)
    last=os.path.join(args.out_dir,f'{args.name}_last.pt'); best=os.path.join(args.out_dir,f'{args.name}_best.pt')
    start=0; best_auc=-1.0; no_imp=0
    if args.resume and os.path.exists(last):
        ck=torch.load(last,map_location='cpu',weights_only=False); m.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        start=int(ck['epoch'])+1; best_auc=float(ck.get('best_auc',-1)); no_imp=int(ck.get('no_improve',0))
        print('[resume] epoch',start,'best_auc',best_auc,flush=True)
    for epoch in range(start,args.epochs):
        m.train(); perm=rng.permutation(train_idx); t0=time.time(); run=0.0
        for step,s in enumerate(range(0,len(perm),args.batch)):
            idx=perm[s:s+args.batch]; x,y=data.batch(idx)
            opt.zero_grad(set_to_none=True); logits=m(x)
            loss=bce(logits,y)
            if full is not None:
                ts=torch.from_numpy(full[idx]); loss=args.alpha*bce(logits,ts)+(1-args.alpha)*loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); sched.step(); run+=loss.item()
            if (step+1)%100==0:
                print(f'[v3:{args.name}] ep{epoch+1}/{args.epochs} step {step+1}/{steps} loss={run/100:.4f} {len(perm)/(time.time()-t0):.0f} smp/s',flush=True); run=0.0
        met=evaluate(m,data,val_idx)
        print(f'[eval:{args.name}] epoch {epoch+1} auc={met["auc"]:.5f} acc={met["acc"]:.4f} f1={met["f1"]:.4f} tpr@1e-3={met["tpr_at_fpr_1e3"]:.4f}',flush=True)
        with open(os.path.join(args.out_dir,'logs',f'metrics_{args.name}.jsonl'),'a',encoding='utf-8') as f: f.write(json.dumps({'model':args.name,'epoch':epoch+1,**met})+'\n')
        ck={'model':m.state_dict(),'opt':opt.state_dict(),'sched':sched.state_dict(),'epoch':epoch,'best_auc':max(best_auc,met['auc']),'no_improve':no_imp,'metrics':met,
            'config':{'model_name':args.name,'kind':args.kind,'dim':data.dim,'hidden':512 if args.kind=='base' else 192,'mid':256 if args.kind=='base' else 96,'dropout':0.2 if args.kind=='base' else 0.1,
                      'dataset':'V3_1220(log1p)','batch':args.batch,'lr':args.lr,'teacher':args.teacher}}
        if met['auc']>best_auc:
            best_auc=met['auc']; no_imp=0; torch.save(ck,best); print(f'[ckpt:{args.name}] best auc={best_auc:.5f}',flush=True)
        else:
            no_imp+=1; print(f'[watch:{args.name}] no improvement #{no_imp}',flush=True)
        ck['no_improve']=no_imp; torch.save(ck,last)
        if args.backup_every>0 and (epoch+1)%args.backup_every==0:
            bd=os.path.join(args.out_dir,'backups'); os.makedirs(bd,exist_ok=True)
            bp=os.path.join(bd,f'{args.name}_ep{epoch+1:03d}_auc_{met["auc"]:.5f}.pt'); torch.save(ck,bp)
            bf=sorted(os.listdir(bd))
            for old in bf[:max(0,len(bf)-args.max_backups)]: os.remove(os.path.join(bd,old))
        if no_imp>=args.patience: print(f'[early-stop:{args.name}] best={best_auc:.5f}',flush=True); break
    print(f'[done:{args.name}] best_auc={best_auc:.5f}',flush=True)
if __name__=='__main__': main()
