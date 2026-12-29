"""Run from V2 root with python -u -m experiments.S09_CPT --tokens-m 300 --resume"""
import argparse, hashlib, json, math, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from experiments import S04_CPT as s

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/cpt_300m"
VALID = "80a0f5f20539b3370bc298c5dbe69c7b427e23bc0fa9bb64940024a7d8d98cca"

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2),b''):
            h.update(chunk)
    return h.hexdigest()

def atomic_json(path, obj):
    tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj,indent=2),encoding='utf8')
    tmp.replace(path)

def batches(group, micro):
    batch=[]
    for b in group:
        if batch and len(batch[0])!=len(b):
            yield batch
            batch=[]
        batch.append(b)
        if len(batch)==micro:
            yield batch
            batch=[]
    if batch:
        yield batch

def update(model,opt,sch,group,micro):
    model.train()
    opt.zero_grad(set_to_none=True)
    tokens=sum(map(len,group))
    count=tokens-len(group)
    lr=opt.param_groups[0]['lr']
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    total=0.
    for batch in batches(group,micro):
        ids=torch.as_tensor(np.stack(batch),device='cuda',dtype=torch.long)
        n=ids.numel()-len(batch)
        loss=model(input_ids=ids,labels=ids,use_cache=False).loss
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        (loss*(n/count)).backward()
        total+=loss.item()*n
        del ids,loss
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    sch.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    sec=time.perf_counter()-start
    return dict(Tokens=tokens,Loss_Tokens=count,Learning_Rate=lr,Gradient_Norm=norm.item(),
                Train_Loss=total/count,Time_Seconds=sec,Tokens_Per_Second=tokens/sec,
                Peak_VRAM_GiB=torch.cuda.max_memory_allocated()/1024**3)

def save(out,model,opt,sch,step,history,sig):
    staging=out/'pending.pt'
    latest=out/'latest.pt'
    s.save_checkpoint(staging,model,opt,sch,step,history,sig)
    if latest.exists():
        latest.replace(out/'previous.pt')
    staging.replace(latest)
    print('Drive latest.pt ready',step,history[-1]['Cumulative_Tokens'],flush=True)

def snapshot(out,model,m,step,tokens,sig):
    path=out/f'weights_{m}M.pt'
    tmp=path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(),step=step,tokens=tokens,signature=sig),tmp)
    tmp.replace(path)
    print('Saved weights',path,tokens,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tokens-m',type=int,choices=(100,150,200,250,300),default=300)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--micro',type=int,choices=(1,2),default=2)
    p.add_argument('--save-every',type=int,default=500)
    args=p.parse_args()
    if args.save_every<1: p.error('save-every must be positive')
    target=args.tokens_m*1_000_000
    out=ROOT/'checkpoints'/'M04'/f'cpt_{args.tokens_m}m'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'completed.json').exists():
        print('Already completed',out)
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 CUDA GPU required')
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from causal_conv1d import causal_conv1d_fn
    s.set_seed(42)
    if not (DATA/'manifest.json').exists():
        raise RuntimeError('Wait for S08 COMPLETED')
    meta=json.loads((DATA/'manifest.json').read_text())
    if meta['train_tokens']!=300_000_000 or meta['block_size']!=1024 or s.BLOCK_SIZE!=1024:
        raise ValueError('Unexpected dataset settings')
    print('Checking data hashes...')
    for split in ('train','validation'):
        if sha(DATA/f'{split}.npy')!=meta[split+'_sha256']:
            raise ValueError(split+' checksum mismatch')
    train=np.load(DATA/'train.npy')
    valid=np.load(DATA/'validation.npy')
    if (train.shape!=(300_000_000,) or valid.shape!=(100_000,) or meta['validation_sha256']!=VALID
        or train.dtype!=np.int32 or valid.dtype!=np.int32):
        raise ValueError('Dataset validation failed')
    blocks=s.create_blocks(train[:target])
    validation=s.create_blocks(valid)
    random.Random(42).shuffle(blocks)
    random.Random(42).shuffle(validation)
    steps=math.ceil(len(blocks)/8)
    sig=dict(model='M04',seed=42,train_sha256=meta['train_sha256'],validation_sha256=VALID,
             target=target,steps=steps,block_size=1024,blocks_per_step=8,lr=1e-5,
             weight_decay=.01,warmup=.05,dtype='torch.bfloat16',optimizer='AdamW8bit',
             s04=sha(Path(s.__file__)),s09=sha(Path(__file__)))
    latest=out/'latest.pt'
    previous=out/'previous.pt'
    resume=latest if latest.exists() else previous
    if resume.exists() and not args.resume: raise RuntimeError('Use --resume')
    if not resume.exists() and (out/'history.csv').exists():
        raise RuntimeError('History exists without a recoverable checkpoint. Inspect Drive before restarting.')
    print('M04',out,'steps',steps,'micro',args.micro,'accum',8//args.micro)
    s.WARMUP_RATIO=.05
    s.DTYPE=torch.bfloat16
    model=s.build_model('M04')
    if hasattr(model,'activation_checkpointing_disable'):
        model.activation_checkpointing_disable()
    else:
        model.gradient_checkpointing_disable()
    enabled=(model.is_activation_checkpointing if hasattr(model,'is_activation_checkpointing')
             else model.is_gradient_checkpointing)
    if enabled: raise RuntimeError('Checkpointing still enabled')
    model.config.use_cache=False
    opt=s.bnb.optim.AdamW8bit(model.parameters(),lr=1e-5,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    sch=s.create_scheduler(opt,steps)
    def validate():
        v=float(s.validate(model,validation))
        if not math.isfinite(v): raise FloatingPointError('Validation loss')
        return dict(Validation_Loss=v,Perplexity=math.exp(v))
    if resume.exists():
        print('Restoring',resume)
        start,history=s.restore_checkpoint(resume,model,opt,sch,sig)
    else:
        start=0
        history=[dict(Model='M04',Step=0,Cumulative_Tokens=0,**validate())]
    total=history[-1]['Cumulative_Tokens']
    if total!=sum(map(len,blocks[:start*8])) or history[-1]['Step']!=start:
        raise RuntimeError('Checkpoint token count mismatch')
    print('Start step',start,'tokens',total,flush=True)
    def csv():
        temp=out/'history.csv.tmp'
        pd.DataFrame(history).to_csv(temp,index=False)
        temp.replace(out/'history.csv')
    bar=tqdm(range(start,steps),initial=start,total=steps,desc='M04 CPT')
    for i in bar:
        row=update(model,opt,sch,blocks[i*8:(i+1)*8],args.micro)
        step=i+1
        before=total
        total+=row['Tokens']
        row.update(Model='M04',Step=step,Cumulative_Tokens=total,Micro_Batch=args.micro)
        marks=[m for m in (10,25,50,100,150,200,250) if m<args.tokens_m and before<m*1_000_000<=total]
        if step%1000==0 or step==steps or marks:
            row.update(validate())
            tqdm.write(f"Step {step} | tokens {total} | validation {row['Validation_Loss']:.6f}")
        history.append(row)
        bar.set_postfix(loss=round(row['Train_Loss'],3),tps=round(row['Tokens_Per_Second']),
                        VRAM=round(row['Peak_VRAM_GiB'],2),tokens=total)
        for m in marks: snapshot(out,model,m,step,total,sig)
        if step==50 or step%args.save_every==0 or step==steps or marks:
            save(out,model,opt,sch,step,history,sig)
            csv()
    if total!=target: raise RuntimeError('Token count mismatch')
    csv()
    model.config.use_cache=True
    model.save_pretrained(out/'final',safe_serialization=True,max_shard_size='3GB')
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained(meta['tokenizer']).save_pretrained(out/'final')
    atomic_json(out/'completed.json',dict(**sig,tokens=total,final_validation_loss=history[-1]['Validation_Loss'],
                throughput=total/sum(r.get('Time_Seconds',0) for r in history)))
    print('S09 COMPLETED',out)

if __name__=='__main__':
    main()
