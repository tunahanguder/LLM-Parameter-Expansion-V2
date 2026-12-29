"""V2 proje kökünde %run /content/S08_FineMath300M.py ile çalıştırın."""
import hashlib, json, os, re, shutil, sys, tempfile
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

TARGET = 300_000_000
CHUNK = 5_000_000
VALID_SHA = "80a0f5f20539b3370bc298c5dbe69c7b427e23bc0fa9bb64940024a7d8d98cca"
MARKERS = ("=", r"\frac", r"\sqrt", r"\begin", "theorem", "proof", "equation",
           "solution", "calculate", "integral", "derivative")

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()

def check(ok, message):
    if not ok:
        raise RuntimeError(message)

def save(p, data):
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding="utf8")
    tmp.replace(p)

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def copy(src, dst):
    tmp = dst.with_suffix(dst.suffix+'.tmp')
    shutil.copyfile(src, tmp)
    check(sha(src)==sha(tmp), str(dst))
    tmp.replace(dst)

def main():
    root=Path.cwd()
    sys.path.insert(0,str(root))
    from experiments import S03_CPTData as s
    from huggingface_hub import HfApi
    import datasets, transformers
    from tqdm.auto import tqdm
    old=root/'data/cpt'
    out=root/'data/cpt_300m'
    parts=out/'parts'
    parts.mkdir(parents=True,exist_ok=True)
    meta=read(old/'manifest.json')
    val=old/'validation.npy'
    check(sha(val)==VALID_SHA==meta['validation_sha256'], 'Validation hash mismatch')
    check(np.load(val).shape==(100000,), 'Validation shape')
    valid=pd.read_csv(old/'documents.csv',keep_default_na=False)
    valid=valid[valid.Split=='Validation'].copy()
    check(len(valid)==67 and valid.used_tokens.sum()==100000, 'Validation metadata')
    seen=set(valid['hash'])
    urls=set(valid.url)-{''}
    files=[root/'data'/sub/(name+'.jsonl') for sub in ('gsm8k','sft')
           for name in ('train','validation')]
    files.extend([root/'data/gsm8k/test.jsonl',Path(s.EVAL_FILE)])
    cfg=out/'config.json'
    done=out/'manifest.json'
    current=dict(target=TARGET,chunk=CHUNK,seed=42,buffer=5000,
                 input_hashes={str(p.relative_to(root)):sha(p) for p in files+[old/'documents.csv',old/'manifest.json']},
                 source=sha(Path(s.__file__)),script=sha(Path(__file__)))
    if cfg.exists():
        conf=read(cfg)
        check(all(conf[k]==v for k,v in current.items()),'Kaynak veya ayarlar değişmiş. Eski parçalar korunuyor.')
    else:
        check(not done.exists() and not any(parts.iterdir()) and not (out/'train.npy').exists(),'Mevcut çıktı bulundu')
        api=HfApi()
        conf=dict(current,dataset_rev=api.dataset_info(meta['dataset']).sha,
                  tokenizer_rev=api.model_info(meta['tokenizer']).sha,
                  datasets=datasets.__version__,transformers=transformers.__version__)
        save(cfg,conf)
    if done.exists():
        m=read(done)
        for name in ('train','validation'):
            check(sha(out/(name+'.npy'))==m[name+'_sha256'],'Hash mismatch '+name)
        check(sha(out/'documents.csv')==m['documents_sha256'],'Metadata hash')
        print('COMPLETED',out,m['train_tokens'])
        return
    check(conf['datasets']==datasets.__version__ and conf['transformers']==transformers.__version__,
          'Devam için config.json içindeki paket sürümlerini kullanın')
    frames=[]
    total=scanned=i=0
    rejected=Counter()
    def paths(i):
        return tuple(parts/f'{i:04d}.{ext}' for ext in ('npy','csv','json'))
    while paths(i)[2].exists():
        a,b,c=paths(i)
        info=read(c)
        check(sha(a)==info['a'] and sha(b)==info['b'],f'Bozuk parça {i}')
        df=pd.read_csv(b,keep_default_na=False)
        seen.update(df['hash'])
        urls.update(set(df.url)-{''})
        frames.append(df)
        total+=info['tokens']
        scanned=info['scanned']
        rejected=Counter(info['rejected'])
        i+=1
    print(f'Kayıtlı {total:,} token, {scanned:,} kaynak satırı',flush=True)
    if total<TARGET:
        tok=transformers.AutoTokenizer.from_pretrained(meta['tokenizer'],revision=conf['tokenizer_rev'])
        check(tok.eos_token_id==248046,'EOS değişmiş')
        index=set()
        for p,n in zip(files,[5000,400,5000,400,1319,1939]):
            rows=s.read_jsonl(p)
            check(len(rows)==n,str(p))
            for r in rows:
                w=s.normalize(r['question']).split()
                index.update(' '.join(w[j:j+13]) for j in range(len(w)-12))
        print('Korunan 13-gram',len(index),flush=True)
        ds=datasets.load_dataset(meta['dataset'],name=meta['subset'],split='train',
            streaming=True,revision=conf['dataset_rev']).shuffle(seed=42,buffer_size=5000)
        if scanned:
            print('Önceki satırlar yeniden tokenleştirilmeden geçiliyor. Bu işlem zaman alabilir.',flush=True)
            ds=ds.skip(scanned)
        buf=np.empty(CHUNK+8193,dtype=np.int32)
        pos=0
        docs=[]
        with tqdm(total=TARGET,initial=total,unit='tok',unit_scale=True) as bar:
            for row in ds:
                scanned+=1
                if row.get('int_score')!=5:
                    rejected['score']+=1
                    continue
                if row.get('language')!='en' or (row.get('language_score') or 0)<.80:
                    rejected['language']+=1
                    continue
                text=(row.get('text') or '').strip()
                norm=s.normalize(text)
                url=row.get('url') or ''
                h=hashlib.sha256(norm.encode()).hexdigest()
                if h in seen or (url and url in urls):
                    rejected['duplicate_or_validation']+=1
                    continue
                if re.search(r'\b(gsm8k|aime)\b',norm) or not any(m in norm for m in MARKERS):
                    rejected['content']+=1
                    continue
                if s.has_overlap(norm,index):
                    rejected['overlap']+=1
                    continue
                ids=tok.encode(text,add_special_tokens=False)
                if not 256<=len(ids)<=8192:
                    rejected['length']+=1
                    continue
                ids.append(tok.eos_token_id)
                n=min(len(ids),TARGET-total)
                buf[pos:pos+n]=ids[:n]
                docs.append(dict(url=url,hash=h,score=float(row['score']),original_tokens=len(ids),
                                 used_tokens=n,Split='Train'))
                seen.add(h)
                if url: urls.add(url)
                total+=n
                pos+=n
                bar.update(n)
                if pos>=CHUNK or total==TARGET:
                    a,b,c=paths(i)
                    df=pd.DataFrame(docs)
                    with a.open('wb') as f: np.save(f,buf[:pos])
                    df.to_csv(b,index=False)
                    save(c,dict(tokens=pos,scanned=scanned,rejected=dict(rejected),a=sha(a),b=sha(b)))
                    frames.append(df)
                    i+=1
                    bar.set_postfix(parts=i,scanned=scanned)
                    docs=[]
                    pos=0
                if total==TARGET: break
    check(total==TARGET,'Kaynak hedefe ulaşmadan bitti')
    table=pd.concat(frames+[valid],ignore_index=True)
    check(table['hash'].is_unique and table.loc[table.url!='','url'].is_unique,'Tekrarlı hash veya URL')
    check(table.used_tokens.sum()==TARGET+100000,'Token toplamı')
    print('Parçalar birleştiriliyor',flush=True)
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'train.npy'
        arr=np.lib.format.open_memmap(p,mode='w+',dtype=np.int32,shape=(TARGET,))
        k=0
        for j in range(i):
            a,b,c=paths(j)
            check(sha(a)==read(c)['a'],str(a))
            x=np.load(a)
            check(len(x)==frames[j].used_tokens.sum() and x.min()>=0 and x.max()<248320,'Token kontrolü')
            arr[k:k+len(x)]=x
            k+=len(x)
        check(k==TARGET,'Boyut')
        arr.flush()
        del arr
        copy(p,out/'train.npy')
    copy(val,out/'validation.npy')
    table.to_csv(out/'documents.csv',index=False)
    meta.update(train_tokens=total,train_documents=len(table)-len(valid),train_sha256=sha(out/'train.npy'),
                documents_sha256=sha(out/'documents.csv'),scanned_documents=scanned,rejected=dict(rejected),
                data_config=conf,block_size=1024)
    save(done,meta)
    print('S08 COMPLETED',out)
    print(table.groupby('Split').agg(documents=('hash','size'),tokens=('used_tokens','sum'),score=('score','mean')))
    print('Train SHA256',meta['train_sha256'])
    print('Valid SHA256',meta['validation_sha256'])

if __name__=='__main__':
    main()
