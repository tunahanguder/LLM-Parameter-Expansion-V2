"""Run from V2 root with python -u -m experiments.GSM8K ..."""
import argparse, hashlib, json, os, random, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/gsm8k"
R = ROOT / "results/gsm8k"
C = ROOT / "checkpoints"
M = D / "manifest.json"
STAGES = ("base", "cpt", "gsm8k_lora", "gsm8k_cpt_lora")
SOURCE_HASH = "5c596f41befec770022878c48cf767ef8551ef33f2cb8f8fd6df2e1007935d78"

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    with p.open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]

def write(p, text):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(p)

def manifest():
    meta = json.loads(M.read_text())
    for split in ("train", "validation", "test"):
        if digest(D / (split + ".jsonl")) != meta["hashes"][split]:
            raise ValueError("Hash mismatch: " + split)
    return meta

def prepare():
    if M.exists():
        print(manifest())
        return
    from experiments import S03_PrepareData as s
    from transformers import AutoTokenizer
    from datasets import load_dataset
    import numpy as np
    from tqdm.auto import tqdm
    D.mkdir(parents=True, exist_ok=True)
    if digest(s.EVALUATION_FILE) != SOURCE_HASH:
        raise ValueError("Unexpected evaluation data")
    all_test = read(s.EVALUATION_FILE)
    test = [x for x in all_test if x["dataset"] == "GSM8K"]
    seen = {s.normalize_question(x["question"]) for x in all_test}
    assert len(test) == len({x["question_id"] for x in test}) == 1319
    tok = AutoTokenizer.from_pretrained(s.MODEL_ID)
    s.test_answer_functions()
    stream = load_dataset(s.DATASET_ID, split="train", streaming=True)
    stream = stream.shuffle(seed=42, buffer_size=10000)
    pool = []
    with tqdm(total=5400, desc="Unique GSM8K") as bar:
        for n, row in enumerate(stream, 1):
            if row["problem_source"] != "gsm8k":
                continue
            q = (row["problem"] or "").strip()
            sol = (row["generated_solution"] or "").strip()
            ref = str(row["expected_answer"] or "").strip()
            key = s.normalize_question(q)
            if not key or key in seen or not ref or not sol:
                continue
            if any(x in q+sol for x in ("<think>", "</think>", "<|im_end|>", "<|im_start|>")):
                continue
            answer = s.extract_boxed(sol)
            if not answer or not s.verify_answer(answer, ref):
                continue
            user = {"role":"user", "content":s.INSTRUCTION+q}
            prompt = tok.apply_chat_template([user], tokenize=False,
                        enable_thinking=False, add_generation_prompt=True)
            prefix = tok.encode(prompt, add_special_tokens=False)
            target = tok.encode(sol, add_special_tokens=False) + [tok.eos_token_id]
            ids = prefix + target
            if len(ids) > 1024:
                continue
            seen.add(key)
            pool.append(dict(question_id=hashlib.sha256(key.encode()).hexdigest()[:20],
                dataset="gsm8k", teacher=s.TEACHER, question=q, solution=sol,
                reference_answer=ref, messages=[user,dict(role="assistant",content=sol)],
                input_ids=ids, labels=[-100]*len(prefix)+target,
                prompt_tokens=len(prefix), total_tokens=len(ids), supervised_tokens=len(target)))
            bar.update()
            if len(pool)==5400:
                break
    if len(pool)!=5400:
        raise RuntimeError(f"Only {len(pool)} eligible unique questions")
    random.Random(42).shuffle(pool)
    splits = dict(train=pool[:5000], validation=pool[5000:], test=test)
    meta = dict(hashes={}, seed=42, scanned=n, source=s.DATASET_ID, max_length=1024)
    for name, rows in splits.items():
        p = D / (name+".jsonl")
        write(p, "".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rows))
        meta["hashes"][name] = digest(p)
        meta[name] = dict(count=len(rows))
        if name!="test":
            lengths = [x["supervised_tokens"]-1 for x in rows]
            meta[name].update(tokens=sum(x["total_tokens"] for x in rows),
                supervised=sum(lengths)+len(rows), mean_solution=float(np.mean(lengths)),
                p95_solution=float(np.percentile(lengths,95)), max_solution=max(lengths),
                max_sequence=max(x["total_tokens"] for x in rows))
    write(M,json.dumps(meta,indent=2))
    print(manifest())

def run_variant(module, changes, argv, settings):
    # Adapt the V2 constants in memory only. Refuse unfamiliar source layouts.
    p = ROOT / "experiments" / (module+".py")
    src = p.read_text(encoding="utf8")
    for old, new in changes:
        if old not in src:
            raise ValueError(f"Unexpected {module} version, missing {old!r}")
        src = src.replace(old,new)
    env = dict(__name__="experiments."+module, __package__="experiments", __file__=str(p))
    exec(compile(src,str(p),"exec"),env)
    env.update(settings)
    sys.argv=[str(p)]+argv
    env["main"]()

def train(model,stage):
    from experiments import S05_SFT as s
    meta = manifest()
    s.DATA_DIR=D
    s.MAX_SEQUENCE_LENGTH=1024
    s.RESULT_DIR=R/"training"
    s.EXPECTED_HASHES={k:meta["hashes"][k] for k in ("train","validation")}
    source = "base" if stage=="gsm8k_lora" else "cpt"
    run_variant("S05_LoRA",[
        ("1254464",str(meta["train"]["supervised"])),
        ("1753300",str(meta["train"]["tokens"])),
        ('"lora_only"', '"gsm8k_lora"'), ('"cpt_lora"', '"gsm8k_cpt_lora"')],
        ["--model",model,"--source",source,"--mode","train","--resume"],{})

def evaluate(model,stage,batch):
    meta=manifest()
    if stage.startswith("gsm8k_"):
        info=json.loads((C/model/stage/"completed.json").read_text())
        for k in ("train","validation"):
            if info["data_hashes"][k]!=meta["hashes"][k]:
                raise ValueError("Adapter trained on different data")
    run_variant("S06_Evaluation",[
        ('"lora_only"', '"gsm8k_lora"'), ('"cpt_lora"', '"gsm8k_cpt_lora"'),
        ("1939","1319"), ('"script_hash": sha256_file(Path(__file__))',
         '"runner_hash": sha256_file(ROOT / "experiments/GSM8K.py"), "script_hash": sha256_file(Path(__file__))')],
        ["--model",model,"--stage",stage,"--mode","full","--batch-size",str(batch)],
        dict(DATA_FILE=D/"test.jsonl", EXPECTED_HASH=meta["hashes"]["test"],
             MAX_NEW_TOKENS=1024, ENABLE_THINKING=False, RESULT_DIR=R/"evaluation",
             TABLE_DIR=R/"tables",STAGES=list(STAGES)))

def queue(kind,models,batch):
    logs=R/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    def job(action,m,stage):
        if action in ("cpt","train") and (C/m/stage/"completed.json").exists():
            print("Already completed",m,stage)
            return True
        cmd=[sys.executable,"-u","-m","experiments."]
        if action=="cpt":
            cmd[-1]+="S04_CPT"
            cmd+=["--model",m,"--mode","train","--resume"]
        else:
            cmd[-1]+="GSM8K"
            if action == "prepare":
                cmd += ["prepare"]
            else:
                cmd += [
                    action,
                    "--model", m,
                    "--stage", stage,
                    "--batch-size", str(batch)
                ]
        path=logs/f"{action}_{m}_{stage}.log"
        print(time.ctime(),"START",action,m,stage,flush=True)
        with path.open("a") as f:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,errors="replace",env={**os.environ,"PYTORCH_ALLOC_CONF":"expandable_segments:True"})
            try:
                last=0
                for line in proc.stdout:
                    if "it/s" in line or "s/it" in line:
                        if time.monotonic()-last < 30: continue
                        last=time.monotonic()
                    if line.strip():
                        f.write(line)
                        f.flush()
                        print(line.rstrip()[:200],flush=True)
                rc=proc.wait()
            except BaseException:
                proc.terminate()
                proc.wait()
                raise
        print(time.ctime(),"DONE" if rc==0 else "FAILED",m,stage,path)
        return rc==0
    errors=[]
    if kind=="cpt-queue":
        for m in models:
            if not job("cpt",m,"cpt"): errors.append(m)
    else:
        if not job("prepare","shared","base"):
            raise RuntimeError("Data preparation failed")
        stage="gsm8k_lora" if kind=="lora-queue" else "gsm8k_cpt_lora"
        for m in models:
            if stage=="gsm8k_cpt_lora" and not (C/m/"cpt/completed.json").exists():
                errors.append(m+" CPT missing")
                continue
            if not job("train",m,stage): errors.append(m+" train")
        for m in models:
            for st in (("base",stage) if kind=="lora-queue" else ("cpt",stage)):
                if st!="base" and not (C/m/st/"completed.json").exists():
                    continue
                if not job("eval",m,st): errors.append(m+" "+st)
    if errors: raise RuntimeError("Review logs: "+str(errors))

if __name__=="__main__":
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("task",choices=["prepare","train","eval","cpt-queue","lora-queue","post-queue"])
    p.add_argument("--models",nargs="+",choices=[f"M0{i}" for i in range(5)],default=["M00","M04","M03"])
    p.add_argument("--model",choices=[f"M0{i}" for i in range(5)],default="M00")
    p.add_argument("--stage",choices=STAGES,default="gsm8k_lora")
    p.add_argument("--batch-size",type=int,default=16)
    a=p.parse_args()
    if a.task=="prepare": prepare()
    elif a.task=="train":
        if a.stage not in STAGES[2:]: p.error("Use a GSM8K LoRA stage")
        train(a.model,a.stage)
    elif a.task=="eval": evaluate(a.model,a.stage,a.batch_size)
    else: queue(a.task,a.models,a.batch_size)
