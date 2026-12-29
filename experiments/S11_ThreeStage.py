"""Colab V2 root: python -u -m experiments.S11_ThreeStage --run"""
import time
import contextlib, fcntl, argparse, hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "checkpoints/M04/cpt_300m"
STAGE = "gsm8k_cpt_lora"

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def write(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(p)

def dataset(name):
    d = ROOT / "data" / name
    m = read(d / "manifest.json")
    seen = set()
    for split, n in [("train",5000),("validation",400)]:
        p = d / (split+".jsonl")
        assert digest(p) == m["hashes"][split], p
        count = tokens = supervised = 0
        for line in p.read_text().splitlines():
            r = json.loads(line)
            k = r["question_id"]
            assert k not in seen, k
            seen.add(k)
            x,y = r["input_ids"],r["labels"]
            assert 1 < len(x) == len(y) <= 1024 and y[0] == -100
            assert all(b in (-100,a) for a,b in zip(x,y))
            s = sum(v != -100 for v in y)
            assert s and y[-1] == x[-1]
            count += 1
            tokens += len(x)
            supervised += s
        assert (count,tokens,supervised)==(n,m[split]["tokens"],m[split]["supervised"])
        print(name,split,count,tokens,supervised)
    return m

# Executed in the isolated second training process, before S05 imports PEFT.
HOOK = """
import peft, torch
from safetensors.torch import load_file
original = peft.get_peft_model
calls = []
def initialize(*args, **kwargs):
    model = original(*args, **kwargs)
    saved = load_file(os.environ["S11_PARENT"], device="cpu")
    current = peft.get_peft_model_state_dict(model, save_embedding_layers=False)
    assert saved.keys() == current.keys() and saved
    assert all(saved[k].shape == current[k].shape for k in saved)
    peft.set_peft_model_state_dict(model, saved, adapter_name="default")
    current = peft.get_peft_model_state_dict(model, save_embedding_layers=False)
    assert all(torch.equal(v.cpu(),saved[k]) for k,v in current.items())
    assert any("lora_B" in k and v.any() for k,v in saved.items())
    assert any(p.requires_grad for p in model.parameters())
    calls.append(True)
    print("[OK] Dolly adapter verified",len(saved),flush=True)
    return model
peft.get_peft_model = initialize
"""
@contextlib.contextmanager
def workspace(phase):
    w = Path("/content/S11_v3_"+phase)
    with Path(str(w)+".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if w.exists():
            if w.is_symlink() or not (w/".s11_workspace").is_file():
                raise RuntimeError(f"Unknown workspace {w}")
            shutil.rmtree(w)
        w.mkdir()
        (w/".s11_workspace").touch()
        yield w

def ready(m):
    if m != 300:
        p = BASE/f"weights_{m}M.pt"
        return p if p.is_file() else None
    p = BASE/"latest.pt"
    marker = BASE/"completed.json"
    if not marker.is_file() or not p.is_file():
        return None
    done = read(marker)
    if (done["model"], done["target"], done["tokens"]) != ("M04",300000000,300000000):
        raise ValueError("Unexpected S09 completion metadata")
    return p

def check(obj, m):
    sig = obj["signature"]
    assert sig["model"]=="M04" and sig["target"]==300000000
    if m == 300:
        done = read(BASE/"completed.json")
        row = obj["history"][-1]
        assert row["Step"] == obj["step"] == done["steps"] == sig["steps"]
        assert all(done[k]==v for k,v in sig.items())
        n = row["Cumulative_Tokens"]
        assert n==300000000
    else:
        n = obj["tokens"]
        assert m*1000000 <= n < m*1000000+8192
    assert obj["model"]
    return int(n)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--tokens-m",type=int,choices=[10,25,50,100,150,200,250,300],default=300)
    parser.add_argument("--wait",action="store_true")
    a = parser.parse_args()
    m = a.tokens_m
    tag = f"{m}M"
    OUT = ROOT/"results/S11_v3"/tag
    CK = ROOT/"checkpoints/M04/S11_v3"/tag
    import torch, peft, bitsandbytes, math_verify
    lock = Path(f"/content/S11_v3_{tag}.queue.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not __debug__: raise RuntimeError("Enable assertions")
    from experiments import GSM8K as g
    gsm = g.manifest()
    dolly = dataset("dolly")
    dataset("gsm8k")
    test = ROOT/"data/gsm8k/test.jsonl"
    ids = [json.loads(x)["question_id"] for x in test.read_text().splitlines()]
    assert len(set(ids)) == len(ids) == 1319
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    import inspect
    code = inspect.getsource(g.train)
    assert "run_variant" in code and "S05_LoRA" in code
    assert "get_peft_model(" in (ROOT/"experiments/S05_LoRA.py").read_text()
    while True:
        SOURCE = ready(m)
        if SOURCE: break
        print("Waiting for S09",tag,time.ctime(),flush=True)
        if not a.wait: return
        time.sleep(60)
    print("Checking",SOURCE)
    source_hash = digest(SOURCE)
    # S09 full checkpoints include NumPy RNG state. Only use your trusted project.
    obj = torch.load(SOURCE,map_location="cpu",weights_only=(m!=300))
    n = check(obj,m)
    meta = dict(model="M04",step=int(obj["step"]),tokens=n,
                sha256=source_hash,source=str(SOURCE), milestone=True)
    del obj
    print(meta,torch.cuda.get_device_name(0))
    if not a.run:
        print("Preflight passed. Use --run for training.")
        return
    results = {}
    parent = None
    for phase, data, m in [("A_cpt","gsm8k",gsm),("C_dolly","dolly",dolly),("D_dolly_gsm8k","gsm8k",gsm)]:
        stage = "cpt" if phase == "A_cpt" else STAGE
        output = OUT/phase
        adapter = CK/phase
        for p in (output,adapter):
            p.mkdir(parents=True,exist_ok=True)
        weights = adapter/"final/adapter_model.safetensors"
        signature = dict(cpt=source_hash, data=data, hashes=m["hashes"],
                         test=gsm["hashes"]["test"],parent=digest(parent) if parent else None,
                         scripts={s:digest(ROOT/"experiments"/s) for s in
                         ["S05_LoRA.py","S05_SFT.py","S06_Evaluation.py","GSM8K.py",Path(__file__).name]})
        stamp = output/"run.json"
        if stamp.exists():
            assert read(stamp)==signature, "S11 inputs changed"
        else:
            assert not any(adapter.iterdir()) and not any(output.iterdir())
            write(stamp,signature)
        with workspace(tag+"_"+phase) as folder:
            w = Path(folder)
            for sub in ("experiments","src","configs"):
                shutil.copytree(ROOT/sub,w/sub,ignore=shutil.ignore_patterns("__pycache__"))
            d = w/"data/gsm8k"
            d.mkdir(parents=True)
            for split in ("train","validation"):
                shutil.copy2(ROOT/"data"/data/(split+".jsonl"),d)
            shutil.copy2(test,d)
            mixed = dict(gsm)
            mixed.update(m)
            mixed["hashes"] = dict(m["hashes"],test=gsm["hashes"]["test"])
            write(d/"manifest.json",mixed)
            c = w/"checkpoints/M04/cpt"
            c.mkdir(parents=True)
            (c/"latest.pt").symlink_to(SOURCE)
            write(c/"completed.json",read(BASE/"completed.json") if tag=="300M" else meta)
            (c.parent/STAGE).symlink_to(adapter,target_is_directory=True)
            (w/"results").mkdir()
            (w/"results/gsm8k").symlink_to(output,target_is_directory=True)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(w)+os.pathsep+env.get("PYTHONPATH","")
            def run(task,cmd):
                with (output/(task+".log")).open("a") as f:
                    with subprocess.Popen([sys.executable,"-u",*cmd],cwd=w,env=env,
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
                        for line in proc.stdout:
                            print(line,end="",flush=True)
                            f.write(line)
                            f.flush()
                        if proc.wait():
                            raise RuntimeError(f"{phase} {task} failed. See {f.name}")
            print("START",phase)
            if stage != "cpt" and not (adapter/"completed.json").exists():
                if parent:
                    env["S11_PARENT"]=str(parent)
                train_code = (HOOK if parent else "") + """
from experiments import GSM8K as runner
runner.train("M04","gsm8k_cpt_lora")
""" + ("\nassert len(calls)==1" if parent else "")
                run("train",["-c",train_code])
            if stage != "cpt":
                assert weights.is_file() and (adapter/"completed.json").is_file()
                info=read(adapter/"completed.json")
                assert all(info["data_hashes"][k]==m["hashes"][k] for k in ("train","validation"))
                mark=output/"trained.json"
                now={"adapter_sha256":digest(weights)}
                if mark.exists():
                    assert read(mark)==now
                else:
                    write(mark,now)
            pred=output/"evaluation"/f"S06_M04_{stage}_greedy_full.jsonl"
            if not (output/"metrics_s11.json").exists():
                run("eval",["-m","experiments.GSM8K","eval","--model","M04","--stage",stage,"--batch-size","16"])
            rows=[json.loads(x) for x in pred.read_text().splitlines() if x.strip()]
            assert len(rows)==1319 and {r["question_id"] for r in rows}==set(ids)
            assert all(r["stage"]==stage and not r["thinking"] and r["model"]=="M04" and r["decoding"].lower()=="greedy" and r["generated_tokens"]<=1024 for r in rows)
            correct=sum(r["correct"] for r in rows)
            results[phase]=dict(correct=correct,accuracy=100*correct/1319,
                truncation=100*sum(r["truncated"] for r in rows)/1319,
                extraction=100*sum(r["answer_extracted"] for r in rows)/1319)
            write(output/"metrics_s11.json",results[phase])
            if stage != "cpt": parent=weights
            print(phase,results[phase],flush=True)
    print("GSM8K / 1319",tag)
    import pandas as pd
    table=pd.DataFrame.from_dict(results,orient="index")
    print(table)
    table.to_csv(OUT/"comparison.csv")

if __name__=="__main__":
    main()
