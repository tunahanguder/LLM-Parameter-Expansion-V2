# ============================================================
# S11 - General Instruction Recovery
# M04 - 250M CPT
# ============================================================

import os
import sys
import json
import shutil
import hashlib
import argparse
import subprocess
import time

from pathlib import Path
from datetime import datetime

import pandas as pd
import torch


# ============================================================
# 01 - Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL = "M04"
TOKENS_M = 250
BATCH_SIZE = 16

STAGE = "gsm8k_cpt_lora"

SOURCE = (
    ROOT / "checkpoints" / MODEL /
    "cpt_300m" / "weights_250M.pt"
)

RESULTS = ROOT / "results/S11_Recovery/250M"

CHECKPOINTS = (
    ROOT / "checkpoints/M04/S11_Recovery/250M"
)

WORK_ROOT = Path("/content/S11_Recovery_250M")

DOLLY = ROOT / "data/dolly"
GSM8K = ROOT / "data/gsm8k"

PHASE_C = "C_Dolly"
PHASE_D = "D_Dolly_GSM8K"

RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)
WORK_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 02 - Utilities
# ============================================================

def log(message):

    text = (
        f"[{datetime.now():%d.%m.%Y %H:%M:%S}] "
        f"{message}"
    )

    print(text, flush=True)

    with (RESULTS / "queue.log").open(
        "a", encoding="utf-8"
    ) as f:
        f.write(text + "\n")


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(4 * 1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, obj):

    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_suffix(".json.tmp")

    temp.write_text(
        json.dumps(
            obj,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temp.replace(path)


def make_link(target, destination):

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if destination.is_symlink():

        if destination.resolve() == target.resolve():
            return

        raise RuntimeError(
            f"Unexpected symlink: {destination}"
        )

    if destination.exists():

        raise RuntimeError(
            f"Destination already exists: {destination}"
        )

    destination.symlink_to(
        target,
        target_is_directory=target.is_dir()
    )


# ============================================================
# 03 - Dataset validation
# ============================================================

def validate_dataset(directory):

    manifest = read_json(
        directory / "manifest.json"
    )

    seen = set()

    for split, expected_count in [
        ("train", 5000),
        ("validation", 400)
    ]:

        path = directory / f"{split}.jsonl"

        assert path.exists(), path

        actual_hash = sha256(path)

        assert (
            actual_hash == manifest["hashes"][split]
        ), f"Hash mismatch: {path}"

        count = 0
        tokens = 0
        supervised = 0

        with path.open(encoding="utf-8") as f:

            for line in f:

                if not line.strip():
                    continue

                row = json.loads(line)

                ids = row["input_ids"]
                labels = row["labels"]

                qid = row["question_id"]

                assert qid not in seen, qid
                seen.add(qid)

                assert "dataset" in row
                assert len(ids) == len(labels)
                assert 1 < len(ids) <= 1024
                assert labels[0] == -100

                assert all(
                    a == b or b == -100
                    for a, b in zip(ids, labels)
                )

                active = sum(
                    token != -100
                    for token in labels
                )

                assert active > 0

                count += 1
                tokens += len(ids)
                supervised += active

        assert count == expected_count

        assert tokens == manifest[split]["tokens"]

        assert (
            supervised ==
            manifest[split]["supervised"]
        )

        log(
            f"{directory.name} {split} | "
            f"Samples={count:,} | "
            f"Tokens={tokens:,} | "
            f"Supervised={supervised:,}"
        )

    return manifest


# ============================================================
# 04 - Preflight
# ============================================================

def preflight():

    log("=" * 65)
    log("S11 - PREFLIGHT")
    log("=" * 65)

    import peft
    import bitsandbytes
    import math_verify

    from experiments import GSM8K as gsm
    from experiments import S05_SFT
    from experiments import S05_LoRA
    from experiments import S06_Evaluation

    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()

    log(f"GPU: {torch.cuda.get_device_name(0)}")
    log(f"PyTorch: {torch.__version__}")
    log(f"CUDA: {torch.version.cuda}")
    log(f"PEFT: {peft.__version__}")

    try:
        from fla.ops.gated_delta_rule import (
            chunk_gated_delta_rule
        )
        log("[OK] Flash Linear Attention")
    except Exception as e:
        log(f"[WARNING] FLA: {e}")

    try:
        from causal_conv1d import causal_conv1d_fn
        log("[OK] Causal Conv1D")
    except Exception as e:
        log(f"[WARNING] Causal Conv1D: {e}")

    assert SOURCE.exists(), SOURCE

    log(f"Checkpoint: {SOURCE}")

    log(
        f"Checkpoint size: "
        f"{SOURCE.stat().st_size / 1024**3:.3f} GiB"
    )

    checkpoint_hash = sha256(SOURCE)

    checkpoint = torch.load(
        SOURCE,
        map_location="cpu",
        weights_only=True
    )

    assert "model" in checkpoint
    assert "signature" in checkpoint

    signature = checkpoint["signature"]

    assert signature["model"] == MODEL
    assert signature["target"] == 300_000_000

    tokens = int(checkpoint["tokens"])
    step = int(checkpoint["step"])

    assert 250_000_000 <= tokens < 250_008_192

    log(f"CPT step: {step:,}")
    log(f"CPT tokens: {tokens:,}")
    log(f"CPT SHA256: {checkpoint_hash}")

    del checkpoint

    import gc
    gc.collect()

    log("Validating Dolly...")

    dolly_manifest = validate_dataset(DOLLY)

    log("Validating GSM8K...")

    gsm_manifest = validate_dataset(GSM8K)

    gsm.manifest()

    test_path = GSM8K / "test.jsonl"

    assert test_path.exists()

    assert (
        sha256(test_path) ==
        gsm_manifest["hashes"]["test"]
    )

    with test_path.open(encoding="utf-8") as f:

        test_ids = [
            json.loads(line)["question_id"]
            for line in f
            if line.strip()
        ]

    assert len(test_ids) == 1319
    assert len(set(test_ids)) == 1319

    log("[OK] GSM8K test samples: 1319")

    log("PREFLIGHT PASSED")

    return {
        "checkpoint_hash": checkpoint_hash,
        "tokens": tokens,
        "step": step,
        "dolly": dolly_manifest,
        "gsm8k": gsm_manifest,
        "test_ids": test_ids
    }


# ============================================================
# 05 - Isolated workspace
# ============================================================

def prepare_workspace(phase, info):

    log(f"Preparing workspace: {phase}")

    work = WORK_ROOT / phase

    if work.exists():

        marker = work / ".s11_workspace"

        if work.is_symlink() or not marker.exists():
            raise RuntimeError(
                f"Unknown workspace: {work}"
            )

        shutil.rmtree(work)

    work.mkdir(parents=True)

    (work / ".s11_workspace").touch()

    for directory in [
        "configs",
        "src",
        "experiments"
    ]:

        shutil.copytree(
            ROOT / directory,
            work / directory,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc"
            )
        )

    result_dir = RESULTS / phase
    adapter_dir = CHECKPOINTS / phase

    result_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    # Training data

    if phase == PHASE_C:

        source_data = DOLLY
        manifest = dict(info["dolly"])

    else:

        source_data = GSM8K
        manifest = dict(info["gsm8k"])

    data_dir = work / "data/gsm8k"

    data_dir.mkdir(parents=True)

    for split in ["train", "validation"]:

        shutil.copy2(
            source_data / f"{split}.jsonl",
            data_dir / f"{split}.jsonl"
        )

    # Same GSM8K test set for both phases

    shutil.copy2(
        GSM8K / "test.jsonl",
        data_dir / "test.jsonl"
    )

    manifest["hashes"] = dict(
        manifest["hashes"]
    )

    manifest["hashes"]["test"] = (
        info["gsm8k"]["hashes"]["test"]
    )

    if "test" in info["gsm8k"]:
        manifest["test"] = info["gsm8k"]["test"]

    save_json(
        data_dir / "manifest.json",
        manifest
    )

    # CPT checkpoint

    cpt_dir = work / "checkpoints/M04/cpt"

    cpt_dir.mkdir(parents=True)

    make_link(
        SOURCE,
        cpt_dir / "latest.pt"
    )

    save_json(
        cpt_dir / "completed.json",
        {
            "model": MODEL,
            "step": info["step"],
            "tokens": info["tokens"],
            "source": str(SOURCE),
            "sha256": info["checkpoint_hash"],
            "milestone": True
        }
    )

    # Persistent adapter directory

    make_link(
        adapter_dir,
        work / "checkpoints/M04" / STAGE
    )

    # Persistent evaluation and training results

    make_link(
        result_dir,
        work / "results/gsm8k"
    )

    log(f"Workspace ready: {work}")

    return work


# ============================================================
# 06 - Dolly adapter initialization
# ============================================================

ADAPTER_HOOK = """
import os
import torch
import peft

from safetensors.torch import load_file
from experiments import GSM8K as gsm_runner

initialization_calls = []

original_run_variant = gsm_runner.run_variant


def restore_dolly(model):

    path = os.environ["S11_DOLLY_ADAPTER"]

    print("=" * 65, flush=True)
    print("RESTORING TRAINED DOLLY ADAPTER", flush=True)
    print(path, flush=True)

    saved = load_file(path, device="cpu")

    current = peft.get_peft_model_state_dict(
        model,
        save_embedding_layers=False
    )

    assert saved.keys() == current.keys()

    for key in saved:
        assert saved[key].shape == current[key].shape

    peft.set_peft_model_state_dict(
        model,
        saved,
        adapter_name="default"
    )

    restored = peft.get_peft_model_state_dict(
        model,
        save_embedding_layers=False
    )

    for key in saved:

        if not torch.equal(
            saved[key],
            restored[key].detach().cpu()
        ):
            raise RuntimeError(
                f"Adapter weight mismatch: {key}"
            )

    assert any(
        "lora_B" in key and value.any().item()
        for key, value in saved.items()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert trainable == 13870080

    initialization_calls.append(True)

    print("Restored tensors:", len(saved), flush=True)
    print("Trainable:", trainable, flush=True)
    print("DOLLY ADAPTER RESTORATION PASSED", flush=True)

    return model


def patched_run_variant(module, changes, argv, settings):

    if module != "S05_LoRA":

        return original_run_variant(
            module, changes, argv, settings
        )

    wrapper = (
        "def build_lora_model(model_id, source):\\n"
        "    model, table, trainable = "
        "_original_build_lora_model(model_id, source)\\n"
        "    model = restore_dolly(model)\\n"
        "    return model, table, trainable\\n\\n"
        "def main():"
    )

    changes = list(changes) + [
        (
            "def build_lora_model(model_id, source):",
            "def _original_build_lora_model(model_id, source):"
        ),
        (
            "def main():",
            wrapper
        )
    ]

    settings = dict(settings)
    settings["restore_dolly"] = restore_dolly

    return original_run_variant(
        module,
        changes,
        argv,
        settings
    )


gsm_runner.run_variant = patched_run_variant
"""


# ============================================================
# 07 - Process runner
# ============================================================

def run_process(work, phase, task, command, env):

    logfile = RESULTS / phase / f"{task}.log"

    start = time.time()

    log(f"START | {phase} | {task}")

    with logfile.open(
        "a",
        encoding="utf-8"
    ) as f:

        with subprocess.Popen(
            command,
            cwd=work,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        ) as process:

            try:

                for line in process.stdout:

                    print(
                        line,
                        end="",
                        flush=True
                    )

                    f.write(line)
                    f.flush()

                code = process.wait()

            except KeyboardInterrupt:

                process.terminate()
                process.wait()
                raise

    elapsed = (time.time() - start) / 3600

    if code != 0:

        log(f"FAILED | {phase} | {task}")

        raise RuntimeError(
            f"{phase} {task} failed. "
            f"See {logfile}"
        )

    log(
        f"DONE | {phase} | {task} | "
        f"{elapsed:.3f} hours"
    )


# ============================================================
# 08 - Training
# ============================================================

def train(work, phase, env):

    adapter_dir = CHECKPOINTS / phase

    completed = adapter_dir / "completed.json"

    weights = (
        adapter_dir /
        "final/adapter_model.safetensors"
    )

    if completed.exists() and weights.exists():

        log(f"Training already completed: {phase}")
        return

    if completed.exists() and not weights.exists():
        raise RuntimeError(
            "Completed marker exists but adapter is missing."
        )

    code = ""

    if phase == PHASE_D:

        previous_adapter = (
            CHECKPOINTS /
            PHASE_C /
            "final/adapter_model.safetensors"
        )

        assert previous_adapter.exists()

        env["S11_DOLLY_ADAPTER"] = str(
            previous_adapter
        )

        code += ADAPTER_HOOK

    code += """

from experiments import GSM8K as runner

runner.train(
    "M04",
    "gsm8k_cpt_lora"
)
"""

    if phase == PHASE_D:

        code += """

assert len(initialization_calls) == 1, (
    "Dolly adapter initialization was not confirmed"
)
"""

    run_process(
        work=work,
        phase=phase,
        task="train",
        command=[
            sys.executable,
            "-u",
            "-c",
            code
        ],
        env=env
    )

    assert completed.exists()
    assert weights.exists()

    log(f"Adapter saved: {weights}")


# ============================================================
# 09 - Evaluation
# ============================================================

def evaluate(work, phase, env, info):

    prediction_path = (
        RESULTS / phase /
        "evaluation" /
        "S06_M04_gsm8k_cpt_lora_greedy_full.jsonl"
    )

    metrics_path = (
        RESULTS / phase / "metrics.json"
    )

    if not metrics_path.exists():

        run_process(
            work=work,
            phase=phase,
            task="evaluation",
            command=[
                sys.executable,
                "-u",
                "-m",
                "experiments.GSM8K",
                "eval",
                "--model", MODEL,
                "--stage", STAGE,
                "--batch-size", str(BATCH_SIZE)
            ],
            env=env
        )

    assert prediction_path.exists()

    with prediction_path.open(
        encoding="utf-8"
    ) as f:

        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    assert len(records) == 1319

    assert {
        r["question_id"]
        for r in records
    } == set(info["test_ids"])

    assert all(
        r["model"] == MODEL
        and r["stage"] == STAGE
        and not r["thinking"]
        and r["decoding"].lower() == "greedy"
        and r["generated_tokens"] <= 1024
        for r in records
    )

    df = pd.DataFrame(records)

    metrics = {
        "Experiment": phase,
        "Model": MODEL,
        "CPT_M": TOKENS_M,
        "Samples": len(df),
        "Correct": int(df["correct"].sum()),
        "Incorrect": int(
            len(df) - df["correct"].sum()
        ),
        "Accuracy_Percent": float(
            100 * df["correct"].mean()
        ),
        "Answer_Extraction_Percent": float(
            100 * df["answer_extracted"].mean()
        ),
        "Truncation_Percent": float(
            100 * df["truncated"].mean()
        ),
        "Mean_Generated_Tokens": float(
            df["generated_tokens"].mean()
        ),
        "Median_Generated_Tokens": float(
            df["generated_tokens"].median()
        ),
        "Total_Generated_Tokens": int(
            df["generated_tokens"].sum()
        )
    }

    save_json(metrics_path, metrics)

    print("\n" + "=" * 65)
    print(phase)
    print("=" * 65)

    print(pd.Series(metrics).to_string())

    return metrics


# ============================================================
# 10 - Experiment execution
# ============================================================

def run_phase(phase, info):

    log("=" * 65)
    log(f"EXPERIMENT: {phase}")
    log("=" * 65)

    work = prepare_workspace(
        phase,
        info
    )

    env = os.environ.copy()

    env["PYTHONPATH"] = (
        str(work) +
        os.pathsep +
        env.get("PYTHONPATH", "")
    )

    env["PYTORCH_ALLOC_CONF"] = (
        "expandable_segments:True"
    )

    dataset = (
        info["dolly"]
        if phase == PHASE_C
        else info["gsm8k"]
    )

    signature = {
        "phase": phase,
        "model": MODEL,
        "checkpoint_hash": info["checkpoint_hash"],
        "train_hash": dataset["hashes"]["train"],
        "validation_hash": dataset["hashes"]["validation"],
        "test_hash": info["gsm8k"]["hashes"]["test"],
        "seed": 42
    }

    if phase == PHASE_D:

        previous = (
            CHECKPOINTS / PHASE_C /
            "final/adapter_model.safetensors"
        )

        assert previous.exists()

        signature["parent_adapter_hash"] = sha256(
            previous
        )

    signature_path = (
        RESULTS / phase / "signature.json"
    )

    if signature_path.exists():

        if read_json(signature_path) != signature:

            raise RuntimeError(
                "Experiment signature mismatch."
            )

    else:

        if any((CHECKPOINTS / phase).iterdir()):
            raise RuntimeError(
                "Existing adapter without S11 signature."
            )

        save_json(
            signature_path,
            signature
        )

    train(
        work,
        phase,
        env
    )

    completed = read_json(
        CHECKPOINTS / phase / "completed.json"
    )

    for split in ["train", "validation"]:

        assert (
            completed["data_hashes"][split]
            == dataset["hashes"][split]
        )

    return evaluate(
        work,
        phase,
        env,
        info
    )


# ============================================================
# 11 - Comparison
# ============================================================

def comparison():

    rows = []

    # Previously measured S10 results

    rows.append({
        "Experiment": "A_CPT",
        "Model": MODEL,
        "CPT_M": 250,
        "Samples": 1319,
        "Correct": 149,
        "Incorrect": 1170,
        "Accuracy_Percent": 100 * 149 / 1319,
        "Mean_Generated_Tokens": 585.315
    })

    rows.append({
        "Experiment": "B_CPT_GSM8K",
        "Model": MODEL,
        "CPT_M": 250,
        "Samples": 1319,
        "Correct": 760,
        "Incorrect": 559,
        "Accuracy_Percent": 100 * 760 / 1319,
        "Mean_Generated_Tokens": 185.556
    })

    for phase in [PHASE_C, PHASE_D]:

        path = RESULTS / phase / "metrics.json"

        if path.exists():

            rows.append(
                read_json(path)
            )

    df = pd.DataFrame(rows)

    df["Delta_vs_CPT_pp"] = (
        df["Accuracy_Percent"]
        - 100 * 149 / 1319
    )

    df["Delta_vs_GSM8K_LoRA_pp"] = (
        df["Accuracy_Percent"]
        - 100 * 760 / 1319
    )

    df.to_csv(
        RESULTS / "S11_Comparison.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("S11 - COMPARISON")
    print("=" * 70)

    print(
        df.round(4).to_string(index=False)
    )


# ============================================================
# 12 - Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run",
        action="store_true"
    )

    args = parser.parse_args()

    info = preflight()

    if not args.run:

        log("Preflight completed.")
        log("Use --run to start experiments.")

        return

    start = time.time()

    for phase in [PHASE_C, PHASE_D]:

        run_phase(
            phase,
            info
        )

        comparison()

    elapsed = (
        time.time() - start
    ) / 3600

    log("=" * 65)
    log("ALL S11 EXPERIMENTS COMPLETED")
    log(f"Elapsed time: {elapsed:.3f} hours")
    log(f"Results: {RESULTS}")
    log("=" * 65)


if __name__ == "__main__":

    main()
