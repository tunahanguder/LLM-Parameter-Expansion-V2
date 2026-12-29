
# ============================================================
# S05 - Supervised Fine-Tuning
# LLM Parameter Expansion V2
# ============================================================

import argparse
import gc
import hashlib
import json
import math
import os
import random
import time

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import bitsandbytes as bnb

from tqdm.auto import tqdm

from transformers import (
    AutoTokenizer,
    get_cosine_schedule_with_warmup
)

from configs.model_config import MODEL_ID, SEED

from src.models.load_model import (
    load_original_model,
    check_weight_tying
)

from src.expansion.model_expansion import expand_model

from src.utils.seed import set_seed


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "sft"

CHECKPOINT_DIR = ROOT / "checkpoints"

RESULT_DIR = ROOT / "results" / "training"

MODEL_IDS = [
    "M00",
    "M01",
    "M02",
    "M03",
    "M04"
]

EXPECTED_PARAMETERS = {
    "M00": 752393024,
    "M01": 1499561504,
    "M02": 1507367744,
    "M03": 1504337728,
    "M04": 1504337728
}

EXPECTED_HASHES = {
    "train": (
        "f5a4e91b26e56ac2c283d72c2e960c5f"
        "6d95d2b7b1932f7a0b47aac7966a3b39"
    ),
    "validation": (
        "f1715ed38a6e7de0c238e5073dfa3398"
        "2a06cdec87aa9571496f34cf7bbddabc"
    )
}

DEVICE = "cuda"

DTYPE = torch.bfloat16

LEARNING_RATE = 5e-6

WEIGHT_DECAY = 0.01

BETAS = (0.9, 0.999)

EPSILON = 1e-8

MAX_GRAD_NORM = 1.0

GRADIENT_ACCUMULATION = 16

MAX_SEQUENCE_LENGTH = 4096

WARMUP_RATIO = 0.05

VALIDATION_INTERVAL = 50

SAVE_INTERVAL = 50

PILOT_STEPS = 5

PILOT_VALIDATION_SAMPLES = 32


# ============================================================
# 2. Utility functions
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_json(data, path):

    temporary = path.with_suffix(".json.tmp")

    with open(temporary, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    os.replace(temporary, path)


def save_history(history, path):

    temporary = path.with_suffix(".csv.tmp")

    pd.DataFrame(history).to_csv(
        temporary,
        index=False
    )

    os.replace(temporary, path)


def gib(value):

    return value / 1024**3


def check_memory():

    return {
        "Allocated_VRAM_GiB": gib(
            torch.cuda.memory_allocated()
        ),
        "Peak_VRAM_GiB": gib(
            torch.cuda.max_memory_allocated()
        ),
        "Reserved_VRAM_GiB": gib(
            torch.cuda.max_memory_reserved()
        )
    }


# ============================================================
# 3. Dataset loading and validation
# ============================================================

def load_data(split):

    path = DATA_DIR / f"{split}.jsonl"

    if not path.exists():

        raise FileNotFoundError(path)

    actual_hash = sha256_file(path)

    if actual_hash != EXPECTED_HASHES[split]:

        raise ValueError(
            f"{split} dataset hash mismatch."
        )

    records = []

    with open(path, encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            row = json.loads(line)

            ids = row["input_ids"]

            labels = row["labels"]

            assert len(ids) == len(labels)

            assert 1 < len(ids) <= MAX_SEQUENCE_LENGTH

            assert labels[0] == -100

            supervised = sum(
                token != -100
                for token in labels[1:]
            )

            assert supervised > 0

            assert all(
                label == -100 or label == token
                for token, label in zip(ids, labels)
            )

            records.append({
                "question_id": row["question_id"],
                "dataset": row["dataset"],
                "input_ids": ids,
                "labels": labels,
                "tokens": len(ids),
                "supervised": supervised
            })

    print(
        f"{split:12s} | "
        f"Samples: {len(records):,} | "
        f"Tokens: {sum(r['tokens'] for r in records):,} | "
        f"Supervised: "
        f"{sum(r['supervised'] for r in records):,}"
    )

    return records


# ============================================================
# 4. Model initialization
# ============================================================

def build_model(model_id, source, restore=False):

    print("\nLoading original model...")

    model = load_original_model(
        dtype=torch.float32,
        device="cpu"
    )

    if model_id != "M00":

        print("\nExpanding model...")

        model, _ = expand_model(
            model,
            model_id
        )

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    assert total == EXPECTED_PARAMETERS[model_id]

    # CPT ağırlıklarını yükle

    if source == "cpt" and not restore:

        cpt_dir = (
            CHECKPOINT_DIR
            / model_id
            / "cpt"
        )

        cpt_path = cpt_dir / "latest.pt"

        completed = cpt_dir / "completed.json"

        if not completed.exists():

            raise RuntimeError(
                f"CPT has not completed: {model_id}"
            )

        if not cpt_path.exists():

            raise FileNotFoundError(cpt_path)

        print("\nLoading CPT checkpoint...")

        checkpoint = torch.load(
            cpt_path,
            map_location="cpu",
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model"],
            strict=True
        )

        print(
            "CPT checkpoint step:",
            checkpoint.get("step")
        )

        del checkpoint

        gc.collect()

    model.requires_grad_(True)

    model.config.use_cache = False

    if hasattr(
        model,
        "activation_checkpointing_enable"
    ):

        model.activation_checkpointing_enable()

    else:

        model.gradient_checkpointing_enable()

    model = model.to(
        device=DEVICE,
        dtype=DTYPE
    )

    model.train()

    tying = check_weight_tying(model)

    assert tying["Same_Parameter"]

    assert tying["Same_Memory"]

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert trainable == total

    print("\nMODEL INFORMATION")

    print("Model:", model_id)

    print("Source:", source)

    print("Parameters:", f"{total:,}")

    print("Trainable:", f"{trainable:,}")

    print("Weight tying:", tying["Same_Parameter"])

    print("Dtype:", next(model.parameters()).dtype)

    print(
        "Model VRAM:",
        round(
            gib(torch.cuda.memory_allocated()),
            3
        ),
        "GiB"
    )

    return model


# ============================================================
# 5. Forward pass
# ============================================================

def forward_loss(model, row):

    input_ids = torch.tensor(
        row["input_ids"],
        dtype=torch.long,
        device=DEVICE
    ).unsqueeze(0)

    labels = torch.tensor(
        row["labels"],
        dtype=torch.long,
        device=DEVICE
    ).unsqueeze(0)

    outputs = model(
        input_ids=input_ids,
        labels=labels,
        use_cache=False
    )

    return outputs.loss.float()


# ============================================================
# 6. Validation
# ============================================================

@torch.no_grad()
def validate(model, records):

    model.eval()

    loss_sum = 0.0

    supervised_sum = 0

    for row in tqdm(
        records,
        desc="Validation",
        leave=False
    ):

        loss = forward_loss(model, row)

        value = loss.item()

        if not math.isfinite(value):

            raise FloatingPointError(
                "Non-finite validation loss."
            )

        loss_sum += value * row["supervised"]

        supervised_sum += row["supervised"]

        del loss

    model.train()

    mean_loss = loss_sum / supervised_sum

    return {
        "Validation_Loss": mean_loss,
        "Perplexity": math.exp(mean_loss)
    }


# ============================================================
# 7. Parameter update analysis
# ============================================================

@torch.no_grad()
def sample_parameters(model):

    samples = {}

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        values = parameter.detach().reshape(-1)

        stride = max(
            values.numel() // 1024,
            1
        )

        samples[name] = (
            values[::stride][:1024]
            .float()
            .cpu()
            .clone()
        )

    return samples


@torch.no_grad()
def calculate_updates(model, initial):

    current = sample_parameters(model)

    total = 0

    changed = 0

    delta_squared = 0.0

    initial_squared = 0.0

    for name, before in initial.items():

        after = current[name]

        total += before.numel()

        changed += (
            before != after
        ).sum().item()

        delta_squared += (
            (after - before).double().square().sum().item()
        )

        initial_squared += (
            before.double().square().sum().item()
        )

    return {
        "Sampled_Changed_Percent":
            100 * changed / total,

        "Sampled_Relative_Update":
            math.sqrt(delta_squared)
            / max(math.sqrt(initial_squared), 1e-12)
    }


# ============================================================
# 8. Optimizer step
# ============================================================

def training_step(model, optimizer, scheduler, batch):

    model.train()

    optimizer.zero_grad(set_to_none=True)

    total_tokens = sum(
        row["tokens"]
        for row in batch
    )

    total_supervised = sum(
        row["supervised"]
        for row in batch
    )

    weighted_loss = 0.0

    learning_rate = optimizer.param_groups[0]["lr"]

    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()

    start = time.perf_counter()

    for row in batch:

        loss = forward_loss(model, row)

        value = loss.detach().item()

        if not math.isfinite(value):

            raise FloatingPointError(
                f"Non-finite loss: {row['question_id']}"
            )

        weight = (
            row["supervised"]
            / total_supervised
        )

        scaled_loss = loss * weight

        scaled_loss.backward()

        weighted_loss += value * weight

        del loss, scaled_loss

    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=MAX_GRAD_NORM,
        error_if_nonfinite=True
    )

    optimizer.step()

    scheduler.step()

    optimizer.zero_grad(set_to_none=True)

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    return {
        "Train_Loss": weighted_loss,
        "Gradient_Norm": gradient_norm.item(),
        "Learning_Rate": learning_rate,
        "Samples": len(batch),
        "Tokens": total_tokens,
        "Supervised_Tokens": total_supervised,
        "Longest_Sequence": max(
            row["tokens"] for row in batch
        ),
        "Time_Seconds": elapsed,
        "Tokens_Per_Second": total_tokens / elapsed,
        **check_memory()
    }


# ============================================================
# 9. Checkpoint management
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    step,
    history,
    signature
):

    temporary = path.with_suffix(".pt.tmp")

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "history": history,
        "signature": signature,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state()
    }

    print(f"\nSaving checkpoint at step {step}...")

    torch.save(
        checkpoint,
        temporary
    )

    os.replace(
        temporary,
        path
    )

    print("Checkpoint saved.")


def restore_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    signature
):

    print("\nRestoring checkpoint...")

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    if checkpoint["signature"] != signature:

        raise ValueError(
            "Checkpoint configuration mismatch."
        )

    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler"]
    )

    torch.set_rng_state(
        checkpoint["torch_rng"]
    )

    torch.cuda.set_rng_state(
        checkpoint["cuda_rng"]
    )

    random.setstate(
        checkpoint["python_rng"]
    )

    np.random.set_state(
        checkpoint["numpy_rng"]
    )

    step = checkpoint["step"]

    history = checkpoint["history"]

    del checkpoint

    gc.collect()

    print("Resuming from step:", step)

    return step, history


# ============================================================
# 10. Main training
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=MODEL_IDS
    )

    parser.add_argument(
        "--source",
        required=True,
        choices=["base", "cpt"]
    )

    parser.add_argument(
        "--mode",
        choices=["pilot", "train"],
        default="pilot"
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    model_id = args.model

    source = args.source

    pilot = args.mode == "pilot"

    stage = (
        "sft_only"
        if source == "base"
        else "cpt_sft"
    )

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA is required.")

    if not torch.cuda.is_bf16_supported():

        raise RuntimeError("BF16 is required.")

    set_seed(SEED)

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_dir = (
        CHECKPOINT_DIR
        / model_id
        / stage
    )

    checkpoint_path = output_dir / "latest.pt"

    completed_path = output_dir / "completed.json"

    result_path = (
        RESULT_DIR
        / f"{model_id}_{stage}_{args.mode}.csv"
    )

    if not pilot:

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        if completed_path.exists():

            raise RuntimeError(
                f"Training already completed: {output_dir}"
            )

        if checkpoint_path.exists() and not args.resume:

            raise RuntimeError(
                "Checkpoint exists. Use --resume."
            )

    print("=" * 70)

    print("S05 - SUPERVISED FINE-TUNING")

    print("=" * 70)

    print("Model:", model_id)

    print("Source:", source)

    print("Stage:", stage)

    print("Mode:", args.mode)

    print("GPU:", torch.cuda.get_device_name(0))

    print("Learning rate:", LEARNING_RATE)

    print("Gradient accumulation:", GRADIENT_ACCUMULATION)

    print("\nDATASET INFORMATION")

    train_data = load_data("train")

    validation_data = load_data("validation")

    assert len(train_data) == 5000

    assert len(validation_data) == 400

    assert sum(
        row["supervised"]
        for row in train_data
    ) == 1254464

    train_ids = {
        row["question_id"]
        for row in train_data
    }

    validation_ids = {
        row["question_id"]
        for row in validation_data
    }

    assert not train_ids.intersection(validation_ids)

    # Tüm modellerde aynı eğitim sırası

    random.Random(SEED).shuffle(train_data)

    batches = [
        train_data[i:i + GRADIENT_ACCUMULATION]
        for i in range(
            0,
            len(train_data),
            GRADIENT_ACCUMULATION
        )
    ]

    total_steps = len(batches)

    warmup_steps = math.ceil(
        total_steps * WARMUP_RATIO
    )

    selected_steps = (
        PILOT_STEPS
        if pilot
        else total_steps
    )

    if pilot:

        validation_data = random.Random(SEED).sample(
            validation_data,
            PILOT_VALIDATION_SAMPLES
        )

        # En uzun örnek pilotun son batch'inde
        # gradient accumulation altında test edilir.

        longest = max(
            train_data,
            key=lambda row: row["tokens"]
        )

        batches[PILOT_STEPS - 1] = (
            batches[PILOT_STEPS - 1][:-1]
            + [longest]
        )

    print("\nFull training steps:", total_steps)

    print("Selected steps:", selected_steps)

    print("Warmup steps:", warmup_steps)

    print("Validation samples:", len(validation_data))

    print(
        "Longest training sequence:",
        max(row["tokens"] for row in train_data)
    )

    signature = {
        "model": model_id,
        "source": source,
        "seed": SEED,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_accumulation": GRADIENT_ACCUMULATION,
        "max_length": MAX_SEQUENCE_LENGTH,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "dtype": str(DTYPE),
        "data_hashes": EXPECTED_HASHES
    }

    restoring = (
        not pilot
        and args.resume
        and checkpoint_path.exists()
    )

    model = build_model(
        model_id,
        source,
        restore=restoring
    )

    # Optimizer

    optimizer = bnb.optim.AdamW8bit(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=BETAS,
        eps=EPSILON,
        weight_decay=WEIGHT_DECAY
    )

    # Scheduler

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # İlk adımda sıfır LR kullanılmasını önle

    if not restoring:

        for group in optimizer.param_groups:

            group["lr"] = (
                LEARNING_RATE / warmup_steps
            )

    history = []

    start_step = 0

    if restoring:

        start_step, history = restore_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            scheduler,
            signature
        )

    else:

        print("\nInitial validation...")

        metrics = validate(
            model,
            validation_data
        )

        history.append({
            "Model": model_id,
            "Stage": stage,
            "Step": 0,
            "Cumulative_Tokens": 0,
            "Cumulative_Supervised_Tokens": 0,
            **metrics
        })

        print(
            "Initial validation loss:",
            metrics["Validation_Loss"]
        )

        print(
            "Initial perplexity:",
            metrics["Perplexity"]
        )

        save_history(history, result_path)

    initial_parameters = (
        sample_parameters(model)
        if pilot
        else None
    )

    cumulative_tokens = history[-1][
        "Cumulative_Tokens"
    ]

    cumulative_supervised = history[-1][
        "Cumulative_Supervised_Tokens"
    ]

    progress = tqdm(
        range(start_step, selected_steps),
        total=selected_steps,
        initial=start_step,
        desc=f"SFT {model_id} {stage}"
    )

    for index in progress:

        step = index + 1

        batch = batches[index]

        metrics = training_step(
            model,
            optimizer,
            scheduler,
            batch
        )

        cumulative_tokens += metrics["Tokens"]

        cumulative_supervised += metrics[
            "Supervised_Tokens"
        ]

        row = {
            "Model": model_id,
            "Stage": stage,
            "Step": step,
            "Cumulative_Tokens": cumulative_tokens,
            "Cumulative_Supervised_Tokens":
                cumulative_supervised,
            **metrics
        }

        if pilot:

            row.update(
                calculate_updates(
                    model,
                    initial_parameters
                )
            )

        should_validate = (
            step == selected_steps
            or (
                not pilot
                and step % VALIDATION_INTERVAL == 0
            )
        )

        if should_validate:

            validation_metrics = validate(
                model,
                validation_data
            )

            row.update(validation_metrics)

            tqdm.write(
                f"Step {step} | "
                f"Validation loss: "
                f"{row['Validation_Loss']:.6f}"
            )

        history.append(row)

        progress.set_postfix({
            "loss": round(metrics["Train_Loss"], 4),
            "grad": round(metrics["Gradient_Norm"], 2),
            "VRAM": round(metrics["Peak_VRAM_GiB"], 2),
            "tok/s": round(metrics["Tokens_Per_Second"])
        })

        if (
            pilot
            or step % 10 == 0
            or step == selected_steps
        ):

            save_history(history, result_path)

        if not pilot and (
            step % SAVE_INTERVAL == 0
            or step == total_steps
        ):

            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                scheduler,
                step,
                history,
                signature
            )

    save_history(history, result_path)

    df = pd.DataFrame(history)

    total_seconds = df["Time_Seconds"].sum()

    throughput = cumulative_tokens / total_seconds

    print("\n" + "=" * 70)

    print("SFT RESULTS")

    print("=" * 70)

    print("Model:", model_id)

    print("Stage:", stage)

    print("Mode:", args.mode)

    print("Steps:", selected_steps)

    print("Tokens:", f"{cumulative_tokens:,}")

    print(
        "Supervised tokens:",
        f"{cumulative_supervised:,}"
    )

    print(
        "Throughput:",
        round(throughput, 2)
    )

    print(
        "Max training VRAM:",
        round(df["Peak_VRAM_GiB"].max(), 3),
        "GiB"
    )

    print(
        "Estimated full training hours:",
        round(
            1753300 / throughput / 3600,
            3
        )
    )

    print(
        "Initial validation loss:",
        history[0]["Validation_Loss"]
    )

    print(
        "Final validation loss:",
        history[-1]["Validation_Loss"]
    )

    print(
        "Validation loss decrease:",
        history[0]["Validation_Loss"]
        - history[-1]["Validation_Loss"]
    )

    if pilot:

        print("\nPILOT DETAILS")

        print(
            df.round(8).to_string(
                index=False
            )
        )

        print("\nPILOT COMPLETED")

        return

    # Full training integrity

    assert cumulative_tokens == 1753300

    assert cumulative_supervised == 1254464

    # Final model

    print("\nSaving final model...")

    final_dir = output_dir / "final"

    final_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model.config.use_cache = True

    model.save_pretrained(
        final_dir,
        max_shard_size="3GB",
        safe_serialization=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    tokenizer.save_pretrained(final_dir)

    summary = {
        **signature,
        "stage": stage,
        "completed_steps": total_steps,
        "training_tokens": cumulative_tokens,
        "supervised_tokens": cumulative_supervised,
        "initial_validation_loss":
            history[0]["Validation_Loss"],
        "final_validation_loss":
            history[-1]["Validation_Loss"],
        "peak_training_vram_gib":
            float(df["Peak_VRAM_GiB"].max()),
        "training_seconds": float(total_seconds),
        "tokens_per_second": float(throughput)
    }

    save_json(
        summary,
        completed_path
    )

    print("\nFinal model:", final_dir)

    print("Training history:", result_path)

    print("\nSFT TRAINING COMPLETED")


if __name__ == "__main__":

    main()
