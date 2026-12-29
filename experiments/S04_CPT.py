
# ============================================================
# S04 - Continued Pre-training
# ============================================================

import argparse
import hashlib
import json
import math
import random
import time

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import bitsandbytes as bnb

from torch.optim.lr_scheduler import LambdaLR
from tqdm.auto import tqdm

from configs.experiment_config import (
    EXPECTED_PARAMETERS
)

from src.models.load_model import (
    load_original_model,
    check_weight_tying
)

from src.expansion.model_expansion import expand_model

from src.utils.seed import set_seed


# ============================================================
# 01 - Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "cpt"

CHECKPOINT_DIR = ROOT / "checkpoints"

RESULT_DIR = ROOT / "results" / "training"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

BLOCK_SIZE = 1024

GRAD_ACCUM = 8

LEARNING_RATE = 1e-5

WEIGHT_DECAY = 0.01

MAX_GRAD_NORM = 1.0

WARMUP_RATIO = 0.05

SAVE_INTERVAL = 100

VALIDATION_INTERVAL = 100

PILOT_STEPS = 5

DTYPE = torch.bfloat16

DEVICE = "cuda"


# ============================================================
# 02 - Dataset
# ============================================================

def load_data():

    manifest = json.loads(

        (DATA_DIR / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    arrays = {}

    for split in ["train", "validation"]:

        path = DATA_DIR / f"{split}.npy"

        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        assert digest == manifest[f"{split}_sha256"]

        arrays[split] = np.load(path)

        assert len(arrays[split]) == (
            manifest[f"{split}_tokens"]
        )

        print(f"{split}: {len(arrays[split]):,} tokens")

    assert manifest["block_size"] == BLOCK_SIZE

    return arrays["train"], arrays["validation"], manifest


def create_blocks(tokens):

    return [

        tokens[i:i + BLOCK_SIZE]

        for i in range(
            0,
            len(tokens),
            BLOCK_SIZE
        )

        if len(tokens[i:i + BLOCK_SIZE]) >= 2
    ]


# ============================================================
# 03 - Model initialization
# ============================================================

def build_model(model_id):

    print("\nLoading original model...")

    model = load_original_model(

        dtype=torch.float32,

        device="cpu"
    )

    if model_id != "M00":

        model, details = expand_model(

            model,

            model_id
        )

        del details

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

    total = sum(
        p.numel() for p in model.parameters()
    )

    trainable = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad
    )

    assert total == EXPECTED_PARAMETERS[model_id]

    assert trainable == total

    tying = check_weight_tying(model)

    assert tying["Same_Parameter"]

    assert tying["Same_Memory"]

    print("\nMODEL INFORMATION")

    print("Model:", model_id)

    print("Parameters:", f"{total:,}")

    print("Trainable:", f"{trainable:,}")

    print("Weight tying:", tying["Same_Parameter"])

    print("Dtype:", next(model.parameters()).dtype)

    print(
        "Model VRAM:",
        round(torch.cuda.memory_allocated() / 1024**3, 3),
        "GiB"
    )

    return model


# ============================================================
# 04 - Learning rate scheduler
# ============================================================

def create_scheduler(optimizer, total_steps):

    warmup = max(
        1,
        round(total_steps * WARMUP_RATIO)
    )

    def lr_factor(step):

        if step < warmup:

            return (step + 1) / warmup

        progress = (

            (step - warmup)

            / max(1, total_steps - warmup)
        )

        progress = min(1.0, progress)

        return 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    return LambdaLR(
        optimizer,
        lr_factor
    )


# ============================================================
# 05 - Loss
# ============================================================

def calculate_loss(model, block):

    input_ids = torch.tensor(

        block,

        dtype=torch.long,

        device=DEVICE

    ).unsqueeze(0)

    outputs = model(

        input_ids=input_ids,

        labels=input_ids,

        use_cache=False
    )

    return outputs.loss


# ============================================================
# 06 - Validation
# ============================================================

@torch.no_grad()
def validate(model, blocks):

    model.eval()

    total_loss = 0.0

    total_tokens = 0

    for block in tqdm(

        blocks,

        desc="Validation",

        leave=False
    ):

        loss = calculate_loss(
            model,
            block
        )

        n = len(block) - 1

        total_loss += loss.item() * n

        total_tokens += n

        del loss

    model.train()

    return total_loss / total_tokens


# ============================================================
# 07 - Parameter update sampling
# ============================================================

def snapshot_parameters(model):

    snapshot = {}

    for name, p in model.named_parameters():

        if not p.requires_grad:

            continue

        stride = max(
            1,
            p.numel() // 1024
        )

        snapshot[name] = (

            p.detach()

            .reshape(-1)[::stride][:1024]

            .float()

            .cpu()

            .clone()
        )

    return snapshot


def update_statistics(model, snapshot):

    changed = 0

    total = 0

    update_sq = 0.0

    weight_sq = 0.0

    for name, p in model.named_parameters():

        if name not in snapshot:

            continue

        stride = max(
            1,
            p.numel() // 1024
        )

        after = (

            p.detach()

            .reshape(-1)[::stride][:1024]

            .float()

            .cpu()
        )

        before = snapshot[name]

        diff = after - before

        changed += (diff != 0).sum().item()

        total += diff.numel()

        update_sq += diff.square().sum().item()

        weight_sq += before.square().sum().item()

    return {

        "Sampled_Changed_Percent":
            100 * changed / max(1, total),

        "Sampled_Relative_Update":
            math.sqrt(update_sq)
            / max(math.sqrt(weight_sq), 1e-12)
    }


# ============================================================
# 08 - Training step
# ============================================================

def training_step(
    model,
    optimizer,
    scheduler,
    group
):

    model.train()

    optimizer.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()

    start = time.perf_counter()

    total_tokens = sum(
        len(block) for block in group
    )

    loss_tokens = sum(
        len(block) - 1 for block in group
    )

    total_loss = 0.0

    current_lr = optimizer.param_groups[0]["lr"]

    for block in group:

        loss = calculate_loss(
            model,
            block
        )

        if not torch.isfinite(loss):

            raise FloatingPointError(
                "Non-finite loss."
            )

        n = len(block) - 1

        scaled_loss = loss * (n / loss_tokens)

        scaled_loss.backward()

        total_loss += loss.item() * n

        del loss, scaled_loss

    grad_norm = torch.nn.utils.clip_grad_norm_(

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

        "Train_Loss": total_loss / loss_tokens,

        "Gradient_Norm": grad_norm.item(),

        "Learning_Rate": current_lr,

        "Tokens": total_tokens,

        "Loss_Tokens": loss_tokens,

        "Time_Seconds": elapsed,

        "Tokens_Per_Second": total_tokens / elapsed,

        "Peak_VRAM_GiB":
            torch.cuda.max_memory_allocated() / 1024**3,

        "Reserved_VRAM_GiB":
            torch.cuda.max_memory_reserved() / 1024**3
    }


# ============================================================
# 09 - Checkpoint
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

    print(f"\nSaving checkpoint: {step}")

    state = {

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

    temp = path.with_suffix(".tmp")

    torch.save(state, temp)

    temp.replace(path)

    del state

    print("Checkpoint saved.")


def restore_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    signature
):

    print("\nRestoring checkpoint...")

    state = torch.load(

        path,

        map_location="cpu",

        weights_only=False
    )

    if state["signature"] != signature:

        raise ValueError(
            "Checkpoint configuration mismatch."
        )

    model.load_state_dict(state["model"])

    optimizer.load_state_dict(state["optimizer"])

    scheduler.load_state_dict(state["scheduler"])

    torch.set_rng_state(state["torch_rng"])

    torch.cuda.set_rng_state(state["cuda_rng"])

    random.setstate(state["python_rng"])

    np.random.set_state(state["numpy_rng"])

    step = state["step"]

    history = state["history"]

    del state

    print("Restored step:", step)

    return step, history


# ============================================================
# 10 - Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--model",

        required=True,

        choices=["M00", "M01", "M02", "M03", "M04"]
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

    pilot = args.mode == "pilot"

    assert torch.cuda.is_available()

    assert torch.cuda.is_bf16_supported()

    set_seed(SEED)

    print("=" * 70)

    print("S04 - CONTINUED PRE-TRAINING")

    print("=" * 70)

    print("Model:", model_id)

    print("Mode:", args.mode)

    print("GPU:", torch.cuda.get_device_name(0))

    output_dir = (
        CHECKPOINT_DIR / model_id / "cpt"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = output_dir / "latest.pt"

    final_dir = output_dir / "final"

    history_path = (

        RESULT_DIR

        / f"{model_id}_CPT_{args.mode}.csv"
    )

    if not pilot:

        if (output_dir / "completed.json").exists():

            raise RuntimeError(
                "Training already completed."
            )

        if checkpoint.exists() and not args.resume:

            raise RuntimeError(
                "Checkpoint found. Use --resume."
            )

    train, valid, manifest = load_data()

    train_blocks = create_blocks(train)

    valid_blocks = create_blocks(valid)

    random.Random(SEED).shuffle(train_blocks)

    # Validation için sabit sıralama

    random.Random(SEED).shuffle(valid_blocks)

    total_steps = math.ceil(

        len(train_blocks) / GRAD_ACCUM
    )

    run_steps = (

        PILOT_STEPS if pilot else total_steps
    )

    print("Training blocks:", len(train_blocks))

    print("Validation blocks:", len(valid_blocks))

    print("Full training steps:", total_steps)

    print("Selected steps:", run_steps)

    model = build_model(model_id)

    optimizer = bnb.optim.AdamW8bit(

        model.parameters(),

        lr=LEARNING_RATE,

        betas=(0.9, 0.999),

        eps=1e-8,

        weight_decay=WEIGHT_DECAY
    )

    scheduler = create_scheduler(

        optimizer,

        total_steps
    )

    signature = {

        "model": model_id,

        "seed": SEED,

        "train_sha256": manifest["train_sha256"],

        "validation_sha256": manifest["validation_sha256"],

        "lr": LEARNING_RATE,

        "weight_decay": WEIGHT_DECAY,

        "block_size": BLOCK_SIZE,

        "grad_accum": GRAD_ACCUM,

        "warmup": WARMUP_RATIO,

        "steps": total_steps,

        "dtype": str(DTYPE)
    }

    history = []

    start_step = 0

    if (

        not pilot

        and args.resume

        and checkpoint.exists()

    ):

        start_step, history = restore_checkpoint(

            checkpoint,

            model,

            optimizer,

            scheduler,

            signature
        )

    else:

        print("\nInitial validation...")

        initial_loss = validate(

            model,

            valid_blocks[:5] if pilot else valid_blocks
        )

        print("Initial validation loss:", initial_loss)

        print("Initial perplexity:", math.exp(initial_loss))

        history.append({

            "Model": model_id,

            "Step": 0,

            "Cumulative_Tokens": 0,

            "Validation_Loss": initial_loss,

            "Perplexity": math.exp(initial_loss)
        })

    snapshot = (

        snapshot_parameters(model)

        if pilot else None
    )

    cumulative = sum(

        row.get("Tokens", 0)

        for row in history
    )

    progress = tqdm(

        range(start_step, run_steps),

        initial=start_step,

        total=run_steps,

        desc=f"CPT {model_id}"
    )

    for index in progress:

        start = index * GRAD_ACCUM

        group = train_blocks[
            start:start + GRAD_ACCUM
        ]

        result = training_step(

            model,

            optimizer,

            scheduler,

            group
        )

        step = index + 1

        cumulative += result["Tokens"]

        result["Model"] = model_id

        result["Step"] = step

        result["Cumulative_Tokens"] = cumulative

        if pilot:

            result.update(

                update_statistics(
                    model,
                    snapshot
                )
            )

        if (

            step % VALIDATION_INTERVAL == 0

            or step == run_steps

        ):

            val_loss = validate(

                model,

                valid_blocks[:5] if pilot else valid_blocks
            )

            result["Validation_Loss"] = val_loss

            result["Perplexity"] = math.exp(val_loss)

            tqdm.write(

                f"Step {step} | "
                f"Validation loss: {val_loss:.6f}"
            )

        history.append(result)

        progress.set_postfix({

            "loss": round(result["Train_Loss"], 4),

            "grad": round(result["Gradient_Norm"], 3),

            "VRAM": round(result["Peak_VRAM_GiB"], 2),

            "tok/s": round(result["Tokens_Per_Second"])
        })

        if pilot or step % 10 == 0 or step == run_steps:

            pd.DataFrame(history).to_csv(

                history_path,

                index=False
            )

        if not pilot and (

            step % SAVE_INTERVAL == 0

            or step == run_steps

        ):

            save_checkpoint(

                checkpoint,

                model,

                optimizer,

                scheduler,

                step,

                history,

                signature
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    df = pd.DataFrame(history)

    trained = df[df["Step"] > 0]

    throughput = (

        trained["Tokens"].sum()

        / trained["Time_Seconds"].sum()
    )

    print("\n" + "=" * 70)

    print("CPT RESULTS")

    print("=" * 70)

    print("Model:", model_id)

    print("Mode:", args.mode)

    print("Tokens:", int(trained["Tokens"].sum()))

    print("Throughput:", round(throughput, 2))

    print(

        "Max VRAM:",

        round(trained["Peak_VRAM_GiB"].max(), 3),

        "GiB"
    )

    print(

        "Estimated 10M hours:",

        round(10_000_000 / throughput / 3600, 3)
    )

    if pilot:

        print("\nPILOT DETAILS")

        print(df.round(7).to_string(index=False))

        print("\nPILOT COMPLETED")

        return

    # --------------------------------------------------------
    # Final model
    # --------------------------------------------------------

    assert int(cumulative) == len(train)

    print("\nSaving final model...")

    model.config.use_cache = True

    model.save_pretrained(

        final_dir,

        safe_serialization=True,

        max_shard_size="3GB"
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(

        "Qwen/Qwen3.5-0.8B"
    )

    tokenizer.save_pretrained(final_dir)

    completion = {

        **signature,

        "tokens": int(cumulative),

        "throughput": float(throughput),

        "final_validation_loss": float(
            df["Validation_Loss"].dropna().iloc[-1]
        )
    }

    (output_dir / "completed.json").write_text(

        json.dumps(completion, indent=4),

        encoding="utf-8"
    )

    print("\nCPT TRAINING COMPLETED")

    print("Final model:", final_dir)


if __name__ == "__main__":

    main()
