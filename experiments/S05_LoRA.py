
# ============================================================
# S05 - LoRA Supervised Fine-Tuning
# LLM Parameter Expansion V2
# ============================================================

import argparse
import gc
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch

from tqdm.auto import tqdm

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict
)

from transformers import (
    AutoTokenizer,
    get_cosine_schedule_with_warmup
)

from configs.model_config import MODEL_ID, SEED

from src.utils.seed import set_seed

from src.models.load_model import check_weight_tying

from experiments import S05_SFT as sft


# ============================================================
# 1. Configuration
# ============================================================

LEARNING_RATE = 5e-5

WEIGHT_DECAY = 0.01

LORA_RANK = 16

LORA_ALPHA = 32

LORA_DROPOUT = 0.05

GRADIENT_ACCUMULATION = 16

WARMUP_RATIO = 0.05

PILOT_STEPS = 5

VALIDATION_INTERVAL = 50

SAVE_INTERVAL = 50

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj"
]


# ============================================================
# 2. LoRA model
# ============================================================

def build_lora_model(model_id, source):

    base_model = sft.build_model(
        model_id,
        source
    )

    original_parameters = sum(
        p.numel()
        for p in base_model.parameters()
    )

    # Ana modelin parametrelerini dondur.

    base_model.requires_grad_(False)

    # Frozen embedding ve activation checkpointing uyumu.

    base_model.enable_input_require_grads()

    # Gerçek modelden teorik LoRA parametrelerini hesapla.

    expected = 0

    module_rows = []

    for name, module in base_model.named_modules():

        short_name = name.split(".")[-1]

        if (
            short_name in TARGET_MODULES
            and isinstance(module, torch.nn.Linear)
        ):

            count = LORA_RANK * (
                module.in_features
                + module.out_features
            )

            expected += count

            module_rows.append({
                "Module": short_name,
                "Input": module.in_features,
                "Output": module.out_features,
                "LoRA_Parameters": count
            })

    if not module_rows:

        raise RuntimeError(
            "No LoRA target modules found."
        )

    found_modules = {
        row["Module"]
        for row in module_rows
    }

    missing_modules = (
        set(TARGET_MODULES) - found_modules
    )

    if missing_modules:

        raise RuntimeError(
            f"Missing target modules: {missing_modules}"
        )

    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
        inference_mode=False,
        init_lora_weights=True
    )

    model = get_peft_model(
        base_model,
        config
    )

    # Adapter parametrelerini FP32 tut.

    for name, parameter in model.named_parameters():

        if parameter.requires_grad:

            if "lora_" not in name:

                raise RuntimeError(
                    f"Unexpected trainable parameter: {name}"
                )

            parameter.data = parameter.data.float()

    model.config.use_cache = False

    model.train()

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    assert trainable == expected

    assert total == original_parameters + trainable

    assert all(
        p.dtype == torch.float32
        for p in model.parameters()
        if p.requires_grad
    )

    tying = check_weight_tying(
        model.get_base_model()
    )

    assert tying["Same_Parameter"]

    assert tying["Same_Memory"]

    # Başlangıçta standart LoRA B matrisi sıfırdır.

    for name, parameter in model.named_parameters():

        if "lora_B" in name:

            assert torch.count_nonzero(
                parameter
            ).item() == 0

    print("\n" + "=" * 70)

    print("LoRA MODEL INFORMATION")

    print("=" * 70)

    print("Model:", model_id)

    print("Source:", source)

    print(
        "Original parameters:",
        f"{original_parameters:,}"
    )

    print(
        "Total parameters:",
        f"{total:,}"
    )

    print(
        "Trainable parameters:",
        f"{trainable:,}"
    )

    print(
        "Frozen parameters:",
        f"{total - trainable:,}"
    )

    print(
        "Trainable ratio:",
        round(100 * trainable / total, 4),
        "%"
    )

    print("LoRA rank:", LORA_RANK)

    print("LoRA alpha:", LORA_ALPHA)

    print("LoRA dropout:", LORA_DROPOUT)

    print("Target layers:", len(module_rows))

    print("Adapter dtype: FP32")

    print("Base dtype: BF16")

    print("Weight tying:", tying["Same_Parameter"])

    print(
        "Model VRAM:",
        round(
            sft.gib(torch.cuda.memory_allocated()),
            3
        ),
        "GiB"
    )

    table = pd.DataFrame(module_rows)

    summary = table.groupby(
        "Module"
    ).agg(
        Layers=("Module", "count"),
        Input=("Input", "first"),
        Output=("Output", "first"),
        Parameters=("LoRA_Parameters", "sum")
    )

    print("\nTARGET MODULES")

    print(summary.to_string())

    return model, summary, trainable


# ============================================================
# 3. Adapter analysis
# ============================================================

@torch.no_grad()
def adapter_snapshot(model):

    return {
        name: parameter.detach().cpu().clone()

        for name, parameter in model.named_parameters()

        if parameter.requires_grad
    }


@torch.no_grad()
def adapter_metrics(model, initial):

    counts = {
        "A": 0,
        "B": 0
    }

    changed = {
        "A": 0,
        "B": 0
    }

    update = {
        "A": 0.0,
        "B": 0.0
    }

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:

            continue

        group = (
            "A"
            if "lora_A" in name
            else "B"
        )

        current = parameter.detach().cpu()

        before = initial[name]

        counts[group] += current.numel()

        changed[group] += (
            current != before
        ).sum().item()

        update[group] += (
            (current - before)
            .double()
            .square()
            .sum()
            .item()
        )

    return {
        "LoRA_A_Changed_Percent":
            100 * changed["A"] / counts["A"],

        "LoRA_B_Changed_Percent":
            100 * changed["B"] / counts["B"],

        "LoRA_A_Update_Norm":
            math.sqrt(update["A"]),

        "LoRA_B_Update_Norm":
            math.sqrt(update["B"]),

        "LoRA_Changed_Percent":
            100 * sum(changed.values())
            / sum(counts.values())
    }


# ============================================================
# 4. Frozen parameter integrity
# ============================================================

@torch.no_grad()
def frozen_snapshot(model):

    result = {}

    for name, parameter in model.named_parameters():

        if parameter.requires_grad:

            continue

        values = parameter.detach().reshape(-1)

        stride = max(
            values.numel() // 128,
            1
        )

        result[name] = (
            values[::stride][:128]
            .cpu()
            .clone()
        )

    return result


@torch.no_grad()
def check_frozen_parameters(model, initial):

    current = frozen_snapshot(model)

    assert current.keys() == initial.keys()

    for name in initial:

        if not torch.equal(
            current[name],
            initial[name]
        ):

            raise RuntimeError(
                f"Frozen parameter changed: {name}"
            )

    print(
        "Sampled frozen parameter integrity PASSED."
    )


# ============================================================
# 5. Save checkpoint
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

    adapter_state = {
        name: value.detach().cpu()

        for name, value in
        get_peft_model_state_dict(model).items()
    }

    checkpoint = {
        "adapter": adapter_state,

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

    torch.save(
        checkpoint,
        temporary
    )

    os.replace(
        temporary,
        path
    )

    print(
        f"\nCheckpoint saved at step {step}"
    )


# ============================================================
# 6. Restore checkpoint
# ============================================================

def restore_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    signature
):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    if checkpoint["signature"] != signature:

        raise ValueError(
            "Checkpoint configuration mismatch."
        )

    expected_keys = set(
        get_peft_model_state_dict(model)
    )

    actual_keys = set(checkpoint["adapter"])

    if expected_keys != actual_keys:

        raise RuntimeError(
            "LoRA adapter keys mismatch."
        )

    set_peft_model_state_dict(
        model,
        checkpoint["adapter"]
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
# 7. Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=sft.MODEL_IDS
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
        "lora_only"
        if source == "base"
        else "cpt_lora"
    )

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA is required.")

    if not torch.cuda.is_bf16_supported():

        raise RuntimeError("BF16 is required.")

    set_seed(SEED)

    sft.RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_dir = (
        sft.CHECKPOINT_DIR
        / model_id
        / stage
    )

    checkpoint_path = output_dir / "latest.pt"

    completed_path = output_dir / "completed.json"

    result_path = (
        sft.RESULT_DIR
        / f"{model_id}_{stage}_{args.mode}.csv"
    )

    if not pilot:

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        if completed_path.exists():

            raise RuntimeError(
                f"Training already completed: {stage}"
            )

        if (
            checkpoint_path.exists()
            and not args.resume
        ):

            raise RuntimeError(
                "Checkpoint exists. Use --resume."
            )

    print("=" * 70)

    print("S05 - LoRA FINE-TUNING")

    print("=" * 70)

    print("Model:", model_id)

    print("Stage:", stage)

    print("Mode:", args.mode)

    print("GPU:", torch.cuda.get_device_name(0))

    print("Learning rate:", LEARNING_RATE)

    print("PEFT rank:", LORA_RANK)

    print("\nDATASET INFORMATION")

    train_data = sft.load_data("train")

    validation_data = sft.load_data("validation")

    assert len(train_data) == 5000

    assert len(validation_data) == 400

    assert sum(
        row["supervised"]
        for row in train_data
    ) == 1254464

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
            32
        )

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

    # --------------------------------------------------------
    # Model initialization
    # --------------------------------------------------------

    model, module_table, trainable = build_lora_model(
        model_id,
        source
    )

    module_table.to_csv(
        sft.RESULT_DIR
        / f"{model_id}_{stage}_Modules.csv"
    )

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    # FP32 adapterlar için standart AdamW

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # Önceki Full SFT ile aynı scheduler başlangıcı

    for group in optimizer.param_groups:

        group["lr"] = LEARNING_RATE / warmup_steps

    signature = {
        "model": model_id,

        "source": source,

        "stage": stage,

        "seed": SEED,

        "rank": LORA_RANK,

        "alpha": LORA_ALPHA,

        "dropout": LORA_DROPOUT,

        "targets": TARGET_MODULES,

        "learning_rate": LEARNING_RATE,

        "weight_decay": WEIGHT_DECAY,

        "gradient_accumulation": GRADIENT_ACCUMULATION,

        "warmup_steps": warmup_steps,

        "total_steps": total_steps,

        "data_hashes": sft.EXPECTED_HASHES,

        "base_dtype": "bfloat16",

        "adapter_dtype": "float32"
    }

    if source == "cpt":

        cpt_path = (
            sft.CHECKPOINT_DIR
            / model_id
            / "cpt"
            / "latest.pt"
        )

        signature["cpt_sha256"] = (
            sft.sha256_file(cpt_path)
        )

    start_step = 0

    history = []

    if (
        not pilot
        and args.resume
        and checkpoint_path.exists()
    ):

        start_step, history = restore_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            scheduler,
            signature
        )

    else:

        print("\nInitial validation...")

        metrics = sft.validate(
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

        sft.save_history(
            history,
            result_path
        )

    initial_adapters = (
        adapter_snapshot(model)
        if pilot
        else None
    )

    initial_frozen = frozen_snapshot(model)

    cumulative_tokens = history[-1][
        "Cumulative_Tokens"
    ]

    cumulative_supervised = history[-1][
        "Cumulative_Supervised_Tokens"
    ]

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    progress = tqdm(
        range(start_step, selected_steps),
        total=selected_steps,
        initial=start_step,
        desc=f"LoRA {model_id} {stage}"
    )

    for index in progress:

        step = index + 1

        batch = batches[index]

        metrics = sft.training_step(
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

            "Cumulative_Tokens":
                cumulative_tokens,

            "Cumulative_Supervised_Tokens":
                cumulative_supervised,

            **metrics
        }

        if pilot:

            row.update(
                adapter_metrics(
                    model,
                    initial_adapters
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

            validation_metrics = sft.validate(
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
            "loss": round(
                metrics["Train_Loss"], 4
            ),

            "grad": round(
                metrics["Gradient_Norm"], 3
            ),

            "VRAM": round(
                metrics["Peak_VRAM_GiB"], 2
            ),

            "tok/s": round(
                metrics["Tokens_Per_Second"]
            )
        })

        if (
            pilot
            or step % 10 == 0
            or step == selected_steps
        ):

            sft.save_history(
                history,
                result_path
            )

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

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    check_frozen_parameters(
        model,
        initial_frozen
    )

    df = pd.DataFrame(history)

    sft.save_history(
        history,
        result_path
    )

    total_seconds = float(
        df["Time_Seconds"].sum()
    )

    throughput = (
        cumulative_tokens
        / max(total_seconds, 1e-12)
    )

    print("\n" + "=" * 70)

    print("LoRA TRAINING RESULTS")

    print("=" * 70)

    print("Model:", model_id)

    print("Stage:", stage)

    print("Mode:", args.mode)

    print("Steps:", selected_steps)

    print(
        "Trainable parameters:",
        f"{trainable:,}"
    )

    print(
        "Tokens:",
        f"{cumulative_tokens:,}"
    )

    print(
        "Supervised tokens:",
        f"{cumulative_supervised:,}"
    )

    print(
        "Throughput:",
        round(throughput, 2)
    )

    print(
        "Peak VRAM:",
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
            df.round(8).to_string(index=False)
        )

        if history[-1]["LoRA_B_Update_Norm"] <= 0:

            raise RuntimeError(
                "LoRA B weights did not change."
            )

        if history[-1]["LoRA_A_Update_Norm"] <= 0:

            raise RuntimeError(
                "LoRA A weights did not change."
            )

        print("\nLoRA PILOT COMPLETED")

        return

    assert cumulative_tokens == 1753300

    assert cumulative_supervised == 1254464

    # --------------------------------------------------------
    # Final adapter
    # --------------------------------------------------------

    final_dir = output_dir / "final"

    final_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nSaving LoRA adapter...")

    model.save_pretrained(
        final_dir,
        safe_serialization=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    tokenizer.save_pretrained(final_dir)

    adapter_path = (
        final_dir
        / "adapter_model.safetensors"
    )

    if not adapter_path.exists():

        raise FileNotFoundError(adapter_path)

    summary = {
        **signature,

        "completed_steps": total_steps,

        "trainable_parameters": trainable,

        "training_tokens": cumulative_tokens,

        "supervised_tokens": cumulative_supervised,

        "training_seconds": total_seconds,

        "tokens_per_second": float(throughput),

        "initial_validation_loss":
            history[0]["Validation_Loss"],

        "final_validation_loss":
            history[-1]["Validation_Loss"],

        "peak_training_vram_gib":
            float(df["Peak_VRAM_GiB"].max()),

        "adapter_size_mib":
            adapter_path.stat().st_size / 1024**2,

        "adapter_sha256":
            sft.sha256_file(adapter_path)
    }

    sft.save_json(
        summary,
        completed_path
    )

    print("\nFinal adapter:", final_dir)

    print(
        "Adapter size:",
        round(summary["adapter_size_mib"], 2),
        "MiB"
    )

    print("\nLoRA TRAINING COMPLETED")


if __name__ == "__main__":

    main()
