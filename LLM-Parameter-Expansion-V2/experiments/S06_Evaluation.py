
# ============================================================
# S06 - Model Evaluation
# LLM Parameter Expansion V2
# ============================================================

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import time

from pathlib import Path
from fractions import Fraction
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from tqdm.auto import tqdm

from transformers import (
    AutoTokenizer,
    GenerationConfig
)

from math_verify import (
    parse,
    verify,
    LatexExtractionConfig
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

DATA_FILE = (
    ROOT
    / "data"
    / "evaluation"
    / "evaluation_1939.jsonl"
)

CHECKPOINT_DIR = ROOT / "checkpoints"

RESULT_DIR = ROOT / "results" / "evaluation"

TABLE_DIR = ROOT / "results" / "tables"

EXPECTED_HASH = (
    "5c596f41befec770022878c48cf767ef"
    "8551ef33f2cb8f8fd6df2e1007935d78"
)

EXPECTED_PARAMETERS = {
    "M00": 752393024,
    "M01": 1499561504,
    "M02": 1507367744,
    "M03": 1504337728,
    "M04": 1504337728
}

MODEL_IDS = list(EXPECTED_PARAMETERS)

STAGES = [
    "base",
    "cpt",
    "sft_only",
    "cpt_sft",
    "lora_only",
    "cpt_lora"
]

DEVICE = "cuda"

DTYPE = torch.bfloat16

MAX_NEW_TOKENS = 4096

ENABLE_THINKING = False

INSTRUCTION = (
    "Solve the following mathematical problem step by step. "
    "Explain the necessary calculations and put your final "
    "answer in \\boxed{}.\n\n"
)

PILOT_DISTRIBUTION = {
    "GSM8K": 14,
    "MATH_Level_1": 2,
    "MATH_Level_2": 2,
    "MATH_Level_3": 2,
    "MATH_Level_4": 2,
    "MATH_Level_5": 2,
    "AIME_2023": 2,
    "AIME_2024": 2,
    "AIME_2025": 2,
    "AIME_2026": 2
}


# ============================================================
# 2. Utilities
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(4 * 1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def gib(value):

    return value / 1024**3


def save_json(data, path):

    temporary = path.with_suffix(".json.tmp")

    with open(
        temporary,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    os.replace(temporary, path)


def dataset_family(name):

    if name.startswith("MATH"):
        return "MATH"

    if name.startswith("AIME"):
        return "AIME"

    return "GSM8K"


# ============================================================
# 3. Evaluation dataset
# ============================================================

def load_evaluation_data(mode):

    if not DATA_FILE.exists():

        raise FileNotFoundError(DATA_FILE)

    actual_hash = sha256_file(DATA_FILE)

    if actual_hash != EXPECTED_HASH:

        raise ValueError(
            "Evaluation dataset hash mismatch."
        )

    with open(
        DATA_FILE,
        encoding="utf-8"
    ) as file:

        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    assert len(records) == 1939

    assert len({
        row["question_id"]
        for row in records
    }) == 1939

    for row in records:

        assert row["question"].strip()

        assert row["reference_answer"] is not None

        assert str(
            row["reference_answer"]
        ).strip()

    if mode == "pilot":

        rng = random.Random(SEED)

        selected = []

        for dataset, count in PILOT_DISTRIBUTION.items():

            candidates = [
                row for row in records
                if row["dataset"] == dataset
            ]

            selected.extend(
                rng.sample(candidates, count)
            )

        rng.shuffle(selected)

        records = selected

        assert len(records) == 32

    print("\nEVALUATION DATASET")

    print(
        pd.Series([
            row["dataset"]
            for row in records
        ]).value_counts().sort_index()
    )

    print("\nTotal questions:", len(records))

    return records


# ============================================================
# 4. Answer extraction
# ============================================================

def extract_boxed(text):

    if not text:

        return None

    matches = list(
        re.finditer(r"\\boxed\s*\{", text)
    )

    if not matches:

        return None

    # Son boxed ifadesini kullan.

    start = matches[-1].end()

    depth = 1

    for index in range(start, len(text)):

        character = text[index]

        if character == "{":

            depth += 1

        elif character == "}":

            depth -= 1

            if depth == 0:

                answer = text[start:index].strip()

                return answer if answer else None

    return None


def normalize_answer(answer):

    if answer is None:

        return ""

    answer = str(answer).strip()

    answer = answer.replace("−", "-")

    answer = answer.replace(r"\left", "")

    answer = answer.replace(r"\right", "")

    answer = answer.replace(r"\dfrac", r"\frac")

    answer = answer.replace(r"\tfrac", r"\frac")

    answer = answer.replace(r"\cfrac", r"\frac")

    answer = answer.replace(r"\,", "")

    answer = answer.replace(r"\!", "")

    answer = answer.replace(r"\$", "")

    answer = answer.strip("$").strip()

    # Binlik ayraçları yalnızca sayılarda kaldır.

    if re.fullmatch(
        r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?",
        answer
    ):

        answer = answer.replace(",", "")

    return answer.strip()


def numeric_answer(answer):

    answer = normalize_answer(answer)

    answer = answer.replace(" ", "")

    fraction = re.fullmatch(
        r"([+-]?)\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}",
        answer
    )

    if fraction:

        sign, numerator, denominator = fraction.groups()

        if int(denominator) == 0:

            return None

        value = Fraction(
            int(numerator),
            int(denominator)
        )

        return -value if sign == "-" else value

    if not re.fullmatch(
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+|\d+/\d+)",
        answer
    ):

        return None

    try:

        return Fraction(answer)

    except (ValueError, ZeroDivisionError):

        return None


def remove_gsm8k_unit(answer):

    answer = re.sub(
        r"\\(?:text|mathrm)\s*\{[^{}]*\}\s*$",
        "",
        answer
    )

    return normalize_answer(answer)


# ============================================================
# 5. Mathematical equivalence
# ============================================================

def verify_answer(reference, prediction, dataset):

    if prediction is None:

        return False, "missing"

    reference = normalize_answer(reference)

    prediction = normalize_answer(prediction)

    if dataset == "GSM8K":

        prediction = remove_gsm8k_unit(prediction)

    if not prediction:

        return False, "missing"

    if reference == prediction:

        return True, "exact"

    reference_number = numeric_answer(reference)

    prediction_number = numeric_answer(prediction)

    if (
        reference_number is not None
        and prediction_number is not None
    ):

        return (
            reference_number == prediction_number,
            "numeric"
        )

    # AIME cevapları 0-999 aralığında tam sayı olmalı.

    if dataset.startswith("AIME"):

        return False, "invalid_aime"

    # Sayısal referansa karşı çoklu değer kabul etme.

    if (
        reference_number is not None
        and (
            r"\pm" in prediction
            or "±" in prediction
            or r"\mp" in prediction
        )
    ):

        return False, "multiple_values"

    # Çok uzun ve bozuk çıktıları sembolik ayrıştırıcıya verme.

    if len(prediction) > 1024:

        return False, "too_long"

    try:

        gold = parse(
            f"${reference}$",
            extraction_config=[
                LatexExtractionConfig()
            ],
            fallback_mode="no_fallback"
        )

        predicted = parse(
            f"${prediction}$",
            extraction_config=[
                LatexExtractionConfig()
            ],
            fallback_mode="no_fallback"
        )

        if not gold or not predicted:

            return False, "parse_failed"

        correct = bool(
            verify(gold, predicted)
        )

        return correct, "symbolic"

    except Exception:

        return False, "verification_error"


def run_answer_tests():

    tests = [
        ("6", "6.00", "GSM8K", True),

        ("65960", r"\$65,960", "GSM8K", True),

        ("6", r"6 \text{ hours}", "GSM8K", True),

        (
            r"\frac{25}{16}",
            "25/16",
            "MATH_Level_1",
            True
        ),

        (
            r"\frac{4}{5}",
            "0.8",
            "MATH_Level_2",
            True
        ),

        (
            r"2\sqrt{2}",
            r"\sqrt{8}",
            "MATH_Level_3",
            True
        ),

        ("6", r"\pm 6", "MATH_Level_1", False),

        ("144", "1152", "GSM8K", False),

        ("220", "020", "AIME_2023", False),

        ("20", "020", "AIME_2023", True),

        ("6", None, "GSM8K", False)
    ]

    for reference, prediction, dataset, expected in tests:

        result, method = verify_answer(
            reference,
            prediction,
            dataset
        )

        assert result == expected, (
            reference,
            prediction,
            result,
            method
        )

    assert extract_boxed(
        r"Final Answer: \boxed{\frac{3}{4}}"
    ) == r"\frac{3}{4}"

    assert extract_boxed(
        r"\boxed{3} then \boxed{7}"
    ) == "7"

    assert extract_boxed(
        r"\boxed{\frac{3}{4}"
    ) is None

    print("Answer verification tests PASSED.")


# ============================================================
# 6. Model loading
# ============================================================

# S06 LoRA v1
LORA_SOURCE = {"lora_only": "base", "cpt_lora": "cpt"}


def adapter_info(model_id, stage, checkpoint_hash):
    folder = CHECKPOINT_DIR / model_id / stage
    final = folder / "final"
    meta = json.loads((folder / "completed.json").read_text(encoding="utf-8"))
    weights = final / "adapter_model.safetensors"
    config_file = final / "adapter_config.json"
    cfg = json.loads(config_file.read_text(encoding="utf-8"))
    for key, expected in {
        "model": model_id, "stage": stage, "source": LORA_SOURCE[stage],
        "adapter_dtype": "float32", "base_dtype": "bfloat16"
    }.items():
        if meta.get(key) != expected:
            raise ValueError(f"Wrong LoRA metadata: {key}")
    if not (meta["completed_steps"] == meta["total_steps"] > 0):
        raise ValueError("Incomplete LoRA training")
    if stage == "cpt_lora" and (
        not checkpoint_hash or meta.get("cpt_sha256") != checkpoint_hash
    ):
        raise ValueError("CPT SHA256 mismatch")
    digest = sha256_file(weights)
    if meta.get("adapter_sha256") != digest:
        raise ValueError("Adapter SHA256 mismatch")
    if (cfg["peft_type"] != "LORA" or cfg["task_type"] != "CAUSAL_LM"
            or cfg["r"] != meta["rank"] or cfg["lora_alpha"] != meta["alpha"]
            or set(cfg["target_modules"]) != set(meta["targets"])):
        raise ValueError("Adapter configuration mismatch")
    return {
        "adapter_hash": digest, "adapter_config_hash": sha256_file(config_file),
        "adapter_parameters": meta["trainable_parameters"],
        "adapter_source": meta["source"], "adapter_dtype": "float32",
        "peft_version": version("peft"), "merged": False
    }


def attach_adapter(model, model_id, stage, info):
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    folder = CHECKPOINT_DIR / model_id / stage / "final"
    wrapped = PeftModel.from_pretrained(
        model, str(folder), is_trainable=False, autocast_adapter_dtype=True
    )
    wrapped.requires_grad_(False)
    wrapped.eval()
    wrapped.config.use_cache = True
    saved = load_file(str(folder / "adapter_model.safetensors"), device="cpu")
    current = get_peft_model_state_dict(wrapped, save_embedding_layers=False)
    if not current or set(current) != set(saved):
        raise ValueError("Adapter tensor keys mismatch")
    if sum(t.numel() for t in current.values()) != info["adapter_parameters"]:
        raise ValueError("Adapter parameter count mismatch")
    for key, tensor in current.items():
        if tensor.dtype != torch.float32 or tensor.device.type != DEVICE:
            raise ValueError(f"Unexpected adapter dtype/device: {key}")
        if not torch.equal(tensor.detach().cpu(), saved[key]):
            raise ValueError(f"Adapter weight mismatch: {key}")
    tying = check_weight_tying(wrapped.get_base_model())
    if not (tying["Same_Parameter"] and tying["Same_Memory"]):
        raise ValueError("Weight tying lost after adapter load")
    print("LoRA verified, FP32, unmerged:", info["adapter_parameters"])
    return wrapped


def get_checkpoint(model_id, stage):

    if stage == "base":

        return None

    directory = (
        CHECKPOINT_DIR
        / model_id
        / stage
    )

    completed = directory / "completed.json"

    weights = directory / "latest.pt"

    if not completed.exists():

        raise RuntimeError(
            f"Training not completed: {directory}"
        )

    if not weights.exists():

        raise FileNotFoundError(weights)

    return weights


def build_model(model_id, stage, checkpoint_path):

    print("\nLoading original model...")

    model = load_original_model(
        dtype=torch.float32,
        device="cpu"
    )

    if model_id != "M00":

        print("Expanding model:", model_id)

        model, _ = expand_model(
            model,
            model_id
        )

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    assert total == EXPECTED_PARAMETERS[model_id]

    if checkpoint_path is not None:

        print("\nLoading trained weights...")

        print(checkpoint_path)

        # Yalnızca kendi oluşturduğumuz checkpointler.

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        signature = checkpoint.get(
            "signature",
            {}
        )

        recorded_model = signature.get("model")

        if (
            recorded_model is not None
            and recorded_model != model_id
        ):

            raise ValueError(
                "Checkpoint model mismatch."
            )

        if stage in ["sft_only", "cpt_sft"]:

            expected_source = (
                "base"
                if stage == "sft_only"
                else "cpt"
            )

            if signature.get("source") != expected_source:

                raise ValueError(
                    "Checkpoint source mismatch."
                )

            if checkpoint.get("step") != 313:

                raise ValueError(
                    "Incomplete SFT checkpoint."
                )

        model.load_state_dict(
            checkpoint["model"],
            strict=True
        )

        print(
            "Checkpoint step:",
            checkpoint.get("step")
        )

        del checkpoint

        gc.collect()

    model.requires_grad_(False)

    model.eval()

    model.config.use_cache = True

    model = model.to(
        device=DEVICE,
        dtype=DTYPE
    )

    tying = check_weight_tying(model)

    assert tying["Same_Parameter"]

    assert tying["Same_Memory"]

    print("\nMODEL INFORMATION")

    print("Model:", model_id)

    print("Stage:", stage)

    print("Parameters:", f"{total:,}")

    print("Weight tying:", tying["Same_Parameter"])

    print("Dtype:", next(model.parameters()).dtype)

    print("Training mode:", model.training)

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
# 7. Prompt preparation
# ============================================================

def prepare_prompt(tokenizer, question):

    messages = [
        {
            "role": "user",
            "content": INSTRUCTION + question
        }
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=ENABLE_THINKING
    )


def build_generation_config(model, tokenizer):

    stop_ids = set()

    def add_ids(values):

        if values is None:

            return

        if isinstance(values, int):

            values = [values]

        for value in values:

            if value is not None and value >= 0:

                stop_ids.add(int(value))

    add_ids(tokenizer.eos_token_id)

    add_ids(model.config.eos_token_id)

    if getattr(model, "generation_config", None):

        add_ids(model.generation_config.eos_token_id)

    vocabulary = tokenizer.get_vocab()

    for token in [
        "<|im_end|>",
        "<|endoftext|>"
    ]:

        if token in vocabulary:

            add_ids(vocabulary[token])

    if not stop_ids:

        raise ValueError("EOS token not found.")

    print("\nEOS token IDs:", sorted(stop_ids))

    print("PAD token ID:", tokenizer.pad_token_id)

    config = GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        repetition_penalty=1.0,
        eos_token_id=sorted(stop_ids),
        pad_token_id=tokenizer.pad_token_id,
        return_dict_in_generate=False,
        output_scores=False
    )

    return config, stop_ids


# ============================================================
# 8. Batch generation
# ============================================================

@torch.inference_mode()
def generate_batch(
    model,
    tokenizer,
    records,
    generation_config,
    stop_ids
):

    prompts = [
        prepare_prompt(
            tokenizer,
            row["question"]
        )
        for row in records
    ]

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False
    ).to(DEVICE)

    input_width = inputs["input_ids"].shape[1]

    prompt_lengths = (
        inputs["attention_mask"]
        .sum(dim=1)
        .cpu()
        .tolist()
    )

    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()

    start = time.perf_counter()

    outputs = model.generate(
        **inputs,
        generation_config=generation_config
    )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak_vram = gib(
        torch.cuda.max_memory_allocated()
    )

    generated = (
        outputs[:, input_width:]
        .cpu()
        .tolist()
    )

    results = []

    for row, tokens, prompt_length in zip(
        records,
        generated,
        prompt_lengths
    ):

        stop_position = next(
            (
                index
                for index, token in enumerate(tokens)
                if token in stop_ids
            ),
            None
        )

        if stop_position is not None:

            actual_tokens = tokens[:stop_position]

            generated_count = stop_position + 1

            finish_reason = "stop"

        else:

            actual_tokens = tokens

            generated_count = len(tokens)

            finish_reason = (
                "length"
                if generated_count >= MAX_NEW_TOKENS
                else "other"
            )

        text = tokenizer.decode(
            actual_tokens,
            skip_special_tokens=False
        )

        prediction = extract_boxed(text)

        correct, verification_method = verify_answer(
            row["reference_answer"],
            prediction,
            row["dataset"]
        )

        results.append({
            "question_id": row["question_id"],

            "dataset": row["dataset"],

            "family": dataset_family(
                row["dataset"]
            ),

            "category": row.get("category"),

            "question": row["question"],

            "reference_answer":
                row["reference_answer"],

            "predicted_answer": prediction,

            "correct": bool(correct),

            "verification_method":
                verification_method,

            "answer_extracted":
                prediction is not None,

            "prompt_tokens": int(prompt_length),

            "generated_tokens": generated_count,

            "finish_reason": finish_reason,

            "truncated": finish_reason == "length",

            "unexpected_think_tag":
                "<think>" in text
                or "</think>" in text,

            "boxed_count": len(
                re.findall(
                    r"\\boxed\s*\{",
                    text
                )
            ),

            "generation_seconds":
                elapsed / len(records),

            "peak_vram_gib": peak_vram,

            "generated_text": text
        })

    del inputs, outputs, generated

    return results


# ============================================================
# 9. Resume and output management
# ============================================================

def load_previous_results(path):

    if not path.exists():

        return []

    raw = path.read_bytes()

    lines = raw.splitlines(keepends=True)

    records = []

    valid_bytes = 0

    for index, line in enumerate(lines):

        try:

            row = json.loads(line)

        except (
            json.JSONDecodeError,
            UnicodeDecodeError
        ):

            if (
                index != len(lines) - 1
                or line.endswith(b"\n")
            ):

                raise

            print("Repairing incomplete final record.")

            with open(path, "r+b") as file:

                file.truncate(valid_bytes)

            break

        records.append(row)

        valid_bytes += len(line)

    if records:

        with open(path, "rb+") as file:

            file.seek(-1, os.SEEK_END)

            if file.read(1) != b"\n":

                file.write(b"\n")

    ids = [
        row["question_id"]
        for row in records
    ]

    if len(ids) != len(set(ids)):

        raise ValueError(
            "Duplicate prediction IDs."
        )

    return records


def append_results(path, rows):

    with open(
        path,
        "a",
        encoding="utf-8"
    ) as file:

        for row in rows:

            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False
                ) + "\n"
            )

        file.flush()

        os.fsync(file.fileno())


# ============================================================
# 10. Evaluation metrics
# ============================================================

def calculate_metrics(df):

    samples = len(df)

    total_tokens = int(
        df["generated_tokens"].sum()
    )

    total_time = float(
        df["generation_seconds"].sum()
    )

    return {
        "Samples": samples,

        "Correct": int(df["correct"].sum()),

        "Incorrect": int(
            samples - df["correct"].sum()
        ),

        "Accuracy_Percent":
            100 * float(df["correct"].mean()),

        "Answer_Extraction_Percent":
            100 * float(df["answer_extracted"].mean()),

        "Truncation_Percent":
            100 * float(df["truncated"].mean()),

        "Unexpected_Think_Percent":
            100 * float(df["unexpected_think_tag"].mean()),

        "Mean_Generated_Tokens":
            float(df["generated_tokens"].mean()),

        "Median_Generated_Tokens":
            float(df["generated_tokens"].median()),

        "P95_Generated_Tokens":
            float(df["generated_tokens"].quantile(0.95)),

        "Total_Generated_Tokens":
            total_tokens,

        "Generation_Seconds":
            total_time,

        "Seconds_Per_Question":
            total_time / samples,

        "Tokens_Per_Second":
            total_tokens / max(total_time, 1e-12),

        "Peak_VRAM_GiB":
            float(df["peak_vram_gib"].max()),

        "Verification_Errors": int(
            df["verification_method"].isin([
                "parse_failed",
                "verification_error",
                "too_long"
            ]).sum()
        )
    }


def create_summary(
    results,
    model_id,
    stage,
    mode,
    name
):

    df = pd.DataFrame(results)

    overall = calculate_metrics(df)

    dataset_rows = []

    family_rows = []

    for dataset, group in df.groupby("dataset"):

        dataset_rows.append({
            "Model": model_id,
            "Stage": stage,
            "Dataset": dataset,
            **calculate_metrics(group)
        })

    for family, group in df.groupby("family"):

        family_rows.append({
            "Model": model_id,
            "Stage": stage,
            "Family": family,
            **calculate_metrics(group)
        })

    dataset_df = pd.DataFrame(dataset_rows)

    family_df = pd.DataFrame(family_rows)

    summary = {
        "Model": model_id,

        "Stage": stage,

        "Mode": mode,

        "Decoding": "Greedy",

        "Thinking": ENABLE_THINKING,

        "Max_New_Tokens": MAX_NEW_TOKENS,

        **overall,

        "Macro_Family_Accuracy":
            float(
                family_df["Accuracy_Percent"].mean()
            ),

        "Macro_Dataset_Accuracy":
            float(
                dataset_df["Accuracy_Percent"].mean()
            ),

        "Estimated_1939_Hours":
            overall["Seconds_Per_Question"]
            * 1939 / 3600
    }

    summary_df = pd.DataFrame([summary])

    summary_df.to_csv(
        TABLE_DIR / f"{name}_Summary.csv",
        index=False
    )

    dataset_df.to_csv(
        TABLE_DIR / f"{name}_Datasets.csv",
        index=False
    )

    family_df.to_csv(
        TABLE_DIR / f"{name}_Families.csv",
        index=False
    )

    df.drop(
        columns=["generated_text", "question"]
    ).to_csv(
        TABLE_DIR / f"{name}_Details.csv",
        index=False
    )

    print("\n" + "=" * 70)

    print("OVERALL RESULTS")

    print("=" * 70)

    print(
        summary_df.T.to_string(
            header=False
        )
    )

    columns = [
        "Samples",
        "Correct",
        "Accuracy_Percent",
        "Answer_Extraction_Percent",
        "Truncation_Percent",
        "Mean_Generated_Tokens"
    ]

    print("\nFAMILY RESULTS")

    print(
        family_df[
            ["Family"] + columns
        ].round(3).to_string(index=False)
    )

    print("\nDATASET RESULTS")

    print(
        dataset_df[
            ["Dataset"] + columns
        ].round(3).to_string(index=False)
    )

    return summary


# ============================================================
# 11. Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=MODEL_IDS,
        required=True
    )

    parser.add_argument(
        "--stage",
        choices=STAGES,
        required=True
    )

    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        default="pilot"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )

    args = parser.parse_args()

    model_id = args.model

    stage = args.stage

    mode = args.mode

    batch_size = args.batch_size

    if batch_size < 1:

        raise ValueError(
            "Batch size must be positive."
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

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    name = (
        f"S06_{model_id}_{stage}"
        f"_greedy_{mode}"
    )

    result_path = (
        RESULT_DIR
        / f"{name}.jsonl"
    )

    config_path = (
        RESULT_DIR
        / f"{name}_Config.json"
    )

    print("=" * 70)

    print("S06 - MODEL EVALUATION")

    print("=" * 70)

    print("Model:", model_id)

    print("Stage:", stage)

    print("Mode:", mode)

    print("Decoding: Greedy")

    print("Thinking:", ENABLE_THINKING)

    print("Max new tokens:", MAX_NEW_TOKENS)

    print("Batch size:", batch_size)

    print("GPU:", torch.cuda.get_device_name(0))

    print("Transformers:", version("transformers"))

    print("Math-Verify:", version("math-verify"))

    run_answer_tests()

    records = load_evaluation_data(mode)

    source_stage = LORA_SOURCE.get(stage, stage)
    checkpoint_path = get_checkpoint(model_id, source_stage)

    checkpoint_hash = (
        sha256_file(checkpoint_path)
        if checkpoint_path is not None
        else None
    )

    config = {
        "model": model_id,
        "model_name": MODEL_ID,
        "stage": stage,
        "mode": mode,
        "seed": SEED,
        "thinking": ENABLE_THINKING,
        "decoding": "greedy",
        "max_new_tokens": MAX_NEW_TOKENS,
        "batch_size": batch_size,
        "instruction": INSTRUCTION,
        "dataset_hash": EXPECTED_HASH,
        "checkpoint_hash": checkpoint_hash,
        "transformers": version("transformers"),
        "math_verify": version("math-verify"),
        "torch": str(torch.__version__),
        "script_hash": sha256_file(Path(__file__))
    }

    if stage in LORA_SOURCE:
        config.update(adapter_info(model_id, stage, checkpoint_hash))

    if config_path.exists():

        previous_config = json.loads(
            config_path.read_text(
                encoding="utf-8"
            )
        )

        if previous_config != config:

            raise ValueError(
                "Evaluation configuration changed. "
                "Use a separate result name or archive "
                "the previous evaluation files."
            )

    else:

        if result_path.exists():

            raise RuntimeError(
                "Prediction file exists without config."
            )

        save_json(config, config_path)

    results = load_previous_results(
        result_path
    )

    completed_ids = {
        row["question_id"]
        for row in results
    }

    expected_ids = {
        row["question_id"]
        for row in records
    }

    if not completed_ids.issubset(expected_ids):

        raise ValueError(
            "Unexpected question IDs."
        )

    remaining = [
        row for row in records
        if row["question_id"] not in completed_ids
    ]

    print("\nCompleted:", len(results))

    print("Remaining:", len(remaining))

    if not remaining:

        create_summary(
            results,
            model_id,
            stage,
            mode,
            name
        )

        print("\nEvaluation already completed.")

        return

    start_loading = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    tokenizer.padding_side = "left"

    if tokenizer.pad_token_id is None:

        tokenizer.pad_token = tokenizer.eos_token

    model = build_model(model_id, source_stage, checkpoint_path)
    if stage in LORA_SOURCE:
        model = attach_adapter(model, model_id, stage, config)
        print("Evaluation stage:", stage)

    generation_config, stop_ids = (
        build_generation_config(
            model,
            tokenizer
        )
    )

    print("\nPROMPT EXAMPLE")

    example_prompt = prepare_prompt(
        tokenizer,
        remaining[0]["question"]
    )

    print(example_prompt)

    if (
        "<think>" in example_prompt
        and example_prompt.rfind("<think>")
        > example_prompt.rfind("</think>")
    ):

        raise RuntimeError(
            "Unexpected open thinking block."
        )

    print(
        "\nLoading time:",
        round(
            time.perf_counter() - start_loading,
            2
        ),
        "seconds"
    )

    correct_count = sum(
        row["correct"]
        for row in results
    )

    truncated_count = sum(
        row["truncated"]
        for row in results
    )

    progress = tqdm(
        total=len(records),
        initial=len(results),
        desc=f"{model_id} {stage}"
    )

    for start in range(
        0,
        len(remaining),
        batch_size
    ):

        batch = remaining[
            start:start + batch_size
        ]

        batch_results = generate_batch(
            model,
            tokenizer,
            batch,
            generation_config,
            stop_ids
        )

        for row in batch_results:

            row["model"] = model_id

            row["stage"] = stage

            row["thinking"] = ENABLE_THINKING

            row["decoding"] = "greedy"

        append_results(
            result_path,
            batch_results
        )

        results.extend(batch_results)

        correct_count += sum(
            row["correct"]
            for row in batch_results
        )

        truncated_count += sum(
            row["truncated"]
            for row in batch_results
        )

        batch_tokens = sum(
            row["generated_tokens"]
            for row in batch_results
        )

        batch_time = sum(
            row["generation_seconds"]
            for row in batch_results
        )

        progress.update(len(batch_results))

        progress.set_postfix({
            "Acc": round(
                100 * correct_count / len(results),
                2
            ),

            "Trunc": round(
                100 * truncated_count / len(results),
                2
            ),

            "tok/s": round(
                batch_tokens / max(batch_time, 1e-12)
            ),

            "VRAM": round(
                batch_results[0]["peak_vram_gib"],
                2
            )
        })

    progress.close()

    assert len(results) == len(records)

    assert {
        row["question_id"]
        for row in results
    } == expected_ids

    create_summary(
        results,
        model_id,
        stage,
        mode,
        name
    )

    print("\nPredictions:", result_path)

    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":

    main()
