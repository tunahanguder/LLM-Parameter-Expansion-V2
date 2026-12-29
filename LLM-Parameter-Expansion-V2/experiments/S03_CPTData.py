
# ============================================================
# S03 - FineMath Continued Pre-training Dataset
# ============================================================

import json
import hashlib
import random
import re
import unicodedata
import html

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm.auto import tqdm


# ============================================================
# 01 - Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CPT_DIR = ROOT / "data" / "cpt"

SFT_DIR = ROOT / "data" / "sft"

RESULTS_DIR = ROOT / "results" / "data"

EVAL_FILE = (
    ROOT / "data/evaluation/evaluation_1939.jsonl"
)

CPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "Qwen/Qwen3.5-0.8B"

DATASET_ID = "HuggingFaceTB/finemath"

SUBSET = "finemath-4plus"

SEED = 42

TRAIN_TOKENS = 10_000_000

VALID_TOKENS = 100_000

BLOCK_SIZE = 1024

MIN_LENGTH = 256

MAX_LENGTH = 8192

MIN_LANGUAGE_SCORE = 0.80

INT_SCORE = 5

SHUFFLE_BUFFER = 5000


# ============================================================
# 02 - Utility functions
# ============================================================

def normalize(text):

    text = html.unescape(str(text))

    text = unicodedata.normalize(
        "NFKC", text
    ).casefold()

    return re.sub(r"\s+", " ", text).strip()


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_jsonl(path):

    with open(path, encoding="utf-8") as f:

        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


# ============================================================
# 03 - Contamination check
# ============================================================

def build_overlap_index():

    files = [

        SFT_DIR / "train.jsonl",

        SFT_DIR / "validation.jsonl",

        EVAL_FILE
    ]

    expected_sizes = [5000, 400, 1939]

    index = set()

    for path, expected in zip(
        files, expected_sizes
    ):

        records = read_jsonl(path)

        assert len(records) == expected

        for record in records:

            question = normalize(
                record["question"]
            )

            words = question.split()

            if len(words) >= 13:

                for i in range(len(words) - 12):

                    index.add(
                        " ".join(words[i:i+13])
                    )

    print("Protected 13-grams:", len(index))

    return index


def has_overlap(text, index):

    words = text.split()

    for i in range(len(words) - 12):

        phrase = " ".join(
            words[i:i+13]
        )

        if phrase in index:

            return True

    return False


# ============================================================
# 04 - Data collection
# ============================================================

def collect_documents(tokenizer, overlap_index):

    print("\nLoading FineMath-4+...")

    dataset = load_dataset(

        DATASET_ID,

        name=SUBSET,

        split="train",

        streaming=True
    )

    dataset = dataset.shuffle(

        seed=SEED,

        buffer_size=SHUFFLE_BUFFER
    )

    eos = tokenizer.eos_token_id

    assert eos is not None

    documents = []

    seen = set()

    seen_urls = set()

    rejected = Counter()

    scanned = 0

    collected = 0

    # Ayrı validation dokümanları ve sınır payı

    required = (
        TRAIN_TOKENS
        + VALID_TOKENS
        + 2 * MAX_LENGTH
    )

    with tqdm(

        total=required,

        desc="Accepted CPT tokens",

        unit="tok"

    ) as progress:

        for row in dataset:

            scanned += 1

            if row.get("int_score") != INT_SCORE:

                rejected["Score"] += 1
                continue

            if row.get("language") != "en":

                rejected["Language"] += 1
                continue

            if (
                (row.get("language_score") or 0)
                < MIN_LANGUAGE_SCORE
            ):

                rejected["Language_Score"] += 1
                continue

            text = (row.get("text") or "").strip()

            if not text:

                rejected["Empty"] += 1
                continue

            normalized = normalize(text)

            digest = hashlib.sha256(

                normalized.encode("utf-8")

            ).hexdigest()

            url = row.get("url") or ""

            if (
                digest in seen
                or (url and url in seen_urls)
            ):

                rejected["Duplicate"] += 1
                continue

            # Açık benchmark isimlerinin elenmesi

            if re.search(

                r"\b(gsm8k|aime)\b",

                normalized
            ):

                rejected["Benchmark_Mention"] += 1
                continue

            # Matematiksel içerik ön filtresi

            math_markers = [

                "=",
                "\\frac",
                "\\sqrt",
                "\\begin",
                "theorem",
                "proof",
                "equation",
                "solution",
                "calculate",
                "integral",
                "derivative"
            ]

            if not any(

                marker in normalized

                for marker in math_markers

            ):

                rejected["Low_Math_Content"] += 1
                continue

            if has_overlap(
                normalized,
                overlap_index
            ):

                rejected["Question_Overlap"] += 1
                continue

            ids = tokenizer.encode(

                text,

                add_special_tokens=False
            )

            if not MIN_LENGTH <= len(ids) <= MAX_LENGTH:

                rejected["Length"] += 1
                continue

            ids.append(eos)

            documents.append({

                "ids": ids,

                "url": url,

                "hash": digest,

                "score": float(row["score"]),

                "tokens": len(ids)
            })

            seen.add(digest)

            if url:

                seen_urls.add(url)

            collected += len(ids)

            progress.update(len(ids))

            if len(documents) % 100 == 0:

                progress.set_postfix({

                    "Documents": len(documents),

                    "Scanned": scanned
                })

            if collected >= required:

                break

    if collected < required:

        raise RuntimeError(
            "Insufficient accepted tokens."
        )

    print("\nScanned documents:", scanned)

    print("Accepted documents:", len(documents))

    print("Collected tokens:", collected)

    print("\nREJECTION STATISTICS")

    for reason, count in rejected.items():

        print(f"{reason:25s}: {count:,}")

    return documents, rejected, scanned


# ============================================================
# 05 - Document-level train validation split
# ============================================================

def create_splits(documents):

    rng = random.Random(SEED)

    rng.shuffle(documents)

    train_docs = []

    valid_docs = []

    valid_count = 0

    for document in documents:

        if valid_count < VALID_TOKENS:

            valid_docs.append(document)

            valid_count += document["tokens"]

        else:

            train_docs.append(document)

    train_hashes = {

        d["hash"] for d in train_docs
    }

    valid_hashes = {

        d["hash"] for d in valid_docs
    }

    assert not (
        train_hashes & valid_hashes
    )

    return train_docs, valid_docs


# ============================================================
# 06 - Token packing
# ============================================================

def pack_documents(documents, target_tokens):

    tokens = np.empty(

        target_tokens,

        dtype=np.int32
    )

    position = 0

    used_documents = []

    for document in documents:

        remaining = target_tokens - position

        if remaining == 0:

            break

        ids = document["ids"]

        length = min(
            remaining,
            len(ids)
        )

        tokens[
            position:position + length
        ] = ids[:length]

        position += length

        used_documents.append({

            "url": document["url"],

            "hash": document["hash"],

            "score": document["score"],

            "original_tokens": document["tokens"],

            "used_tokens": length
        })

    assert position == target_tokens

    return tokens, used_documents


# ============================================================
# 07 - Main
# ============================================================

def main():

    print("=" * 70)
    print("S03 - FINEMATH CPT DATASET")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    print("Tokenizer:", MODEL_ID)

    print("EOS token:", tokenizer.eos_token)

    print("EOS ID:", tokenizer.eos_token_id)

    overlap_index = build_overlap_index()

    documents, rejected, scanned = collect_documents(

        tokenizer,

        overlap_index
    )

    train_docs, valid_docs = create_splits(

        documents
    )

    train, train_info = pack_documents(

        train_docs,

        TRAIN_TOKENS
    )

    valid, valid_info = pack_documents(

        valid_docs,

        VALID_TOKENS
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    assert len(train) == TRAIN_TOKENS

    assert len(valid) == VALID_TOKENS

    assert int(train.min()) >= 0

    assert int(valid.min()) >= 0

    assert int(train.max()) < len(tokenizer)

    assert int(valid.max()) < len(tokenizer)

    assert not (

        {d["hash"] for d in train_info}

        & {d["hash"] for d in valid_info}
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    train_path = CPT_DIR / "train.npy"

    valid_path = CPT_DIR / "validation.npy"

    np.save(train_path, train)

    np.save(valid_path, valid)

    metadata = pd.concat([

        pd.DataFrame(train_info).assign(
            Split="Train"
        ),

        pd.DataFrame(valid_info).assign(
            Split="Validation"
        )

    ], ignore_index=True)

    metadata.to_csv(

        CPT_DIR / "documents.csv",

        index=False
    )

    summary = pd.DataFrame([

        {
            "Split": "Train",

            "Documents": len(train_info),

            "Tokens": len(train),

            "Full_Blocks": len(train) // BLOCK_SIZE,

            "Remaining_Tokens": len(train) % BLOCK_SIZE,

            "Mean_Score": np.mean([
                d["score"] for d in train_info
            ]),

            "Size_MiB": train.nbytes / 1024**2
        },

        {
            "Split": "Validation",

            "Documents": len(valid_info),

            "Tokens": len(valid),

            "Full_Blocks": len(valid) // BLOCK_SIZE,

            "Remaining_Tokens": len(valid) % BLOCK_SIZE,

            "Mean_Score": np.mean([
                d["score"] for d in valid_info
            ]),

            "Size_MiB": valid.nbytes / 1024**2
        }
    ])

    summary.to_csv(

        RESULTS_DIR / "cpt_summary.csv",

        index=False
    )

    manifest = {

        "dataset": DATASET_ID,

        "subset": SUBSET,

        "tokenizer": MODEL_ID,

        "seed": SEED,

        "block_size": BLOCK_SIZE,

        "int_score": INT_SCORE,

        "min_language_score": MIN_LANGUAGE_SCORE,

        "min_length": MIN_LENGTH,

        "max_length": MAX_LENGTH,

        "eos_token_id": tokenizer.eos_token_id,

        "train_tokens": len(train),

        "validation_tokens": len(valid),

        "train_documents": len(train_info),

        "validation_documents": len(valid_info),

        "train_sha256": sha256(train_path),

        "validation_sha256": sha256(valid_path),

        "scanned_documents": scanned,

        "rejected": dict(rejected)
    }

    with open(

        CPT_DIR / "manifest.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(
            manifest,
            f,
            indent=4
        )

    print("\n" + "=" * 70)

    print("CPT DATASET SUMMARY")

    print("=" * 70)

    print(summary.to_string(index=False))

    print("\nTrain SHA256:", manifest["train_sha256"])

    print("Valid SHA256:", manifest["validation_sha256"])

    print("\nCPT DATASET PREPARATION COMPLETED")


if __name__ == "__main__":

    main()
