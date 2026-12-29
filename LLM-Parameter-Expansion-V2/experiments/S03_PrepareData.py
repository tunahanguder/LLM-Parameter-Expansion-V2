
# ============================================================
# S03 - Eğitim Veri Setlerinin Hazırlanması
# LLM Parameter Expansion V2
# ============================================================

import hashlib
import json
import random
import re
import unicodedata

from pathlib import Path
from fractions import Fraction
from collections import Counter

import pandas as pd

from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm.auto import tqdm


# ============================================================
# 01 - Konfigürasyon
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SFT_DIR = ROOT / "data" / "sft"

RESULTS_DIR = ROOT / "results" / "data"

EVALUATION_FILE = (
    ROOT
    / "data"
    / "evaluation"
    / "evaluation_1939.jsonl"
)

SFT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "Qwen/Qwen3.5-0.8B"

DATASET_ID = "nvidia/OpenMathInstruct-2"

DATASET_SPLIT = "train"

TEACHER = "Llama-3.1-405B-Instruct"

SEED = 42

MAX_LENGTH = 4096

SHUFFLE_BUFFER = 10_000

TRAIN_SIZES = {

    "gsm8k": 1250,

    "augmented_gsm8k": 1250,

    "math": 1250,

    "augmented_math": 1250
}

VALID_SIZES = {

    "gsm8k": 100,

    "augmented_gsm8k": 100,

    "math": 100,

    "augmented_math": 100
}

INSTRUCTION = (
    "Solve the following mathematical problem step by step. "
    "Explain the necessary calculations and put your final "
    "answer in \\boxed{}.\n\n"
)


# ============================================================
# 02 - Dosya işlemleri
# ============================================================

def read_jsonl(path):

    with open(path, "r", encoding="utf-8") as f:

        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def calculate_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def save_jsonl(records, path):

    temp_path = path.with_suffix(".jsonl.tmp")

    with open(
        temp_path,
        "w",
        encoding="utf-8"
    ) as f:

        for record in records:

            line = json.dumps(
                record,
                ensure_ascii=False
            )

            f.write(line + "\n")

    temp_path.replace(path)

    digest = calculate_hash(path)

    print("\nSaved:", path)
    print("SHA256:", digest)

    return digest


# ============================================================
# 03 - Soru normalizasyonu
# ============================================================

def normalize_question(text):

    text = unicodedata.normalize(
        "NFKC",
        str(text)
    )

    text = text.casefold()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# 04 - Boxed cevap çıkarma
# ============================================================

def extract_boxed(text):

    if not text:
        return None

    matches = list(
        re.finditer(
            r"\\boxed\s*\{",
            text
        )
    )

    if not matches:
        return None

    start = matches[-1].end()

    depth = 1

    for i in range(start, len(text)):

        if text[i] == "{":

            depth += 1

        elif text[i] == "}":

            depth -= 1

            if depth == 0:

                return text[start:i].strip()

    return None


# ============================================================
# 05 - Cevap normalizasyonu
# ============================================================

def normalize_answer(answer):

    if answer is None:
        return None

    answer = str(answer).strip()

    boxed = extract_boxed(answer)

    if boxed is not None:

        answer = boxed

    answer = answer.strip("$").strip()

    answer = answer.replace("\\dfrac", "\\frac")

    answer = answer.replace("\\cfrac", "\\frac")

    answer = answer.replace("\\left", "")

    answer = answer.replace("\\right", "")

    answer = answer.replace("\\,", "")

    answer = answer.replace("\\!", "")

    answer = answer.replace("−", "-")

    answer = re.sub(
        r"\s+",
        "",
        answer
    )

    return answer


def numeric_value(answer):

    if not answer:
        return None

    pattern = (
        r"([+-]?)"
        r"\\frac"
        r"\{([+-]?\d+)\}"
        r"\{([+-]?\d+)\}"
    )

    match = re.fullmatch(
        pattern,
        answer
    )

    try:

        if match:

            sign = (
                -1 if match.group(1) == "-"
                else 1
            )

            numerator = int(match.group(2))

            denominator = int(match.group(3))

            return sign * Fraction(
                numerator,
                denominator
            )

        if re.fullmatch(
            r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?",
            answer
        ):

            answer = answer.replace(",", "")

        if not re.fullmatch(
            r"[+-]?(?:\d+(?:\.\d*)?|\.\d+|\d+/\d+)",
            answer
        ):

            return None

        return Fraction(answer)

    except (ValueError, ZeroDivisionError):

        return None


def verify_answer(predicted, expected):

    predicted = normalize_answer(predicted)

    expected = normalize_answer(expected)

    if not predicted or not expected:

        return False

    if predicted == expected:

        return True

    a = numeric_value(predicted)

    b = numeric_value(expected)

    if a is not None and b is not None:

        return a == b

    return False


# ============================================================
# 06 - Cevap doğrulama testleri
# ============================================================

def test_answer_functions():

    assert extract_boxed(
        r"Final answer: \boxed{42}"
    ) == "42"

    assert extract_boxed(
        r"\boxed{\frac{4}{5}}"
    ) == r"\frac{4}{5}"

    assert verify_answer(
        r"\frac{4}{5}",
        "0.8"
    )

    assert verify_answer(
        "25/16",
        r"\cfrac{25}{16}"
    )

    assert verify_answer(
        "6.00",
        "6"
    )

    assert verify_answer(
        "65,960",
        "65960"
    )

    assert not verify_answer(
        "21",
        "48"
    )

    assert not verify_answer(
        None,
        "42"
    )

    print("Answer verification tests PASSED.")


# ============================================================
# 07 - SFT tokenizasyonu
# ============================================================

def encode_sft(row, tokenizer):

    question = row["problem"].strip()

    solution = row["generated_solution"].strip()

    messages = [

        {
            "role": "user",
            "content": INSTRUCTION + question
        },

        {
            "role": "assistant",
            "content": solution
        }
    ]

    # Sadece kullanıcı mesajı ve assistant başlangıcı

    prompt_text = tokenizer.apply_chat_template(

        messages[:1],

        tokenize=False,

        add_generation_prompt=True,

        enable_thinking=False
    )

    # Tam eğitim örneği

    full_text = tokenizer.apply_chat_template(

        messages,

        tokenize=False,

        add_generation_prompt=False,

        enable_thinking=False
    )

    prompt_ids = tokenizer.encode(

        prompt_text,

        add_special_tokens=False
    )

    input_ids = tokenizer.encode(

        full_text,

        add_special_tokens=False
    )

    if len(input_ids) > MAX_LENGTH:

        return None

    # Prefix doğrulaması

    if input_ids[:len(prompt_ids)] != prompt_ids:

        raise ValueError(
            "Chat template prefix mismatch."
        )

    # Assistant-only loss

    labels = input_ids.copy()

    labels[:len(prompt_ids)] = (
        [-100] * len(prompt_ids)
    )

    supervised_tokens = sum(

        token != -100

        for token in labels
    )

    assert supervised_tokens > 0

    assert len(labels) == len(input_ids)

    # Benzersiz soru kimliği

    question_id = hashlib.sha256(

        normalize_question(question).encode(
            "utf-8"
        )

    ).hexdigest()[:20]

    return {

        "question_id": question_id,

        "dataset": row["problem_source"],

        "teacher": TEACHER,

        "question": question,

        "solution": solution,

        "reference_answer": row["expected_answer"],

        "messages": messages,

        "input_ids": input_ids,

        "labels": labels,

        "prompt_tokens": len(prompt_ids),

        "total_tokens": len(input_ids),

        "supervised_tokens": supervised_tokens
    }


# ============================================================
# 08 - Test veri setinin yüklenmesi
# ============================================================

def load_test_questions():

    if not EVALUATION_FILE.exists():

        raise FileNotFoundError(
            str(EVALUATION_FILE)
        )

    evaluation = read_jsonl(
        EVALUATION_FILE
    )

    assert len(evaluation) == 1939

    questions = {

        normalize_question(row["question"])

        for row in evaluation
    }

    print("Test samples:", len(evaluation))

    print("Unique test questions:", len(questions))

    return questions


# ============================================================
# 09 - Öğretmen çözümlerinin seçilmesi
# ============================================================

def collect_samples(tokenizer, test_questions):

    print("\nLoading OpenMathInstruct-2...")

    dataset = load_dataset(

        DATASET_ID,

        split=DATASET_SPLIT,

        streaming=True
    )

    dataset = dataset.shuffle(

        seed=SEED,

        buffer_size=SHUFFLE_BUFFER
    )

    targets = {

        source: TRAIN_SIZES[source] + VALID_SIZES[source]

        for source in TRAIN_SIZES
    }

    pools = {

        source: []

        for source in targets
    }

    seen = set()

    rejected = Counter()

    scanned = 0

    accepted = 0

    required = sum(targets.values())

    print("\nRequired samples:", required)

    print("Target distribution:", targets)

    with tqdm(

        total=required,

        desc="Accepted samples"

    ) as progress:

        for row in dataset:

            scanned += 1

            source = row.get("problem_source")

            if source not in pools:

                rejected["Unknown_Source"] += 1

                continue

            if len(pools[source]) >= targets[source]:

                rejected["Source_Quota_Filled"] += 1

                continue

            question = (
                row.get("problem") or ""
            ).strip()

            solution = (
                row.get("generated_solution") or ""
            ).strip()

            expected = (
                row.get("expected_answer") or ""
            ).strip()

            # Eksik veri kontrolü

            if not question or not solution or not expected:

                rejected["Missing_Content"] += 1

                continue

            normalized = normalize_question(
                question
            )

            # Test örtüşmesi

            if normalized in test_questions:

                rejected["Test_Overlap"] += 1

                continue

            # Tekrar kontrolü

            if normalized in seen:

                rejected["Duplicate"] += 1

                continue

            # Thinking kontrolü

            if (
                "<think>" in solution
                or "</think>" in solution
            ):

                rejected["Thinking_Tag"] += 1

                continue

            # Nihai cevap kontrolü

            predicted = extract_boxed(solution)

            if predicted is None:

                rejected["Missing_Boxed"] += 1

                continue

            if not verify_answer(
                predicted,
                expected
            ):

                rejected["Answer_Mismatch"] += 1

                continue

            # Tokenizasyon

            encoded = encode_sft(
                row,
                tokenizer
            )

            if encoded is None:

                rejected["Token_Overflow"] += 1

                continue

            # Kabul

            pools[source].append(encoded)

            seen.add(normalized)

            accepted += 1

            progress.update(1)

            if accepted % 250 == 0:

                progress.set_postfix({

                    "GSM": len(pools["gsm8k"]),

                    "A_GSM": len(
                        pools["augmented_gsm8k"]
                    ),

                    "MATH": len(pools["math"]),

                    "A_MATH": len(
                        pools["augmented_math"]
                    ),

                    "Scanned": scanned
                })

            if accepted == required:

                break

    print("\n" + "=" * 65)

    print("SAMPLING RESULTS")

    print("=" * 65)

    print("Scanned :", scanned)

    print("Accepted:", accepted)

    for source in pools:

        print(
            f"{source:25s}",
            len(pools[source])
        )

        if len(pools[source]) != targets[source]:

            raise RuntimeError(
                f"Insufficient samples: {source}"
            )

    print("\nREJECTION STATISTICS")

    for reason, count in rejected.items():

        print(f"{reason:25s}: {count:,}")

    return pools, rejected, scanned


# ============================================================
# 10 - Eğitim ve validation ayrımı
# ============================================================

def split_dataset(pools):

    rng = random.Random(SEED)

    train = []

    validation = []

    for source in TRAIN_SIZES:

        samples = pools[source]

        rng.shuffle(samples)

        n_train = TRAIN_SIZES[source]

        train.extend(
            samples[:n_train]
        )

        validation.extend(
            samples[n_train:]
        )

    rng.shuffle(train)

    rng.shuffle(validation)

    return train, validation


# ============================================================
# 11 - Veri bütünlüğü kontrolü
# ============================================================

def validate_dataset(
    train,
    validation,
    test_questions
):

    print("\n" + "=" * 65)

    print("DATASET VALIDATION")

    print("=" * 65)

    train_questions = {

        normalize_question(r["question"])

        for r in train
    }

    valid_questions = {

        normalize_question(r["question"])

        for r in validation
    }

    assert len(train) == 5000

    assert len(validation) == 400

    assert len(train_questions) == 5000

    assert len(valid_questions) == 400

    assert not (
        train_questions & valid_questions
    )

    assert not (
        train_questions & test_questions
    )

    assert not (
        valid_questions & test_questions
    )

    assert Counter(
        r["dataset"] for r in train
    ) == Counter(TRAIN_SIZES)

    assert Counter(
        r["dataset"] for r in validation
    ) == Counter(VALID_SIZES)

    for record in train + validation:

        ids = record["input_ids"]

        labels = record["labels"]

        prefix = record["prompt_tokens"]

        assert len(ids) == len(labels)

        assert len(ids) <= MAX_LENGTH

        assert record["supervised_tokens"] > 0

        assert record["teacher"] == TEACHER

        assert all(
            token == -100
            for token in labels[:prefix]
        )

        assert labels[prefix:] == ids[prefix:]

        assert verify_answer(

            extract_boxed(record["solution"]),

            record["reference_answer"]
        )

    print("[OK] Training samples: 5000")

    print("[OK] Validation samples: 400")

    print("[OK] Unique questions")

    print("[OK] Source distribution")

    print("[OK] No normalized exact test overlap")

    print("[OK] Teacher solutions")

    print("[OK] Answer-reference consistency")

    print("[OK] Token lengths")

    print("[OK] Assistant-only loss masking")

    print("\nDataset validation PASSED.")


# ============================================================
# 12 - İstatistiksel analiz
# ============================================================

def create_summary(train, validation):

    frames = []

    for split, records in [

        ("Train", train),

        ("Validation", validation)
    ]:

        frame = pd.DataFrame([

            {

                "Split": split,

                "Dataset": r["dataset"],

                "Question_ID": r["question_id"],

                "Total_Tokens": r["total_tokens"],

                "Prompt_Tokens": r["prompt_tokens"],

                "Supervised_Tokens": r["supervised_tokens"]
            }

            for r in records

        ])

        frames.append(frame)

    df = pd.concat(

        frames,

        ignore_index=True
    )

    summary = df.groupby(

        ["Split", "Dataset"]

    ).agg(

        Samples=("Question_ID", "count"),

        Total_Tokens=("Total_Tokens", "sum"),

        Mean_Tokens=("Total_Tokens", "mean"),

        Max_Tokens=("Total_Tokens", "max"),

        Supervised_Tokens=(
            "Supervised_Tokens",
            "sum"
        ),

        Mean_Supervised=(
            "Supervised_Tokens",
            "mean"
        )

    ).reset_index()

    summary.to_csv(

        RESULTS_DIR / "sft_summary.csv",

        index=False
    )

    print("\n" + "=" * 65)

    print("SFT DATASET SUMMARY")

    print("=" * 65)

    print(
        summary.round(2).to_string(index=False)
    )

    totals = summary.groupby("Split")[[

        "Samples",

        "Total_Tokens",

        "Supervised_Tokens"

    ]].sum()

    print("\nTOTALS")

    print(totals.to_string())

    return summary


# ============================================================
# 13 - SFT hazırlama
# ============================================================

def prepare_sft():

    print("=" * 70)

    print("S03 - OPENMATHINSTRUCT-2 SFT PREPARATION")

    print("=" * 70)

    print("Teacher:", TEACHER)

    print("Tokenizer:", MODEL_ID)

    print("Seed:", SEED)

    print("Max length:", MAX_LENGTH)

    # Cevap fonksiyonlarının test edilmesi

    test_answer_functions()

    # Test soruları

    test_questions = load_test_questions()

    # Tokenizer

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    # Veri toplama

    pools, rejected, scanned = collect_samples(

        tokenizer,

        test_questions
    )

    # Train-validation ayrımı

    train, validation = split_dataset(
        pools
    )

    # Doğrulama

    validate_dataset(

        train,

        validation,

        test_questions
    )

    # Kayıt

    train_hash = save_jsonl(

        train,

        SFT_DIR / "train.jsonl"
    )

    valid_hash = save_jsonl(

        validation,

        SFT_DIR / "validation.jsonl"
    )

    # İstatistikler

    create_summary(
        train,
        validation
    )

    # Manifest

    manifest = {

        "dataset": DATASET_ID,

        "split": DATASET_SPLIT,

        "teacher": TEACHER,

        "tokenizer": MODEL_ID,

        "seed": SEED,

        "max_length": MAX_LENGTH,

        "thinking": False,

        "train_samples": len(train),

        "validation_samples": len(validation),

        "train_distribution": TRAIN_SIZES,

        "validation_distribution": VALID_SIZES,

        "train_sha256": train_hash,

        "validation_sha256": valid_hash,

        "evaluation_sha256": calculate_hash(
            EVALUATION_FILE
        ),

        "scanned_samples": scanned,

        "rejected": dict(rejected)
    }

    with open(

        SFT_DIR / "manifest.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            manifest,

            f,

            indent=4,

            ensure_ascii=False
        )

    print("\n" + "=" * 70)

    print("SFT DATASET PREPARATION COMPLETED")

    print("=" * 70)


# ============================================================
# 14 - Main
# ============================================================

if __name__ == "__main__":

    prepare_sft()
