
# ============================================================
# Veri Seti Konfigürasyonu
# ============================================================

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SEED = 42


# ============================================================
# 01 - Dizinler
# ============================================================

DATA_DIR = ROOT / "data"

CPT_DIR = DATA_DIR / "cpt"

SFT_DIR = DATA_DIR / "sft"

EVALUATION_DIR = DATA_DIR / "evaluation"

RESULTS_DIR = ROOT / "results" / "data"


# ============================================================
# 02 - Continued Pre-training
# ============================================================

CPT_DATASET = "HuggingFaceTB/finemath"

CPT_SUBSET = "finemath-4plus"

CPT_TRAIN_TOKENS = 10_000_000

CPT_VALIDATION_TOKENS = 100_000

CPT_SEQUENCE_LENGTH = 1024

CPT_SHUFFLE_BUFFER = 5000


# ============================================================
# 03 - Supervised Fine-Tuning
# ============================================================

SFT_DATASET = "nvidia/OpenMathInstruct-2"

SFT_TRAIN_SIZE = 5000

SFT_VALIDATION_SIZE = 400

SFT_MAX_LENGTH = 4096

SFT_THINKING = False

SFT_SHUFFLE_BUFFER = 10000

SFT_SOLUTIONS_PER_QUESTION = 1


# ============================================================
# 04 - Evaluation
# ============================================================

EVALUATION_FILE = (
    EVALUATION_DIR / "evaluation_1939.jsonl"
)

EVALUATION_SIZE = 1939

MAX_NEW_TOKENS = 4096


# ============================================================
# 05 - Instruction
# ============================================================

INSTRUCTION = (
    "Solve the following mathematical problem step by step. "
    "Explain the necessary calculations and put your final "
    "answer in \\boxed{}.\n\n"
)


# ============================================================
# 06 - Dataset Inspection
# ============================================================

INSPECTION_SIZE = 1000
