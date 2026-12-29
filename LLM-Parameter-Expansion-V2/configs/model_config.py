
# ============================================================
# Original Model Configuration
# ============================================================

MODEL_ID = "Qwen/Qwen3.5-0.8B"

SEED = 42

# Architecture

VOCAB_SIZE = 248320

HIDDEN_SIZE = 1024

INTERMEDIATE_SIZE = 3584

NUM_LAYERS = 24

# Attention

NUM_ATTENTION_HEADS = 8

NUM_KEY_VALUE_HEADS = 2

HEAD_DIM = 256

FULL_ATTENTION_INTERVAL = 4

# Linear Attention

LINEAR_NUM_KEY_HEADS = 16

LINEAR_NUM_VALUE_HEADS = 16

LINEAR_KEY_HEAD_DIM = 128

LINEAR_VALUE_HEAD_DIM = 128

# Parameters

ORIGINAL_PARAMETERS = 752_393_024

TARGET_PARAMETERS = 2 * ORIGINAL_PARAMETERS

# Numerical settings

RMS_NORM_EPS = 1e-6
