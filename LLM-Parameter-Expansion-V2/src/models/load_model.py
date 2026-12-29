
# ============================================================
# Orijinal Modelin ve Tokenizer'ın Yüklenmesi
# ============================================================

import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)

from configs.model_config import (
    MODEL_ID,
    ORIGINAL_PARAMETERS
)


# ============================================================
# 1. Tokenizer'ın yüklenmesi
# ============================================================

def load_tokenizer(model_id=MODEL_ID):

    tokenizer = AutoTokenizer.from_pretrained(
        model_id
    )

    if tokenizer.pad_token_id is None:

        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


# ============================================================
# 2. Orijinal modelin yüklenmesi
# ============================================================

def load_original_model(
    model_id=MODEL_ID,
    dtype=torch.float32,
    device="cpu"
):

    print("Model yükleniyor:", model_id)

    model = AutoModelForCausalLM.from_pretrained(

        model_id,

        dtype=dtype,

        low_cpu_mem_usage=True
    )

    model = model.to(device)

    model.eval()

    # Parametre sayısının doğrulanması

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    if total_parameters != ORIGINAL_PARAMETERS:

        raise ValueError(
            f"Beklenmeyen parametre sayısı: "
            f"{total_parameters:,}"
        )

    print(
        f"Toplam parametre: {total_parameters:,}"
    )

    return model


# ============================================================
# 3. Embedding ve LM Head ağırlık paylaşımı kontrolü
# ============================================================

def check_weight_tying(model):

    embedding = model.get_input_embeddings().weight

    lm_head = model.get_output_embeddings().weight

    return {

        "Embedding_Shape":
            tuple(embedding.shape),

        "LM_Head_Shape":
            tuple(lm_head.shape),

        "Same_Parameter":
            embedding is lm_head,

        "Same_Memory":
            embedding.data_ptr() == lm_head.data_ptr()
    }
