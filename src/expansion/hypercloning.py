
# ============================================================
# M03 - Simetrik HyperCloning
# M04 - Pertürbasyonlu HyperCloning
# ============================================================

import torch
import torch.nn as nn

from configs.model_config import SEED

from configs.expansion_config import (
    TARGET_HIDDEN_SIZE,
    PERTURBATION_ALPHA
)


# ============================================================
# 1. Giriş boyutunun genişletilmesi
# ============================================================

@torch.no_grad()
def expand_input(
    linear,
    perturbation,
    alpha,
    generator
):

    weight = linear.weight.detach()

    new_weight = torch.empty(

        weight.shape[0],
        weight.shape[1] * 2,

        dtype=weight.dtype,
        device=weight.device
    )

    first, second = new_weight.chunk(2, dim=1)

    if perturbation:

        noise = torch.randn(
            weight.shape,
            generator=generator,
            dtype=torch.float32
        ).to(weight.device)

        noise *= (
            alpha
            * torch.norm(weight.float())
            / (torch.norm(noise) + 1e-12)
        )

        first.copy_(0.5 * weight + noise)

        second.copy_(0.5 * weight - noise)

        del noise

    else:

        first.copy_(0.5 * weight)

        second.copy_(0.5 * weight)

    # Fonksiyon koruma için ağırlık toplamı kontrolü

    max_error = (
        first + second - weight
    ).abs().max().item()

    linear.weight = nn.Parameter(new_weight)

    linear.in_features *= 2

    return max_error


# ============================================================
# 2. Çıkış boyutunun genişletilmesi
# ============================================================

@torch.no_grad()
def expand_output(linear):

    weight = linear.weight.detach()

    new_weight = torch.cat(
        [weight, weight],
        dim=0
    )

    linear.weight = nn.Parameter(new_weight)

    if linear.bias is not None:

        bias = linear.bias.detach()

        linear.bias = nn.Parameter(
            torch.cat([bias, bias], dim=0)
        )

    linear.out_features *= 2


# ============================================================
# 3. RMSNorm genişletme
# ============================================================

@torch.no_grad()
def expand_rmsnorm(norm, final=False):

    weight = norm.weight.detach()

    # Qwen3.5 etkin ölçek = 1 + weight
    if final:

        weight = (weight - 1.0) / 2.0

    new_weight = torch.cat(
        [weight, weight],
        dim=0
    )

    norm.weight = nn.Parameter(new_weight)


# ============================================================
# 4. Embedding ve LM Head genişletme
# ============================================================

@torch.no_grad()
def expand_embedding(model):

    embedding = model.get_input_embeddings()

    lm_head = model.get_output_embeddings()

    assert embedding.weight is lm_head.weight

    original_weight = embedding.weight.detach()

    new_weight = torch.cat(
        [original_weight, original_weight],
        dim=1
    )

    embedding.weight = nn.Parameter(new_weight)

    embedding.embedding_dim = TARGET_HIDDEN_SIZE

    # Weight tying korunuyor

    lm_head.weight = embedding.weight

    lm_head.in_features = TARGET_HIDDEN_SIZE

    assert embedding.weight is lm_head.weight


# ============================================================
# 5. Transformer bloğunun genişletilmesi
# ============================================================

@torch.no_grad()
def expand_decoder_layer(
    layer,
    perturbation,
    alpha,
    generator
):

    errors = []

    # Linear Attention

    if hasattr(layer, "linear_attn"):

        attention = layer.linear_attn

        input_projections = [

            attention.in_proj_qkv,

            attention.in_proj_z,

            attention.in_proj_a,

            attention.in_proj_b
        ]

        output_projection = attention.out_proj

        attention_type = "linear_attention"

    # Full Attention

    elif hasattr(layer, "self_attn"):

        attention = layer.self_attn

        input_projections = [

            attention.q_proj,

            attention.k_proj,

            attention.v_proj
        ]

        output_projection = attention.o_proj

        attention_type = "full_attention"

    else:

        raise ValueError(
            "Attention türü belirlenemedi."
        )

    # MLP giriş projeksiyonları

    input_projections.extend([

        layer.mlp.gate_proj,

        layer.mlp.up_proj
    ])

    # Giriş boyutlarını genişlet

    for projection in input_projections:

        error = expand_input(

            projection,

            perturbation,

            alpha,

            generator
        )

        errors.append(error)

    # Çıkış boyutlarını genişlet

    expand_output(output_projection)

    expand_output(layer.mlp.down_proj)

    # Normalizasyon katmanları

    expand_rmsnorm(
        layer.input_layernorm
    )

    expand_rmsnorm(
        layer.post_attention_layernorm
    )

    # Modül boyut bilgilerini güncelle

    for module in [layer, attention, layer.mlp]:

        if hasattr(module, "hidden_size"):

            module.hidden_size = TARGET_HIDDEN_SIZE

    return {

        "Attention_Type": attention_type,

        "Expanded_Input_Projections":
            len(input_projections),

        "Max_Sum_Error": max(errors)
    }


# ============================================================
# 6. Bütün modelin genişletilmesi
# ============================================================

@torch.no_grad()
def expand_hyperclone(
    model,
    perturbation=False,
    alpha=PERTURBATION_ALPHA,
    seed=SEED
):

    original_hidden = model.config.hidden_size

    assert TARGET_HIDDEN_SIZE == 2 * original_hidden

    generator = torch.Generator(device="cpu")

    generator.manual_seed(seed)

    results = []

    # Büyük geçici bellek ihtiyacını azaltmak için
    # embedding önce genişletiliyor.

    expand_embedding(model)

    # Transformer blokları

    for index, layer in enumerate(model.model.layers):

        result = expand_decoder_layer(

            layer,

            perturbation,

            alpha,

            generator
        )

        result["Layer"] = index

        result["Perturbation"] = perturbation

        results.append(result)

        print(
            f"Layer {index + 1:02d}/24 | "
            f"{result['Attention_Type']:<18} | "
            f"Error: {result['Max_Sum_Error']:.3e}"
        )

    # Final RMSNorm

    expand_rmsnorm(

        model.model.norm,

        final=True
    )

    # Konfigürasyon güncelleme

    model.config.hidden_size = TARGET_HIDDEN_SIZE

    model.model.config = model.config

    if hasattr(model.model, "hidden_size"):

        model.model.hidden_size = TARGET_HIDDEN_SIZE

    # Son kontroller

    assert (
        model.get_input_embeddings().weight
        is model.get_output_embeddings().weight
    )

    assert model.model.norm.weight.shape[0] == 2048

    model.eval()

    return model, results
