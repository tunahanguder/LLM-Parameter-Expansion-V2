
# ============================================================
# M02 - Pertürbasyonlu Genişlik Artırımı
# ============================================================

import torch
import torch.nn as nn

from configs.model_config import SEED

from configs.expansion_config import (
    TARGET_WIDTH,
    PERTURBATION_ALPHA
)


# ============================================================
# 1. Nöronların kopya sayılarını belirle
# ============================================================

def create_replication_counts(
    original_width,
    target_width,
    generator
):

    base_count = target_width // original_width

    remaining = target_width % original_width

    counts = torch.full(
        (original_width,),
        base_count,
        dtype=torch.long
    )

    indices = torch.randperm(
        original_width,
        generator=generator
    )

    counts[indices[:remaining]] += 1

    assert counts.sum().item() == target_width

    return counts


# ============================================================
# 2. Toplamı sıfır olan pertürbasyonları oluştur
# ============================================================

def create_perturbation(
    original_weight,
    copies,
    alpha,
    generator
):

    # Boyut: (kopya, hidden_size, nöron)
    noise = torch.randn(
        (copies, *original_weight.shape),
        generator=generator,
        dtype=torch.float32
    ).to(original_weight.device)

    # Kopyalar arasındaki ortalamayı çıkar
    noise -= noise.mean(dim=0, keepdim=True)

    # Simetrik başlangıç matrisinin toplam normu
    symmetric_norm = (
        torch.norm(original_weight.float())
        / copies ** 0.5
    )

    # Pertürbasyon şiddetini ayarla
    target_norm = 2 * alpha * symmetric_norm

    noise *= target_norm / (
        torch.norm(noise) + 1e-12
    )

    return noise


# ============================================================
# 3. Tek bir MLP katmanını genişlet
# ============================================================

@torch.no_grad()
def expand_mlp(mlp, target_width, alpha, generator):

    gate = mlp.gate_proj
    up = mlp.up_proj
    down = mlp.down_proj

    original_width = gate.out_features

    hidden_size = gate.in_features

    device = gate.weight.device
    dtype = gate.weight.dtype

    counts = create_replication_counts(
        original_width,
        target_width,
        generator
    )

    # Yeni ağırlık matrisleri
    new_gate = torch.empty(
        target_width, hidden_size,
        device=device, dtype=dtype
    )

    new_up = torch.empty_like(new_gate)

    new_down = torch.empty(
        hidden_size, target_width,
        device=device, dtype=dtype
    )

    position = 0

    max_sum_error = 0.0

    # Üç ve dört kopyalı nöronları ayrı işle
    for copies in sorted(counts.unique().tolist()):

        indices = torch.where(
            counts == copies
        )[0].to(device)

        group_size = indices.numel()

        original_gate = gate.weight[:, :].index_select(
            0, indices
        )

        original_up = up.weight.index_select(
            0, indices
        )

        original_down = down.weight.index_select(
            1, indices
        )

        # Toplamı sıfır olan pertürbasyonlar
        noise = create_perturbation(
            original_down,
            copies,
            alpha,
            generator
        )

        down_sum = torch.zeros_like(
            original_down,
            dtype=torch.float32
        )

        for copy_id in range(copies):

            end = position + group_size

            # Gate ve Up doğrudan kopyalanır
            new_gate[position:end].copy_(original_gate)

            new_up[position:end].copy_(original_up)

            # Down ağırlıkları paylaştırılır
            expanded_down = (
                original_down.float() / copies
                + noise[copy_id]
            )

            new_down[:, position:end].copy_(
                expanded_down
            )

            down_sum += new_down[
                :, position:end
            ].float()

            position = end

        error = (
            down_sum - original_down.float()
        ).abs().max().item()

        max_sum_error = max(max_sum_error, error)

        del noise

    assert position == target_width

    # Yeni ağırlıkları modele aktar
    gate.weight = nn.Parameter(new_gate)
    up.weight = nn.Parameter(new_up)
    down.weight = nn.Parameter(new_down)

    gate.out_features = target_width
    up.out_features = target_width
    down.in_features = target_width

    mlp.intermediate_size = target_width

    return {

        "Original_Width": original_width,

        "Expanded_Width": target_width,

        "Three_Copies":
            int((counts == 3).sum()),

        "Four_Copies":
            int((counts == 4).sum()),

        "Max_Sum_Error": max_sum_error
    }


# ============================================================
# 4. Bütün Transformer bloklarını genişlet
# ============================================================

@torch.no_grad()
def expand_width(
    model,
    target_width=TARGET_WIDTH,
    alpha=PERTURBATION_ALPHA,
    seed=SEED
):

    generator = torch.Generator(device="cpu")

    generator.manual_seed(seed)

    results = []

    for index, layer in enumerate(model.model.layers):

        result = expand_mlp(
            layer.mlp,
            target_width,
            alpha,
            generator
        )

        result["Layer"] = index

        results.append(result)

        print(
            f"Layer {index + 1:02d}/24 | "
            f"Error: {result['Max_Sum_Error']:.3e}"
        )

    model.config.intermediate_size = target_width

    model.model.config = model.config

    model.eval()

    return model, results
