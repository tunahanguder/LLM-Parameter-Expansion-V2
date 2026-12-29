
# ============================================================
# M01 - Derinlik Artırımı
# ============================================================

import copy
import torch
import torch.nn as nn

from configs.expansion_config import TARGET_DEPTH


# ============================================================
# 1. Residual çıkışlarının sıfırlanması
# ============================================================

@torch.no_grad()
def zero_residual_outputs(layer):

    # Full Attention
    if hasattr(layer, "self_attn"):

        projection = layer.self_attn.o_proj

    # Linear Attention
    elif hasattr(layer, "linear_attn"):

        projection = layer.linear_attn.out_proj

    else:

        raise ValueError(
            "Attention çıkış katmanı bulunamadı."
        )

    projection.weight.zero_()

    if projection.bias is not None:
        projection.bias.zero_()

    # MLP çıkışı
    layer.mlp.down_proj.weight.zero_()

    if layer.mlp.down_proj.bias is not None:
        layer.mlp.down_proj.bias.zero_()

    return layer


# ============================================================
# 2. Katman indekslerinin güncellenmesi
# ============================================================

def update_layer_index(layer, index):

    for module in layer.modules():

        if hasattr(module, "layer_idx"):

            module.layer_idx = index


# ============================================================
# 3. Derinlik artırımı
# ============================================================

def expand_depth(model):

    original_layers = list(model.model.layers)

    original_types = list(model.config.layer_types)

    original_depth = len(original_layers)

    group_size = 4

    if original_depth != 24 or TARGET_DEPTH != 60:

        raise ValueError(
            "Bu yerleşim 24 -> 60 blok için tasarlandı."
        )

    # Her orijinal grubun ardından eklenecek grup sayısı

    extra_groups = [1, 2, 1, 2, 1, 2]

    expanded_layers = []

    expanded_types = []

    mapping = []

    for group_id, extra_count in enumerate(extra_groups):

        start = group_id * group_size

        end = start + group_size

        source_layers = original_layers[start:end]

        source_types = original_types[start:end]

        # Orijinal blokları koru

        for offset, layer in enumerate(source_layers):

            mapping.append({

                "Target_Layer": len(expanded_layers),

                "Source_Layer": start + offset,

                "Layer_Type": source_types[offset],

                "New_Layer": False
            })

            expanded_layers.append(layer)

            expanded_types.append(
                source_types[offset]
            )

        # Yeni blokları oluştur

        for _ in range(extra_count):

            for offset, layer in enumerate(source_layers):

                new_layer = copy.deepcopy(layer)

                new_layer = zero_residual_outputs(
                    new_layer
                )

                mapping.append({

                    "Target_Layer": len(expanded_layers),

                    "Source_Layer": start + offset,

                    "Layer_Type": source_types[offset],

                    "New_Layer": True
                })

                expanded_layers.append(new_layer)

                expanded_types.append(
                    source_types[offset]
                )

    # Yeni mimariyi modele aktar

    model.model.layers = nn.ModuleList(
        expanded_layers
    )

    model.config.num_hidden_layers = TARGET_DEPTH

    model.config.layer_types = expanded_types

    model.model.config = model.config

    # Yeni indeksleri ve konfigürasyonları ata

    for index, layer in enumerate(model.model.layers):

        update_layer_index(layer, index)

        for module in layer.modules():

            if hasattr(module, "config"):

                module.config = model.config

    # Mimari kontrolleri

    assert len(model.model.layers) == TARGET_DEPTH

    assert expanded_types.count(
        "linear_attention"
    ) == 45

    assert expanded_types.count(
        "full_attention"
    ) == 15

    model.eval()

    return model, mapping
