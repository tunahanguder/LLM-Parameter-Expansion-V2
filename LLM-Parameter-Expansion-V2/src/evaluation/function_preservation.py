
# ============================================================
# Fonksiyon Koruma Metrikleri
# ============================================================

import torch
import torch.nn.functional as F
import math


@torch.no_grad()
def calculate_preservation_metrics(
    reference_logits,
    expanded_logits,
    top_k=10
):

    # Sayısal hassasiyet için FP64
    reference_logits = reference_logits.double()
    expanded_logits = expanded_logits.double()

    assert reference_logits.shape == expanded_logits.shape

    assert reference_logits.ndim == 1

    assert torch.isfinite(reference_logits).all()
    assert torch.isfinite(expanded_logits).all()

    # --------------------------------------------------------
    # 1. Logit farklılıkları
    # --------------------------------------------------------

    logit_diff = (
        reference_logits - expanded_logits
    ).abs()

    max_logit_diff = logit_diff.max().item()

    mean_logit_diff = logit_diff.mean().item()

    # --------------------------------------------------------
    # 2. Olasılık dağılımları
    # --------------------------------------------------------

    log_p = F.log_softmax(reference_logits, dim=-1)

    log_q = F.log_softmax(expanded_logits, dim=-1)

    p = log_p.exp()

    q = log_q.exp()

    max_probability_diff = (
        p - q
    ).abs().max().item()

    # --------------------------------------------------------
    # 3. KL Divergence
    # --------------------------------------------------------

    kl = torch.sum(
        p * (log_p - log_q)
    ).item()

    # --------------------------------------------------------
    # 4. Jensen-Shannon Divergence
    # --------------------------------------------------------

    log_m = torch.logaddexp(
        log_p,
        log_q
    ) - math.log(2)

    js = 0.5 * (

        torch.sum(p * (log_p - log_m))

        +

        torch.sum(q * (log_q - log_m))

    ).item()

    # --------------------------------------------------------
    # 5. Entropi
    # --------------------------------------------------------

    entropy_p = -torch.sum(p * log_p).item()

    entropy_q = -torch.sum(q * log_q).item()

    # --------------------------------------------------------
    # 6. Top-1 karşılaştırması
    # --------------------------------------------------------

    top1_p = torch.argmax(p).item()

    top1_q = torch.argmax(q).item()

    top1_agreement = int(top1_p == top1_q)

    # --------------------------------------------------------
    # 7. Top-K karşılaştırması
    # --------------------------------------------------------

    topk_p = set(
        torch.topk(p, top_k).indices.tolist()
    )

    topk_q = set(
        torch.topk(q, top_k).indices.tolist()
    )

    topk_overlap = len(
        topk_p.intersection(topk_q)
    ) / top_k

    return {

        "Max_Logit_Diff": max_logit_diff,

        "Mean_Logit_Diff": mean_logit_diff,

        "Max_Probability_Diff": max_probability_diff,

        "KL_Divergence": kl,

        "JS_Divergence": js,

        "Original_Entropy": entropy_p,

        "Expanded_Entropy": entropy_q,

        "Entropy_Difference":
            abs(entropy_p - entropy_q),

        "Top1_Agreement": top1_agreement,

        "Top10_Overlap": topk_overlap
    }
