
# ============================================================
# Model Genişletme Yöntemlerinin Yönetimi
# ============================================================

from configs.experiment_config import MODELS

from configs.expansion_config import PERTURBATION_ALPHA

from src.expansion.depth_expansion import expand_depth

from src.expansion.width_expansion import expand_width

from src.expansion.hypercloning import expand_hyperclone


def expand_model(model, model_id):

    if model_id not in MODELS:

        raise ValueError(
            f"Tanımsız model: {model_id}"
        )

    settings = MODELS[model_id]

    # M00 - Orijinal model

    if model_id == "M00":

        details = []

    # M01 - Derinlik artırımı

    elif model_id == "M01":

        model, details = expand_depth(model)

    # M02 - Pertürbasyonlu genişlik artırımı

    elif model_id == "M02":

        model, details = expand_width(

            model,

            alpha=PERTURBATION_ALPHA
        )

    # M03 ve M04 - HyperCloning

    elif model_id in ["M03", "M04"]:

        model, details = expand_hyperclone(

            model,

            perturbation=settings["perturbation"],

            alpha=PERTURBATION_ALPHA
        )

    else:

        raise NotImplementedError(
            f"{model_id} henüz uygulanmadı."
        )

    model.eval()

    return model, details
