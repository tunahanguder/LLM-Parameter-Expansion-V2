
# ============================================================
# Model Tanımları
# ============================================================

MODELS = {

    "M00": {
        "name": "Original",
        "method": "original",
        "perturbation": False
    },

    "M01": {
        "name": "Depth",
        "method": "depth",
        "perturbation": False
    },

    "M02": {
        "name": "Width_Perturbed",
        "method": "width",
        "perturbation": True
    },

    "M03": {
        "name": "HyperClone_Symmetric",
        "method": "hypercloning",
        "perturbation": False,
        "scaling": "rmsnorm"
    },

    "M04": {
        "name": "HyperClone_Perturbed",
        "method": "hypercloning",
        "perturbation": True,
        "scaling": "rmsnorm"
    },

    "M05": {
        "name": "HyperClone_LogitScaling",
        "method": "hypercloning",
        "perturbation": False,
        "scaling": "logit"
    }
}


# ============================================================
# Deney Grupları
# ============================================================

PRIMARY_MODELS = ["M00", "M03", "M04"]

SECONDARY_MODELS = ["M01", "M02"]

OPTIONAL_MODELS = ["M05"]

MAIN_MODELS = PRIMARY_MODELS + SECONDARY_MODELS


# ============================================================
# Eğitim Aşamaları
# ============================================================

STAGES = ["base", "cpt", "sft"]


# ============================================================
# Beklenen Parametre Sayıları
# ============================================================

EXPECTED_PARAMETERS = {

    "M00": 752_393_024,

    "M01": 1_499_561_504,

    "M02": 1_507_367_744,

    "M03": 1_504_337_728,

    "M04": 1_504_337_728,

    "M05": 1_504_337_728
}
