from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    id: str
    display_name: str
    provider: str = "gemini"
    input_usd_per_million: float = 0.0
    output_usd_per_million: float = 0.0


AVAILABLE_MODELS = (
    ModelConfig(
        "gemini-helium",
        "Gemini Helium",
        input_usd_per_million=1.50,
        output_usd_per_million=7.50,
    ),
    ModelConfig(
        "gemini-4-neon",
        "Gemini 4 Neon",
        input_usd_per_million=3.00,
        output_usd_per_million=15.00,
    ),
    ModelConfig(
        "gemini-4-carbon",
        "Gemini 4 Carbon",
        input_usd_per_million=4.00,
        output_usd_per_million=20.00,
    ),
)

AVAILABLE_MODEL_IDS = frozenset(model.id for model in AVAILABLE_MODELS)


def validate_model_id(model_id: str, default_model: str) -> str:
    if model_id not in AVAILABLE_MODEL_IDS:
        raise ValueError("Unsupported model.")
    if default_model in AVAILABLE_MODEL_IDS:
        return model_id
    return model_id
