from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    id: str
    display_name: str
    provider: str = "openai"
    input_usd_per_million: float = 0.0
    output_usd_per_million: float = 0.0


AVAILABLE_MODELS = (
    ModelConfig("gpt-4o-mini", "GPT-4o mini", input_usd_per_million=0.15, output_usd_per_million=0.60),
    ModelConfig("gpt-4o", "GPT-4o", input_usd_per_million=2.50, output_usd_per_million=10.00),
    ModelConfig("gpt-4.1-mini", "GPT-4.1 mini", input_usd_per_million=0.40, output_usd_per_million=1.60),
)

AVAILABLE_MODEL_IDS = frozenset(model.id for model in AVAILABLE_MODELS)


def validate_model_id(model_id: str, default_model: str) -> str:
    if model_id not in AVAILABLE_MODEL_IDS:
        raise ValueError("Unsupported model.")
    if default_model in AVAILABLE_MODEL_IDS:
        return model_id
    return model_id
