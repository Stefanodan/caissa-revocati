"""Maia-2 backbone wrapper, player embeddings, and FiLM conditioning."""

from caissa_revocati.models.film_maia2 import (
    FiLMLayer,
    FiLMMaia2Model,
    FiLMModelConfig,
    load_film_model_config,
)

__all__ = [
    "FiLMLayer",
    "FiLMMaia2Model",
    "FiLMModelConfig",
    "load_film_model_config",
]
