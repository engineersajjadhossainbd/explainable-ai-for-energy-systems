"""Explainable AI toolkit demo for energy-system fault models."""
from .xai import (
    FEATURES, make_dataset, train_model, permutation_importance_scores,
    partial_dependence, local_additive_explanation, faithfulness_metrics,
)
__all__ = ["FEATURES", "make_dataset", "train_model",
           "permutation_importance_scores", "partial_dependence",
           "local_additive_explanation", "faithfulness_metrics"]
