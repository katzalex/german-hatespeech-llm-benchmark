"""
ensemble.py — Hybrid Transformer Encoder + Few-Shot LLM ensembling with
tie-abstention and weighted probability aggregation (Team Grün Challenge 2 & 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


@dataclass
class HybridHateSpeechEnsemble:
    """
    Combines heterogeneous predictors (e.g., 3x fine-tuned ``gbert-large``
    encoders + few-shot ``gemma3:12b`` / ``qwen2.5vl:7b`` LLMs) via either:
      - ``strategy="weighted_prob"``: calibrated weighted probability average.
      - ``strategy="majority_vote"``: discrete vote aggregation with optional
        tie/ambiguity abstention when vote margin falls below ``min_vote_margin``
        (mirroring Team Grün's 11-model Challenge 2 majority ensemble).
    """

    weights: Optional[Dict[str, float]] = None
    threshold: float = 0.50
    min_vote_margin: float = 0.0

    def combine_probabilities(self, model_probs: Dict[str, np.ndarray]) -> np.ndarray:
        if not model_probs:
            raise ValueError("model_probs must contain at least one model.")
        names = list(model_probs.keys())
        w = np.array(
            [float(self.weights.get(n, 1.0)) if self.weights else 1.0 for n in names],
            dtype=float,
        )
        if np.any(w < 0) or np.sum(w) <= 0:
            raise ValueError("Ensemble weights must be non-negative with positive sum.")
        w = w / np.sum(w)

        stacked = np.vstack([np.asarray(model_probs[n], dtype=float) for n in names])
        return np.sum(stacked * w[:, None], axis=0)

    def majority_vote(
        self,
        model_preds: Dict[str, np.ndarray],
        *,
        thresholds: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform weighted majority voting across models. Inputs may be binary
        ``{0, 1}`` labels or continuous probabilities in ``[0, 1]``.

        Returns:
          - ``preds``       : binary predictions ``{0, 1}``
          - ``abstain_mask``: boolean mask where vote margin ``|2*v - 1| <= min_vote_margin``
        """
        if not model_preds:
            raise ValueError("model_preds must contain at least one model.")
        names = list(model_preds.keys())
        w = np.array(
            [float(self.weights.get(n, 1.0)) if self.weights else 1.0 for n in names],
            dtype=float,
        )
        w = w / np.sum(w)

        votes = []
        for n in names:
            arr = np.asarray(model_preds[n], dtype=float)
            tau = float(thresholds.get(n, self.threshold)) if thresholds else self.threshold
            votes.append((arr >= tau).astype(float))

        stacked = np.vstack(votes)
        weighted_vote = np.sum(stacked * w[:, None], axis=0)
        preds = (weighted_vote >= 0.5).astype(int)
        vote_margin = np.abs(2.0 * weighted_vote - 1.0)
        abstain_mask = vote_margin <= self.min_vote_margin
        return preds, abstain_mask
