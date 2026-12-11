"""
hsdetector — Multi-paradigm German hate-speech classification benchmark
(fine-tuned German Transformers, local/quantized few-shot LLMs, LLM-based data
augmentation, S-Score calibration, and inference-time uncertainty abstention).
"""

from .ensemble import HybridHateSpeechEnsemble
from .metrics import (
    ClassificationReport,
    compute_binary_metrics,
    compute_selective_abstention_curve,
    find_optimal_s_score_threshold,
    select_abstain_mask,
)
from .preprocessing import (
    clean_german_text,
    harmonize_corpus,
    selective_target_ratio_sample,
)

__all__ = [
    "ClassificationReport",
    "HybridHateSpeechEnsemble",
    "clean_german_text",
    "compute_binary_metrics",
    "compute_selective_abstention_curve",
    "find_optimal_s_score_threshold",
    "harmonize_corpus",
    "select_abstain_mask",
    "selective_target_ratio_sample",
]
__version__ = "1.0.0"
