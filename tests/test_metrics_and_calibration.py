import numpy as np
import pytest

from hsdetector.metrics import (
    compute_binary_metrics,
    compute_selective_abstention_curve,
    find_optimal_s_score_threshold,
    logits_to_positive_probs,
    select_abstain_mask,
)


def test_s_score_matches_logged_gemma3_challenge2_run():
    """
    Verify exact S-Score math against the published Gemma 3 4B 14-shot run
    (n=2000: 1012 neg, 988 pos; precision=0.7168, recall=0.7864 -> S-Score=0.7569).
    """
    # Exact confusion counts from recall=0.786437247 (777/988), precision=0.716789668 (777/1084)
    tp, fn = 777, 988 - 777
    fp, tn = 307, 1012 - 307

    y_true = np.array([1] * (tp + fn) + [0] * (fp + tn))
    probs = np.array([0.9] * tp + [0.1] * fn + [0.9] * fp + [0.1] * tn)

    rep = compute_binary_metrics(y_true, probs, threshold=0.50)
    assert rep.accuracy == pytest.approx(0.7410, abs=1e-4)
    assert rep.precision == pytest.approx(0.7168, abs=1e-4)
    assert rep.recall == pytest.approx(0.7864, abs=1e-4)
    assert rep.f1 == pytest.approx(0.7500, abs=1e-4)
    assert rep.f2 == pytest.approx(0.7714, abs=1e-4)
    assert rep.mcc == pytest.approx(0.4848, abs=1e-4)
    assert rep.s_score == pytest.approx(0.7569, abs=1e-4)


def test_vectorized_threshold_optimizer_matches_brute_force():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=250)
    p = rng.uniform(0.0, 1.0, size=250)

    best_tau, best_s, curve_df = find_optimal_s_score_threshold(y, p)
    assert not curve_df.empty

    # Verify best_s matches brute-force evaluation at best_tau
    rep = compute_binary_metrics(y, p, threshold=best_tau)
    assert rep.s_score == pytest.approx(best_s, abs=1e-6)


def test_selective_abstention_is_strictly_label_free_and_improves_accuracy():
    rng = np.random.default_rng(42)
    y = np.concatenate([np.zeros(400, dtype=int), np.ones(100, dtype=int)])
    logits = np.concatenate([rng.normal(-1.4, 1.0, 400), rng.normal(1.2, 1.0, 100)])
    probs = logits_to_positive_probs(logits)

    # select_abstain_mask takes ONLY probs & threshold (cannot leak ground-truth labels!)
    mask = select_abstain_mask(probs, threshold=0.50, abstain_fraction=0.15)
    assert int(mask.sum()) == int(len(probs) * 0.15)
    assert np.max(np.abs(probs[mask] - 0.50)) <= np.min(np.abs(probs[~mask] - 0.50)) + 1e-12

    curve = compute_selective_abstention_curve(y, probs, threshold=0.50)
    assert curve.iloc[-1]["error_rate"] < curve.iloc[0]["error_rate"]
