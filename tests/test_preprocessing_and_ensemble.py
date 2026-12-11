import numpy as np
import pandas as pd
import pytest

from hsdetector.ensemble import HybridHateSpeechEnsemble
from hsdetector.preprocessing import (
    clean_german_text,
    harmonize_corpus,
    selective_target_ratio_sample,
)


def test_clean_german_text_strips_urls_mentions_html():
    raw = "<b>@User_99</b> schau https://example.com/a?b=1 &amp; www.test.de   echt  schlecht!"
    assert clean_german_text(raw) == "schau & echt schlecht!"
    assert clean_german_text(None) == ""
    assert clean_german_text(float("nan")) == ""


def test_harmonize_corpus_and_selective_target_ratio_sampling():
    rows = []
    for i in range(100):
        src = ["hocon", "germeval_2021", "detox", "hasoc_2020"][i % 4]
        lbl = "OFFENSE" if i < 20 else "OTHER"
        rows.append({"text": f"Beispielkommentar Nummer {i} aus {src}", "label": lbl, "source": src})
    raw_df = pd.DataFrame(rows)

    harm = harmonize_corpus(raw_df)
    assert len(harm) == 100
    assert "germeval2021" in set(harm["source"])
    assert harm["label"].mean() == pytest.approx(0.20)

    # Resample to 50/50 while keeping all 4 sources represented
    bal = selective_target_ratio_sample(harm, target_pos_ratio=0.50, seed=42)
    assert bal["label"].mean() == pytest.approx(0.50, abs=0.02)
    assert bal["source"].nunique() == 4


def test_hybrid_ensemble_voting_and_tie_abstention():
    ens = HybridHateSpeechEnsemble(
        weights={"gbert1": 1.0, "gbert2": 1.0, "gemma3": 1.0, "qwen": 1.0},
        threshold=0.50,
        min_vote_margin=0.05,
    )
    preds, abstain = ens.majority_vote(
        {
            "gbert1": np.array([0.9, 0.8, 0.1]),
            "gbert2": np.array([0.8, 0.9, 0.2]),
            "gemma3": np.array([0.9, 0.1, 0.1]),
            "qwen":   np.array([0.7, 0.2, 0.1]),
        }
    )
    assert preds.tolist() == [1, 1, 0]
    # Sample index 1 is a 2-vs-2 tie -> abstained!
    assert abstain.tolist() == [False, True, False]

    probs = ens.combine_probabilities(
        {"gbert1": np.array([0.8, 0.2]), "gemma3": np.array([0.4, 0.6])}
    )
    np.testing.assert_allclose(probs, [0.6, 0.4])
