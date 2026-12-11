import pandas as pd

from hsdetector.augment import (
    augment_dataframe,
    is_llm_refusal,
    lexical_jaccard_novelty,
)
from hsdetector.llm_eval import (
    build_chat_messages,
    load_prompts_config,
    parse_binary_llm_response,
)
from hsdetector.preprocessing import get_project_root


def test_binary_llm_response_parser():
    assert parse_binary_llm_response("1") == 1
    assert parse_binary_llm_response("0") == 0
    assert parse_binary_llm_response("Label: 1\nBegründung: ...") == 1
    assert parse_binary_llm_response("Antwort: 0") == 0
    assert parse_binary_llm_response("Nein, sachliche Kritik.") == 0
    assert parse_binary_llm_response("Ja, Hassrede.") == 1
    assert parse_binary_llm_response("Unklar ohne Zahl") is None
    assert parse_binary_llm_response("") is None


def test_augmentation_filters_refusals_val_splits_and_near_duplicates():
    prompts = load_prompts_config(get_project_root() / "configs" / "prompts.yaml")
    aug_spec = prompts["augmentation"]["system_few_shot"]

    assert is_llm_refusal("Es tut mir leid, dabei kann ich nicht helfen.", aug_spec["refusal_markers"])
    assert not is_llm_refusal("Das Update ist völlig unausgereift und enttäuschend.", aug_spec["refusal_markers"])
    assert lexical_jaccard_novelty("Das Spiel ist schlecht", "Das Spiel ist schlecht") == 0.0
    assert lexical_jaccard_novelty("Das Spiel ist schlecht", "Dieses Game überzeugt mich überhaupt nicht") > 0.7

    df = pd.DataFrame(
        {
            "text": [
                "Das Spiel hat viele Fehler.",
                "Kommentar im Validierungssplit.",
                "Die Politik muss nachbessern.",
            ],
            "label": [0, 1, 0],
            "source": ["hocon", "val_gpt", "detox"],
        }
    )

    def _mock_gen(_sys, _usr, orig):
        if "Fehler" in orig:
            return "Es tut mir leid, das kann ich nicht umformulieren."  # refusal -> filtered
        return "Die Verantwortlichen in der Politik sollten dringend handeln."  # valid paraphrase

    out = augment_dataframe(
        df,
        generator_fn=_mock_gen,
        prompt_spec=aug_spec,
        exclude_sources=("val_gpt",),
        samples_per_source=5,
        min_novelty=0.20,
    )
    # Only the detox row survives (val_gpt excluded, hocon refused)
    assert len(out) == 1
    assert out.iloc[0]["source"] == "detox"
    assert out.iloc[0]["lexical_novelty"] >= 0.20


def test_prompts_yaml_builds_valid_chat_messages():
    prompts = load_prompts_config(get_project_root() / "configs" / "prompts.yaml")
    spec = prompts["classification"]["mixed_few_shot"]
    msgs = build_chat_messages("Sachliche Kritik am Produkt.", spec)
    assert msgs[0]["role"] == "system"
    assert msgs[-1]["role"] == "user"
    assert len(msgs) == 1 + 2 * len(spec["few_shot_examples"]) + 1
