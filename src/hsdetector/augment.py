"""
augment.py — Prompt-engineered LLM synthetic data augmentation pipeline.

Implements the methodology from Alexander Katzorke's *Expertenbericht*
("Gezielte Datenaugmentierung mit Prompt Engineering", HM Munich, 2025):
  - System-prompt + few-shot paraphrasing with calibrated diversity
    (``temperature=1.0``, ``top_p=1.0``), preserving label semantics while
    maximizing stylistic & syntactic diversity.
  - Deterministic per-source stratified sampling (excluding validation splits
    such as ``val_gpt`` to guarantee zero train/val leakage!).
  - Automated **safety-refusal filtering** and **lexical-novelty check**
    (Jaccard distance) so near-duplicate or refused LLM outputs never pollute
    the augmented training corpus.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd

from .llm_eval import load_prompts_config
from .preprocessing import clean_german_text, get_project_root

TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def is_llm_refusal(text: str, refusal_markers: Sequence[str]) -> bool:
    """Detect model safety refusals or empty responses before writing to corpus."""
    cleaned = clean_german_text(text).lower()
    if not cleaned:
        return True
    return any(marker.lower() in cleaned for marker in refusal_markers)


def lexical_jaccard_novelty(original: str, augmented: str) -> float:
    """
    Compute token-level Jaccard distance ``1 - |A ∩ B| / |A ∪ B|`` in ``[0, 1]``.
    Values near ``0.0`` indicate near-verbatim copies; higher values indicate
    stronger lexical paraphrasing diversity.
    """
    toks_a = set(TOKEN_RE.findall(clean_german_text(original).lower()))
    toks_b = set(TOKEN_RE.findall(clean_german_text(augmented).lower()))
    union = toks_a | toks_b
    if not union:
        return 0.0
    return float(1.0 - (len(toks_a & toks_b) / len(union)))


def augment_dataframe(
    df: pd.DataFrame,
    *,
    generator_fn: Callable[[str, str, str], Optional[str]],
    prompt_spec: Dict[str, Any],
    text_col: str = "text",
    label_col: str = "label",
    source_col: str = "source",
    exclude_sources: Sequence[str] = ("val_gpt", "val"),
    samples_per_source: int = 5,
    min_novelty: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate quality-filtered synthetic paraphrases across corpus sources using
    any injected ``generator_fn(system_prompt, user_prompt, text) -> str``.
    """
    work = df.copy()
    if source_col not in work.columns:
        work[source_col] = "default"

    work = work[~work[source_col].isin(exclude_sources)].copy()
    work = work.sort_values(by=[source_col, text_col]).reset_index(drop=True)

    system_prompt = str(prompt_spec["system"]).strip()
    instruction = str(prompt_spec["instruction"]).strip()
    refusal_markers = list(prompt_spec.get("refusal_markers", []))

    records: List[Dict[str, Any]] = []
    for source, grp in work.groupby(source_col, sort=True):
        n_take = min(samples_per_source, len(grp))
        sampled = grp.sample(n=n_take, random_state=seed)
        for _, row in sampled.iterrows():
            orig = clean_german_text(row[text_col])
            if not orig:
                continue
            user_prompt = f'{instruction}\n\n"{orig}"'
            aug = generator_fn(system_prompt, user_prompt, orig)
            if not aug or is_llm_refusal(aug, refusal_markers):
                continue
            aug_clean = clean_german_text(aug)
            novelty = lexical_jaccard_novelty(orig, aug_clean)
            if novelty < min_novelty:
                continue
            records.append(
                {
                    "source": source,
                    "label": int(row[label_col]) if label_col in row else None,
                    "original_text": orig,
                    "augmented_text": aug_clean,
                    "lexical_novelty": round(novelty, 4),
                }
            )

    return pd.DataFrame(records)


def make_openai_generator(
    *,
    model: str = "gpt-4o",
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> Callable[[str, str, str], Optional[str]]:
    """Create an OpenAI Chat Completions augmentation callback reading ``OPENAI_API_KEY``."""
    from openai import OpenAI  # type: ignore[import-not-found]

    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY environment variable is not set.")
    client = OpenAI()

    def _generate(system_prompt: str, user_prompt: str, _orig: str) -> Optional[str]:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            top_p=top_p,
        )
        return resp.choices[0].message.content

    return _generate


def cli_main(argv: Optional[List[str]] = None) -> None:
    root = get_project_root()
    parser = argparse.ArgumentParser(
        description="Run prompt-engineered LLM text augmentation with refusal & novelty filtering."
    )
    parser.add_argument("--input-csv", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=root / "outputs" / "augmented_pairs.csv")
    parser.add_argument("--prompts-config", type=Path, default=root / "configs" / "prompts.yaml")
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--samples-per-source", type=int, default=5)
    parser.add_argument("--min-novelty", type=float, default=0.15)
    parser.add_argument("--dry-run", action="store_true", help="Print augmentation prompt and exit.")
    args = parser.parse_args(argv)

    prompt_spec = load_prompts_config(args.prompts_config)["augmentation"]["system_few_shot"]
    if args.dry_run:
        print(f"[DRY-RUN] model={args.model} | samples_per_source={args.samples_per_source}")
        print(json.dumps(prompt_spec, indent=2, ensure_ascii=False))
        return

    if args.input_csv is None:
        raise ValueError("--input-csv is required unless --dry-run is set.")

    df = pd.read_csv(args.input_csv)
    gen_fn = make_openai_generator(model=args.model)
    out_df = augment_dataframe(
        df,
        generator_fn=gen_fn,
        prompt_spec=prompt_spec,
        samples_per_source=args.samples_per_source,
        min_novelty=args.min_novelty,
    )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output_csv, index=False)
    print(f"Saved {len(out_df)} filtered augmented pairs -> {args.output_csv}")


if __name__ == "__main__":
    cli_main()
