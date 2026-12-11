"""
preprocessing.py — Lightweight German social-media text normalization,
multi-corpus binary label harmonization, and target-ratio selective sampling.

Implements the two-pillar data strategy from Section 2.3 & Section 3.1 of the
Projektstudium final report (Alexander Katzorke):
  1. Preserve linguistic nuance (slang, punctuation, dialects) while stripping
     only non-semantic noise (URLs, @mentions, HTML tags/entities, extra spaces).
  2. Aggregate heterogeneous German corpora (HOCON34k, GermEval 2018–2024,
     HASOC 2020, DeTox, GMHP7k, AustroTox) into a unified binary schema and
     match target challenge class priors (60/40, 50/50, 82/18) via stratified
     multi-source selective undersampling so source diversity is preserved.
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
MENTION_PATTERN = re.compile(r"@[\w.-]+")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
WHITESPACE_PATTERN = re.compile(r"\s+")


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def clean_german_text(text: object) -> str:
    """
    Minimal, meaning-preserving normalization applied identically at training
    and inference time: unescape HTML, remove HTML tags, URLs, and @mentions,
    and collapse whitespace. Non-string / NaN inputs return ``""``.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = html.unescape(str(text))
    s = HTML_TAG_PATTERN.sub(" ", s)
    s = URL_PATTERN.sub(" ", s)
    s = MENTION_PATTERN.sub(" ", s)
    s = WHITESPACE_PATTERN.sub(" ", s).strip()
    return s


def harmonize_corpus(
    df: pd.DataFrame,
    *,
    text_col: str = "text",
    label_col: str = "label",
    source_col: Optional[str] = "source",
    default_source: str = "unknown",
    positive_values: Sequence[object] = (1, "1", True, "OFFENSE", "HOF", "HATE", "toxic", "hate"),
) -> pd.DataFrame:
    """
    Normalize any German hate-speech CSV into the canonical schema
    ``[text, label, source]`` with binary integer labels ``{0, 1}``, cleaned
    texts, and duplicate removal. Empty cleaned texts are assigned label ``0``
    (matching the production API rule in Section 2.3).
    """
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"Expected columns {text_col!r} and {label_col!r}; got {list(df.columns)}.")

    pos_set = {str(v).strip().lower() for v in positive_values}

    out = pd.DataFrame()
    out["text"] = df[text_col].map(clean_german_text)

    def _to_binary(val: object) -> int:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return 0
        if isinstance(val, (int, np.integer)):
            return 1 if int(val) == 1 else 0
        if isinstance(val, (float, np.floating)):
            return 1 if float(val) >= 0.5 else 0
        return 1 if str(val).strip().lower() in pos_set else 0

    out["label"] = df[label_col].map(_to_binary).astype(int)
    # API contract: empty texts never trigger hate-speech flags
    out.loc[out["text"] == "", "label"] = 0

    if source_col and source_col in df.columns:
        out["source"] = (
            df[source_col]
            .fillna(default_source)
            .astype(str)
            .str.strip()
            .replace({"germeval_2021": "germeval2021", "germeval_2019": "germeval2019"})
        )
    else:
        out["source"] = default_source

    out = out[out["text"].str.len() > 0].drop_duplicates(subset=["text"]).reset_index(drop=True)
    return out


def selective_target_ratio_sample(
    df: pd.DataFrame,
    *,
    target_pos_ratio: float,
    source_col: str = "source",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Adjust the binary class balance to ``target_pos_ratio`` (e.g. 0.40, 0.50,
    or 0.18) by **source-stratified selective undersampling** of the over-
    represented class—preserving maximum linguistic/corpus diversity instead of
    naive random dropping.
    """
    if not (0.01 < target_pos_ratio < 0.99):
        raise ValueError("target_pos_ratio must lie strictly within (0.01, 0.99).")

    rng = np.random.default_rng(seed)
    pos_df = df[df["label"] == 1].copy()
    neg_df = df[df["label"] == 0].copy()

    n_pos, n_neg = len(pos_df), len(neg_df)
    if n_pos == 0 or n_neg == 0:
        return df.copy().reset_index(drop=True)

    current_ratio = n_pos / (n_pos + n_neg)
    if abs(current_ratio - target_pos_ratio) < 1e-4:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    def _stratified_subsample(frame: pd.DataFrame, target_n: int) -> pd.DataFrame:
        if target_n >= len(frame):
            return frame
        if source_col not in frame.columns or frame[source_col].nunique() <= 1:
            idx = rng.choice(len(frame), size=target_n, replace=False)
            return frame.iloc[idx]

        # Proportional allocation across corpus sources with round-robin remainder
        groups = {src: grp.index.to_numpy() for src, grp in frame.groupby(source_col)}
        total = len(frame)
        alloc: Dict[str, int] = {}
        for src, idxs in groups.items():
            alloc[src] = min(len(idxs), max(1, int(round(target_n * len(idxs) / total))))

        # Trim or top-up to hit exact target_n
        sources = sorted(groups.keys())
        while sum(alloc.values()) > target_n:
            for src in sources:
                if sum(alloc.values()) <= target_n:
                    break
                if alloc[src] > 1:
                    alloc[src] -= 1
        while sum(alloc.values()) < target_n:
            for src in sources:
                if sum(alloc.values()) >= target_n:
                    break
                if alloc[src] < len(groups[src]):
                    alloc[src] += 1

        chosen = []
        for src in sources:
            k = alloc[src]
            if k > 0:
                chosen.extend(rng.choice(groups[src], size=k, replace=False).tolist())
        return frame.loc[chosen]

    if current_ratio < target_pos_ratio:
        # Too many negatives -> undersample negatives
        desired_neg = max(1, int(round(n_pos * (1.0 - target_pos_ratio) / target_pos_ratio)))
        neg_sampled = _stratified_subsample(neg_df, desired_neg)
        combined = pd.concat([pos_df, neg_sampled], ignore_index=True)
    else:
        # Too many positives -> undersample positives
        desired_pos = max(1, int(round(n_neg * target_pos_ratio / (1.0 - target_pos_ratio))))
        pos_sampled = _stratified_subsample(pos_df, desired_pos)
        combined = pd.concat([pos_sampled, neg_df], ignore_index=True)

    return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)
