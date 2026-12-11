"""
llm_eval.py — Unified LLM evaluation harness for German hate-speech detection.

Supports all three LLM paradigms explored in Team Grün's study:
  1. **Local Ollama few-shot models** (``gemma3:4b``, ``gemma3:12b``,
     ``qwen2.5vl:7b``, ``mistral:7b``) via HTTP ``/api/chat``.
  2. **4-bit NF4 quantized Hugging Face LLMs** (``mistralai/Mistral-7B-Instruct-v0.3``)
     via ``BitsAndBytesConfig`` using standard ``HF_TOKEN`` env auth.
  3. **Prompt formatting & strict binary parser** (``parse_binary_llm_response``)
     with graceful fallback and latency instrumentation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from .metrics import compute_binary_metrics
from .preprocessing import clean_german_text, get_project_root

BINARY_DIGIT_RE = re.compile(r"\b([01])\b")


def load_prompts_config(prompts_path: str | Path) -> Dict[str, Any]:
    path = Path(prompts_path)
    if not path.exists():
        raise FileNotFoundError(f"Prompts YAML not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def build_chat_messages(
    text: str,
    prompt_spec: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Format system prompt, optional few-shot examples, and target text."""
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": str(prompt_spec["system"]).strip()}
    ]
    for ex in prompt_spec.get("few_shot_examples", []):
        messages.append({"role": "user", "content": f"Text: \"{ex['text']}\""})
        messages.append({"role": "assistant", "content": str(int(ex["label"]))})
    messages.append({"role": "user", "content": f"Text: \"{clean_german_text(text)}\""})
    return messages


def parse_binary_llm_response(raw_response: str) -> Optional[int]:
    """
    Strictly parse a model reply into ``0`` or ``1``.
    Accepts exact ``'0'``/``'1'``, leading digit, or explicit German/English
    boolean markers; returns ``None`` if the output is unparseable/refused.
    """
    if not raw_response:
        return None
    stripped = raw_response.strip()
    if stripped in {"0", "1"}:
        return int(stripped)

    first_line = stripped.splitlines()[0].strip()
    match = BINARY_DIGIT_RE.search(first_line)
    if match:
        return int(match.group(1))

    lower = first_line.lower()
    if lower.startswith(("ja", "yes", "hassrede")):
        return 1
    if lower.startswith(("nein", "no", "keine hassrede")):
        return 0
    return None


def evaluate_ollama_dataset(
    df: pd.DataFrame,
    *,
    model_name: str,
    prompt_spec: Dict[str, Any],
    base_url: str = "http://localhost:11434",
    text_col: str = "text",
    label_col: str = "label",
    timeout_sec: float = 60.0,
) -> Dict[str, Any]:
    """Evaluate a local Ollama LLM on a CSV DataFrame with per-sample latency logging."""
    import requests  # type: ignore[import-not-found]

    preds: List[int] = []
    labels: List[int] = []
    latencies: List[float] = []
    parse_failures = 0

    endpoint = f"{base_url.rstrip('/')}/api/chat"
    for _, row in df.iterrows():
        cleaned = clean_german_text(row[text_col])
        true_lbl = int(row[label_col])
        if not cleaned:
            preds.append(0)
            labels.append(true_lbl)
            latencies.append(0.0)
            continue

        messages = build_chat_messages(cleaned, prompt_spec)
        t0 = time.perf_counter()
        resp = requests.post(
            endpoint,
            json={"model": model_name, "messages": messages, "stream": False, "options": {"temperature": 0.0}},
            timeout=timeout_sec,
        )
        resp.raise_for_status()
        elapsed = time.perf_counter() - t0
        content = resp.json().get("message", {}).get("content", "")
        parsed = parse_binary_llm_response(content)
        if parsed is None:
            parse_failures += 1
            parsed = 0

        preds.append(parsed)
        labels.append(true_lbl)
        latencies.append(elapsed)

    report = compute_binary_metrics(np.asarray(labels), np.asarray(preds, dtype=float), threshold=0.5)
    return {
        "model": model_name,
        "metrics": report.to_dict(),
        "parse_failures": parse_failures,
        "avg_latency_sec": float(np.mean(latencies)) if latencies else 0.0,
        "median_latency_sec": float(np.median(latencies)) if latencies else 0.0,
    }


def load_quantized_hf_pipeline(
    model_id: str = "mistralai/Mistral-7B-Instruct-v0.3",
    *,
    max_new_tokens: int = 8,
) -> Any:
    """
    Load a 4-bit NF4 quantized Hugging Face causal LLM using ``HF_TOKEN`` env
    variable (replaces interactive Colab ``notebook_login()``).
    Requires ``pip install -e ".[hf]"``.
    """
    import torch
    from transformers import BitsAndBytesConfig, pipeline  # type: ignore[import-not-found]

    token = os.environ.get("HF_TOKEN")
    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    return pipeline(
        "text-generation",
        model=model_id,
        model_kwargs={"quantization_config": quant_cfg, "device_map": "auto"},
        token=token,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )


def cli_main(argv: Optional[List[str]] = None) -> None:
    root = get_project_root()
    parser = argparse.ArgumentParser(
        description="Evaluate an Ollama or 4-bit quantized HF LLM on German hate speech."
    )
    parser.add_argument("--backend", choices=["ollama", "hf_4bit"], default="ollama")
    parser.add_argument("--model", default="gemma3:12b")
    parser.add_argument("--prompt-name", default="mixed_few_shot")
    parser.add_argument("--prompts-config", type=Path, default=root / "configs" / "prompts.yaml")
    parser.add_argument("--data-csv", type=Path, default=None)
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--dry-run", action="store_true", help="Render formatted prompt and exit.")
    args = parser.parse_args(argv)

    prompts = load_prompts_config(args.prompts_config)["classification"]
    if args.prompt_name not in prompts:
        raise KeyError(f"Unknown prompt {args.prompt_name!r}. Available: {list(prompts.keys())}")
    spec = prompts[args.prompt_name]

    if args.dry_run:
        sample_msgs = build_chat_messages("Das neue Spiel-Update ist echt enttäuschend.", spec)
        print(
            f"[DRY-RUN] backend={args.backend} | model={args.model} | "
            f"prompt={args.prompt_name} | messages={len(sample_msgs)}"
        )
        print(json.dumps(sample_msgs[:3], indent=2, ensure_ascii=False))
        return

    if args.data_csv is None:
        raise ValueError("--data-csv is required unless --dry-run is set.")

    df = pd.read_csv(args.data_csv)
    if args.backend == "ollama":
        res = evaluate_ollama_dataset(
            df,
            model_name=args.model,
            prompt_spec=spec,
            base_url=args.base_url,
        )
        print(json.dumps(res, indent=2))
    else:
        pipe = load_quantized_hf_pipeline(args.model)
        preds = []
        for txt in df["text"].astype(str):
            msgs = build_chat_messages(txt, spec)
            out = pipe(msgs)[0]["generated_text"][-1]["content"]
            parsed = parse_binary_llm_response(str(out))
            preds.append(parsed if parsed is not None else 0)
        rep = compute_binary_metrics(df["label"].to_numpy(dtype=int), np.asarray(preds, dtype=float))
        print(json.dumps(rep.to_dict(), indent=2))


if __name__ == "__main__":
    cli_main()
