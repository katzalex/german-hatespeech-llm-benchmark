# Multi-Paradigm German Hate-Speech Detection & LLM Benchmark

**Fine-Tuned German Transformers · Few-Shot Local & 4-Bit Quantized LLMs · LLM Data Augmentation · S-Score Calibration & Uncertainty Abstention**

[![CI](https://github.com/katzalex/german-hatespeech-llm-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/katzalex/german-hatespeech-llm-benchmark/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![NLP / LLMs](https://img.shields.io/badge/Stack-gBERT%20%7C%20Gemma%203%20%7C%20Qwen2.5%20%7C%20Mistral--7B-C0392B)](configs/benchmark.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Overview:** Systematic benchmark of fine-tuned German Transformer encoders (`gbert-large`, `gelectra-large`, `german-gpt2`), local few-shot LLMs (`Gemma 3 4B/12B`, `Qwen2.5-VL 7B`, 12 Ollama candidates), 4-bit quantized `Mistral-7B-Instruct-v0.3`, hybrid majority-voting ensembles, and **GPT-4o prompt-engineered synthetic data augmentation** under cross-domain shift and asymmetric moderation objectives.

---

## 1. Problem Framing & Asymmetric Moderation Objective (`S-Score`)

Automated German hate-speech detection is difficult because toxic speech is context-dependent, dialect-rich, and shifts across communities (e.g., general political discourse vs. gaming forums), while class priors change sharply across deployments (`60/40`, `50/50`, `82/18`).

Because missing severe hate speech is costlier than routing a borderline false positive to a human moderator, the competition evaluated every model with the asymmetric **S-Score**:

$$\text{MCC}_{\text{norm}} = \frac{\text{MCC} + 1}{2}, \qquad \text{S-Score} = \frac{\text{MCC}_{\text{norm}} + F_2}{2}$$

where $F_2$ weights Recall $4\times$ more heavily than Precision ($\beta = 2$) and $\text{MCC}_{\text{norm}}$ penalizes majority-class collapse under severe imbalance.

### Core Research Contributions
1. **Multi-Corpus Generalization Strategy (Report §3.1):** Aggregated heterogeneous public German corpora (**HOCON34k**, **GermEval 2018/2019/2021/2024**, **HASOC 2020**, **DeTox**, **GMHP7k**, **AustroTox**) without forcing artificial label homogenization—leveraging definition diversity to prevent overfitting, combined with **source-stratified selective undersampling** to match each challenge's exact target prior (`60/40`, `50/50`, `82/18`).
2. **LLM Prompt-Engineered Data Augmentation (Report §3.2 & Individual *Expertenbericht*):** Evaluated four GPT-4o prompting strategies across diverse sources; proved that **System-Prompt + Few-Shot paraphrasing** at `temperature=1.0, top_p=1.0` outperforms generic paraphrasing and classical EDA by preserving hate-speech label semantics without semantic softening—paired with automated **refusal filtering** and **lexical novelty verification**.
3. **End-to-End Multi-Paradigm Benchmarking:** Consolidated fine-tuned Transformers (`gbert-large`, `german-gpt2`), 4-bit quantized `Mistral-7B`, `ShieldGemma`, and local Ollama LLMs (`gemma3:4b/12b`, `qwen2.5vl:7b`) into one reproducible Python benchmarking package.

---

## 2. System Architecture

```mermaid
flowchart LR
    A["Public German Corpora<br/>(GermEval · HASOC · HOCON34k ·<br/>DeTox · GMHP7k · AustroTox)"] --> B["Minimal Preprocessing &<br/>Selective Target-Ratio Sampling<br/>(60/40 · 50/50 · 82/18)"]
    B --> C["LLM Data Augmentation<br/>(GPT-4o / Ollama Few-Shot +<br/>Refusal & Novelty Filter)"]
    C --> D1["Fine-Tuned Encoders<br/>(gbert-large · gelectra ·<br/>Class-Weighted CE Loss)"]
    B --> D2["Local & 4-Bit LLMs<br/>(Gemma 3 4B/12B · Qwen2.5 7B ·<br/>Mistral-7B NF4 · A/B Prompts)"]
    D1 --> E["Hybrid Ensemble &<br/>Validation S-Score Threshold"]
    D2 --> E
    E --> F["Inference-Time Margin Abstention<br/>(|p − τ| → Human Review Cap ≤ 15%)"]
```

---

## 3. Published Challenge & LLM Benchmark Results

### Multi-Paradigm Comparison Across HM Challenges 1–3

| Challenge | Eval Split & Prior | Model | Paradigm | `S-Score` ↑ | Precision | Recall ↑ | `F2` ↑ | `MCC` ↑ | Avg. Latency |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **Challenge 1** | Challenge 1 (`60/40`) | `gbert-large` *(Winner C1)* | Fine-Tuned Encoder | `0.6300` | — | — | — | — | ~15 ms |
| **Challenge 2** | Test (`50/50`, `n=2,000`) | `gemma3:4b` *(12-shot)* | Local LLM (Ollama) | `0.7451` | `0.6591` | `0.8198` | `0.7817` | `0.4169` | `3.94 s` |
| **Challenge 2** | Test (`50/50`, `n=2,000`) | `gemma3:4b` *(14-shot)* | Local LLM (Ollama) | `0.7569` | `0.7168` | `0.7864` | `0.7714` | `0.4848` | `3.98 s` |
| **Challenge 2** | Test (`50/50`, `n=2,000`) | **`qwen2.5vl:7b`** *(few-shot)* | Local LLM (Ollama) | **`0.7789`** | — | — | — | — | — |
| **Challenge 3** | Val (`82/18`, `n=1,800`) | `qwen2.5vl:7b` *(mixed few-shot)* | Local LLM (Ollama) | `0.7025` | — | — | — | — | — |
| **Challenge 3** | Val (`82/18`, `n=1,800`) | **`gemma3:12b`** *(mixed few-shot)* | Local LLM (Ollama) | **`0.7076`** | — | **`0.8882`** | — | — | — |

*Additional experimental findings documented in the final report:*
- **11-Model Encoder Majority Ensemble (Challenge 2):** Combined `gbert-base`, `gbert-large`, `gelectra-base`, `gelectra-large`, and `XLM-RoBERTa` with tie-abstention (`≥ 4` tied votes).
- **Hybrid Encoder + LLM Ensemble (Challenge 3):** Combined 3 domain-specialized `gbert-large` models with few-shot `gemma3:12b` & `qwen2.5vl:7b` to balance low-latency precision against zero-/few-shot gaming-slang recall.
- **Full Fine-Tuning of 7B LLMs (`LeoLM-Hessian-7B`):** Overfit strongly on external domain shifts despite high validation recall—demonstrating why **fine-tuned German encoders + prompt-engineered local LLMs** achieved the strongest generalization-to-compute trade-off.

![Multi-Paradigm German Hate-Speech Benchmark](assets/model_s_score_benchmark.png)

### Controlled Prompt A/B Testing & Multi-Corpus Domain Adaptation

Adding **2 hard-negative few-shot examples** (sharp political/product criticism that is *not* hate speech) to `gemma3:4b` on the `n=2,000` Challenge 2 benchmark boosted **Precision by `+5.8 pp`** (`0.659 → 0.717`), **MCC by `+6.8 pp`** (`0.417 → 0.485`), and overall **S-Score (`0.7451 → 0.7569`)** with virtually identical inference latency (`3.94 s` vs. `3.98 s`):

![Gemma 3 4B Prompt A/B Ablation and Multi-Corpus Domain Strategy](assets/prompt_ab_and_corpus_strategy.png)

### Validation S-Score Calibration & Inference-Time Uncertainty Abstention

Tuning the decision threshold $\tau$ strictly on validation data optimizes the asymmetric S-Score under imbalanced `82/18` priors (`τ ≈ 0.44`), while routing the `15%` lowest-margin predictions (`|p − τ|`) to human moderators substantially lowers auto-moderation error without accessing ground-truth labels at inference time:

![S-Score Threshold Calibration and Selective Abstention](assets/threshold_and_abstention.png)

---

## 4. Evaluation & Pipeline Design

- **Vectorized S-Score Calibration ([`metrics.py`](src/hsdetector/metrics.py)):** Pure-NumPy $O(N \log N)$ threshold optimization (`find_optimal_s_score_threshold`) tuned strictly on validation splits before test evaluation.
- **Inference-Time Uncertainty Abstention ([`metrics.py`](src/hsdetector/metrics.py)):** Margin-based selective routing (`select_abstain_mask`) defers the lowest-margin `|p - threshold|` predictions to human moderators without accessing ground-truth labels.
- **Hybrid Multi-Paradigm Ensembling ([`ensemble.py`](src/hsdetector/ensemble.py), [`encoders.py`](src/hsdetector/encoders.py), [`llm_eval.py`](src/hsdetector/llm_eval.py)):** Combines class-weighted German Transformer encoders (`gbert-large`, `gelectra-large`, `german-gpt2`) with local Ollama models and 4-bit NF4 `Mistral-7B-Instruct-v0.3` via majority voting with configurable tie-abstention.
- **Automated Augmentation Quality Guards ([`augment.py`](src/hsdetector/augment.py)):** Prompt-engineered GPT-4o / Ollama paraphrasing paired with automated refusal detection (`is_llm_refusal`), Jaccard lexical-novelty filtering (`lexical_jaccard_novelty`), and train-split-only augmentation.

---

## 5. Quickstart

### 1. Install
```bash
# Core install (preprocessing, vectorized S-Score, calibration, abstention, ensembling & plots)
pip install -e ".[dev]"

# Optional extras: Hugging Face gBERT / 4-bit Mistral ([hf]), OpenAI / Ollama clients ([llm])
pip install -e ".[hf,llm,dev]"
```

### 2. Run CLIs & Reproduce Figures
```bash
# Preview formatted German few-shot LLM classification prompt (no Ollama/GPU needed)
python scripts/run_llm_benchmark.py --model gemma3:12b --prompt-name mixed_few_shot --dry-run

# Preview GPT-4o prompt-engineered augmentation template
python scripts/run_augmentation.py --dry-run

# Evaluate any standard predictions CSV (columns: label, prob) with S-Score & 15% abstention
python scripts/evaluate_predictions.py --predictions-csv path/to/preds.csv --threshold 0.44 --abstain-fraction 0.15

# Regenerate all 3 publication figures in assets/
python scripts/generate_figures.py
```

### 3. Input Dataset Schema & Credentials
All training and evaluation utilities accept standard UTF-8 CSV files (`text,label[,source]`), compatible with public benchmarks such as **GermEval 2018–2024**, **HASOC 2020**, **HOCON34k**, **DeTox**, and **AustroTox**. Optional Hugging Face and OpenAI integrations authenticate through standard `HF_TOKEN` and `OPENAI_API_KEY` environment variables.

### 4. Run Automated Tests
```bash
pytest
```

---

## 6. Repository Structure

```text
.
├── configs/
│   ├── benchmark.yaml                      # Challenge 1–3 priors, encoder & LLM defaults
│   └── prompts.yaml                        # German classification & augmentation prompt templates
├── src/hsdetector/
│   ├── preprocessing.py                    # URL/@mention/HTML cleaning & source-stratified ratio sampling
│   ├── metrics.py                          # Vectorized S-Score, O(N log N) calibration & label-free abstention
│   ├── ensemble.py                         # Hybrid encoder + LLM majority voting (with tie-abstention)
│   ├── encoders.py                         # HF CustomLossTrainer (gbert-large/german-gpt2) & inference pipeline
│   ├── llm_eval.py                         # Unified Ollama + 4-bit NF4 Mistral-7B evaluator & binary parser
│   ├── augment.py                          # GPT-4o/Ollama prompt-engineered augmentation + refusal/novelty guard
│   └── plotting.py                         # 300-DPI benchmark, calibration & A/B ablation figures
├── scripts/                                # Thin CLI entrypoints (evaluate, llm_benchmark, augmentation, figures)
├── notebooks/
│   └── demo_hsdetector.ipynb               # Self-contained offline walkthrough notebook
├── results/
│   ├── challenge_benchmark_summary.csv     # Published Challenge 1–3 S-Score benchmark table
│   └── gemma3_4b_challenge2_ablation.csv   # Logged Gemma 3 4B 12-shot vs. 14-shot A/B results (n=2,000)
├── assets/                                 # 300-DPI figures embedded above
├── tests/                                  # Fast pytest suite covering metrics, calibration, augmentation & CLIs
└── pyproject.toml                          # PEP 621 packaging & console scripts
```

---

## 7. Academic Attribution

Developed as part of the M.Sc. *Projektstudium* (**Team Grün — 1st Place / 5 Teams**, Grade **1.0**) at **Hochschule München** (supervised by Manuel Weber, Summer 2025):
- **Team Report:** A. Katzorke, F. Dobler, T. Batzner, P. Höglauer, and L. Pöckl, *"Abschlussbericht Projektstudium: Automatisierte Erkennung deutscher Hassrede,"* Hochschule München, 2025.
- **Individual Expert Report:** **A. Katzorke**, *"Gezielte Datenaugmentierung mit Prompt Engineering für die deutschsprachige Hassrede-Klassifikation,"* Hochschule München, 2025.
