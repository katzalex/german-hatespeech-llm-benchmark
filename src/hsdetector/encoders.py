"""
encoders.py — Fine-tuned German Transformer training & inference
(``deepset/gbert-large``, ``deepset/gelectra-large``, ``dbmdz/german-gpt2``).

Consolidates ``BERT/bert_training.ipynb``, ``colab_training/src/utils.py``,
and ``colab_training/src/inference_pipeline.py`` into a single clean,
Colab-free module with class-weighted loss, S-Score model selection, and
calibrated inference thresholds. Requires ``pip install -e ".[hf]"``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .metrics import compute_binary_metrics, logits_to_positive_probs
from .preprocessing import clean_german_text


def build_hf_compute_metrics(threshold: float = 0.50) -> Callable[[Any], Dict[str, float]]:
    """Return a Hugging Face ``Trainer``-compatible ``compute_metrics`` callback."""

    def _compute(eval_pred: Any) -> Dict[str, float]:
        predictions, labels = eval_pred
        probs = logits_to_positive_probs(predictions)
        report = compute_binary_metrics(labels, probs, threshold=threshold)
        return {
            "accuracy": report.accuracy,
            "precision": report.precision,
            "recall": report.recall,
            "f1": report.f1,
            "f2": report.f2,
            "mcc": report.mcc,
            "mcc_norm": report.mcc_norm,
            "s_score": report.s_score,
            "roc_auc": report.roc_auc,
        }

    return _compute


def create_custom_loss_trainer_class() -> Any:
    """Lazily construct ``CustomLossTrainer(transformers.Trainer)`` with class weights."""
    from transformers import Trainer  # type: ignore[import-not-found]

    class CustomLossTrainer(Trainer):
        def __init__(self, *args: Any, loss_fn: Optional[Callable[[Any, Any], Any]] = None, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.loss_fn = loss_fn

        def compute_loss(
            self,
            model: Any,
            inputs: Dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Optional[int] = None,
        ) -> Any:
            labels = inputs.get("labels")
            outputs = model(**inputs)
            logits = outputs.get("logits")
            if self.loss_fn is not None:
                loss = self.loss_fn(logits, labels)
            else:
                loss = outputs.loss
            return (loss, outputs) if return_outputs else loss

    return CustomLossTrainer


def train_german_encoder(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    model_name: str = "deepset/gbert-large",
    output_dir: str | Path = "saved_models/gbert-large",
    max_length: int = 512,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 1e-5,
    weight_decay: float = 0.01,
    epochs: int = 3,
    early_stopping_patience: int = 2,
    seed: int = 42,
) -> Dict[str, float]:
    """Fine-tune a German Transformer with balanced class weights & S-Score checkpointing."""
    import torch
    from datasets import Dataset  # type: ignore[import-not-found]
    from sklearn.utils.class_weight import compute_class_weight  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        TrainingArguments,
    )

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    def _tokenize(batch: Dict[str, Any]) -> Dict[str, Any]:
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    train_ds = Dataset.from_pandas(
        train_df[["text", "label"]].rename(columns={"label": "labels"})
    ).map(_tokenize, batched=True)
    val_ds = Dataset.from_pandas(
        val_df[["text", "label"]].rename(columns={"label": "labels"})
    ).map(_tokenize, batched=True)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        problem_type="single_label_classification",
    ).to(device)
    if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    y_train = train_df["label"].to_numpy(dtype=int)
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

    def _weighted_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.cross_entropy(logits.view(-1, 2), labels.view(-1), weight=weight_tensor)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=epochs,
        weight_decay=weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="eval_s_score",
        greater_is_better=True,
        save_total_limit=2,
        seed=seed,
        report_to="none",
    )

    CustomLossTrainer = create_custom_loss_trainer_class()
    trainer = CustomLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=build_hf_compute_metrics(threshold=0.50),
        loss_fn=_weighted_ce,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}


class HateSpeechEncoderPredictor:
    """Calibrated inference wrapper for fine-tuned Hugging Face sequence classifiers."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        threshold: float = 0.50,
        max_length: int = 512,
        positive_label: str = "LABEL_1",
    ) -> None:
        import torch
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForSequenceClassification,
            AutoTokenizer,
            TextClassificationPipeline,
        )

        device: Any = (
            "mps"
            if torch.backends.mps.is_available()
            else (0 if torch.cuda.is_available() else -1)
        )
        model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self.pipe = TextClassificationPipeline(model=model, tokenizer=tokenizer, device=device)
        self.threshold = float(threshold)
        self.max_length = int(max_length)
        self.positive_label = positive_label

    def predict_one(self, text: str) -> Tuple[int, float]:
        cleaned = clean_german_text(text)
        if not cleaned:
            return 0, 0.0
        scores = self.pipe(
            cleaned,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            top_k=2,
        )
        pos_prob = next(
            float(item["score"]) for item in scores if item["label"] == self.positive_label
        )
        return int(pos_prob >= self.threshold), pos_prob
