"""Connector 4/5 - financial tone (FinBERT).

Scores each sentence of the chosen utterances as positive / negative / neutral
with a BERT model fine-tuned on financial text, then aggregates.

One trap worth naming: FinBERT's label order is NOT alphabetical. ProsusAI/finbert
ships id2label = {0: positive, 1: negative, 2: neutral}. Code that assumes
negative is index 0, or that sorts the labels, silently inverts the sign of the
entire sentiment signal - and the pipeline would still run and still produce a
plausible-looking number. So labels are resolved by name from the model config
and we fail loudly if the three expected names are not all present.

Tone is a weaker stress signal than voice is, and it is measuring something
different: what the CEO said, not how they said it. It is kept separate in the
composite so the report can show which channel is doing the work.
"""
from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np

from callstress.connectors.base import (
    Connector,
    ConnectorError,
    DependencyMissing,
    DiskCache,
    HealthStatus,
    sha256_text,
)
from callstress.models import FeatureBlock, Utterance

log = logging.getLogger(__name__)

# Sentence splitter that does not need an NLTK download. Splits on terminal
# punctuation followed by whitespace and a capital, while protecting the
# abbreviations that actually show up on earnings calls.
_ABBREV = r"(?<!\bMr)(?<!\bMrs)(?<!\bDr)(?<!\bNo)(?<!\bInc)(?<!\bCorp)(?<!\bLtd)(?<!\bU\.S)(?<!\bQ1)(?<!\bQ2)(?<!\bQ3)(?<!\bQ4)"
_SENT_SPLIT = re.compile(rf"{_ABBREV}(?<=[.!?])\s+(?=[A-Z0-9])")

_MIN_SENTENCE_CHARS = 15


def split_sentences(text: str, min_chars: int = _MIN_SENTENCE_CHARS) -> list[str]:
    """Split into sentences, dropping fragments too short to score meaningfully."""
    parts = _SENT_SPLIT.split(" ".join(text.split()))
    return [p.strip() for p in parts if len(p.strip()) >= min_chars]


class FinBertTextScorer(Connector):
    """Sentence-level financial tone. Implements the TextScorer protocol."""

    name = "text:finbert"

    def __init__(
        self,
        model_id: str = "ProsusAI/finbert",
        batch_size: int = 16,
        max_tokens: int = 512,
        device: str = "cpu",
        hf_token: str | None = None,
        cache_root: str = ".cache/callstress",
    ) -> None:
        self.model_id = model_id
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.device = device
        self.hf_token = hf_token
        self.cache = DiskCache(cache_root, "finbert")
        self._tok: Any | None = None
        self._model: Any | None = None
        self._label_index: dict[str, int] | None = None
        # Held after _load() so _probabilities does not re-import torch per batch.
        self._torch: Any | None = None

    # -- health ------------------------------------------------------------ #
    def health_check(self) -> HealthStatus:
        try:
            import transformers
        except ImportError:
            return self._missing("transformers", "pip install transformers torch")
        try:
            import torch  # noqa: F401
        except ImportError:
            return self._missing("torch", "pip install torch")
        return HealthStatus(
            self.name,
            True,
            f"model={self.model_id} device={self.device} (weights download on first use)",
            version=getattr(transformers, "__version__", None),
        )

    # -- model ------------------------------------------------------------- #
    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise DependencyMissing("transformers", self.name, "also needs torch") from exc

        log.info("loading FinBERT %s - first run downloads weights", self.model_id)
        kw: dict[str, Any] = {"token": self.hf_token} if self.hf_token else {}
        self._tok = AutoTokenizer.from_pretrained(self.model_id, **kw)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_id, **kw)
        model.eval()
        model.to(self.device)
        self._model = model

        # Resolve labels by NAME, never by position. See module docstring.
        id2label = getattr(model.config, "id2label", None)
        if not id2label:
            raise ConnectorError(
                f"{self.model_id} exposes no id2label mapping, so sentiment classes "
                "cannot be identified safely. Pick a model that declares its labels."
            )
        index = {str(v).strip().lower(): int(k) for k, v in id2label.items()}
        missing = {"positive", "negative", "neutral"} - set(index)
        if missing:
            raise ConnectorError(
                f"{self.model_id} does not expose the expected sentiment labels; "
                f"missing {sorted(missing)}, got {sorted(index)}. This scorer needs a "
                "positive/negative/neutral head."
            )
        self._label_index = index
        self._torch = torch
        log.info("FinBERT labels resolved: %s", index)

    # -- scoring ----------------------------------------------------------- #
    def _probabilities(self, sentences: list[str]) -> np.ndarray:
        """Return an (n, 3) array of probabilities ordered [negative, neutral, positive]."""
        self._load()
        if self._model is None or self._tok is None or self._label_index is None or self._torch is None:
            raise ConnectorError(
                f"{self.name} was not initialised; _load() did not populate the model"
            )
        torch = self._torch
        idx = self._label_index
        order = [idx["negative"], idx["neutral"], idx["positive"]]

        out: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(sentences), self.batch_size):
                batch = sentences[i : i + self.batch_size]
                enc = self._tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_tokens,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = self._model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                out.append(probs[:, order])
        return np.vstack(out) if out else np.empty((0, 3))

    def score(self, utterances: list[Utterance]) -> FeatureBlock:
        text = " ".join(u.text.strip() for u in utterances if u.text.strip())
        sentences = split_sentences(text)
        if not sentences:
            return FeatureBlock(
                kind="sentiment",
                values={},
                n_samples=0,
                notes="no sentence long enough to score",
            )

        parts = {
            "model": self.model_id,
            "text": sha256_text("\n".join(sentences)),
            "max_tokens": self.max_tokens,
        }
        cached = self.cache.get_array(parts)
        if cached is not None and cached.shape == (len(sentences), 3):
            probs = cached
            log.info("FinBERT cache hit (%d sentences)", len(sentences))
        else:
            probs = self._probabilities(sentences)
            self.cache.put_array(parts, probs)

        p_neg, p_neu, p_pos = probs[:, 0], probs[:, 1], probs[:, 2]
        # Argmax label per sentence, used for the share-style features.
        hard = np.argmax(probs, axis=1)

        values = {
            "p_negative_mean": float(np.mean(p_neg)),
            "p_positive_mean": float(np.mean(p_pos)),
            "p_neutral_mean": float(np.mean(p_neu)),
            # Net tone: positive minus negative. Higher is calmer / more upbeat.
            "net_tone": float(np.mean(p_pos) - np.mean(p_neg)),
            "negative_share": float(np.mean(hard == 0)),
            "positive_share": float(np.mean(hard == 2)),
            "neutral_share": float(np.mean(hard == 1)),
            # Within-call dispersion: a CEO swinging between upbeat and grim
            # reads differently from one who is uniformly flat.
            "tone_dispersion": float(np.std(p_pos - p_neg)),
            # Mean top-class probability: low values mean the model is unsure,
            # which is itself a sign of hedged, hard-to-classify language.
            "confidence_mean": float(np.mean(np.max(probs, axis=1))),
        }
        return FeatureBlock(
            kind="sentiment",
            values=values,
            n_samples=len(sentences),
            notes=f"{len(sentences)} sentences scored by {self.model_id}",
        )
