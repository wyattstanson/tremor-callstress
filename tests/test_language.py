"""Lexical features, sentence splitting, and FinBERT label handling."""
from __future__ import annotations

import numpy as np
import pytest

from callstress.connectors.text import FinBertTextScorer, split_sentences
from callstress.linguistic import (
    ASR_UNRELIABLE,
    _windowed_ttr,
    answer_latency_features,
    extract_linguistic_features,
)
from callstress.models import Section, Utterance


def _utt(text: str, start: float = 0.0, end: float = 30.0) -> Utterance:
    return Utterance(start=start, end=end, text=text, section=Section.QA)


def _long(text: str, repeats: int = 6) -> list[Utterance]:
    """Pad past the 50-word floor that extract_linguistic_features enforces."""
    return [_utt(text)] * repeats


class TestSentenceSplit:
    def test_splits_on_terminal_punctuation(self):
        got = split_sentences(
            "Revenue grew strongly this quarter. Margins expanded nicely too. "
            "We are pleased with that."
        )
        assert len(got) == 3

    def test_does_not_split_on_quarter_abbreviations(self):
        got = split_sentences(
            "We grew revenue in Q3. and expect more in the coming period ahead."
        )
        assert len(got) == 1

    def test_does_not_split_on_us_abbreviation(self):
        got = split_sentences("Our U.S. business performed well across all regions.")
        assert len(got) == 1

    def test_drops_short_fragments(self):
        got = split_sentences("Yes. No. Revenue grew strongly across the board.")
        assert all(len(s) >= 15 for s in got)

    def test_empty_input(self):
        assert split_sentences("") == []


class TestLinguisticFeatures:
    def test_requires_a_minimum_word_count(self):
        block = extract_linguistic_features([_utt("Too short to measure.")])
        assert block.values == {}
        assert "too few" in block.notes

    def test_empty_input(self):
        block = extract_linguistic_features([])
        assert block.values == {}
        assert "no text" in block.notes

    def test_detects_hedging(self):
        hedged = extract_linguistic_features(
            _long("We think margins might possibly improve and could perhaps "
                  "approximately stabilise, but we assume roughly flat results maybe.")
        )
        plain = extract_linguistic_features(
            _long("Revenue grew twelve percent. Margins expanded two hundred "
                  "basis points. We shipped the product on schedule this quarter.")
        )
        assert hedged.values["hedge_rate"] > plain.values["hedge_rate"]

    def test_detects_deflection_phrases(self):
        evasive = extract_linguistic_features(
            _long("As I said, we do not disclose that figure and it is too early "
                  "to tell, so at this point we will have to see what happens next.")
        )
        direct = extract_linguistic_features(
            _long("Gross margin was forty one percent, up from thirty eight percent, "
                  "driven by pricing and favourable mix across the whole portfolio.")
        )
        assert evasive.values["deflection_rate"] > direct.values["deflection_rate"]

    def test_pronoun_shift_is_measured(self):
        collective = extract_linguistic_features(
            _long("We believe our team delivered and we are proud of our results "
                  "because we executed on our plan and our customers rewarded us.")
        )
        personal = extract_linguistic_features(
            _long("I believe I delivered and I am proud of my results because I "
                  "executed on my plan and my customers rewarded me this quarter.")
        )
        assert collective.values["we_i_ratio"] > personal.values["we_i_ratio"]

    def test_we_i_ratio_is_finite_without_singular_pronouns(self):
        block = extract_linguistic_features(
            _long("We grew revenue and we expanded margins while we invested in "
                  "the platform and we returned capital to shareholders steadily.")
        )
        assert np.isfinite(block.values["we_i_ratio"])

    def test_negation_is_measured(self):
        block = extract_linguistic_features(
            _long("We did not grow and we cannot confirm anything, nothing is "
                  "settled, we have not decided and we will not comment further.")
        )
        assert block.values["negation_rate"] > 0

    def test_asr_unreliable_features_are_present_but_flagged(self):
        block = extract_linguistic_features(
            _long("Um, you know, I mean we sort of grew revenue, uh, kind of "
                  "steadily across the board this quarter, you know, broadly.")
        )
        for name in ASR_UNRELIABLE:
            assert name in block.values
            assert name in block.proxy
        assert "whisper" in block.notes.lower()

    def test_rates_are_per_thousand_words(self):
        """Doubling the text must not double a rate."""
        one = extract_linguistic_features(_long("We might possibly improve margins "
                                               "somewhat across the board here.", 6))
        two = extract_linguistic_features(_long("We might possibly improve margins "
                                               "somewhat across the board here.", 12))
        assert one.values["hedge_rate"] == pytest.approx(two.values["hedge_rate"], rel=0.02)


class TestWindowedTTR:
    def test_is_not_driven_by_length(self):
        """The reason we window: raw TTR falls mechanically as text grows."""
        vocab = [f"word{i}" for i in range(400)]
        short = vocab * 2       # 800 tokens
        long = vocab * 8        # 3200 tokens
        assert _windowed_ttr(short, 400) == pytest.approx(_windowed_ttr(long, 400), rel=0.01)

    def test_falls_with_repetition(self):
        varied = [f"w{i}" for i in range(800)]
        repetitive = ["same"] * 800
        assert _windowed_ttr(varied, 400) > _windowed_ttr(repetitive, 400)

    def test_handles_text_shorter_than_the_window(self):
        assert 0 < _windowed_ttr(["a", "b", "c"], 400) <= 1.0


class TestAnswerLatency:
    def test_empty_without_question_pairs(self):
        assert answer_latency_features([_utt("An answer with no question attached.")]) == {}

    def test_ratio_reflects_over_explaining(self):
        u = _utt("word " * 60)
        u.question_text = "How did margins do?"
        feats = answer_latency_features([u])
        assert feats["answer_question_word_ratio"] > 5
        assert feats["n_question_answer_pairs"] == 1


class _FakeOutput:
    def __init__(self, logits):
        self.logits = logits


class _FakeModel:
    """Returns fixed logits that strongly favour one class index."""

    def __init__(self, logits):
        self._logits = logits

    def __call__(self, **_kw):
        return _FakeOutput(self._logits)


class _FakeTokenizer:
    def __call__(self, batch, **_kw):
        import torch

        return {"input_ids": torch.ones(len(batch), 4, dtype=torch.long)}


class TestFinBertLabelOrdering:
    """The subtle bug this guards against.

    ProsusAI/finbert ships id2label = {0: positive, 1: negative, 2: neutral}.
    Any code that assumes negative is column 0, or that sorts labels
    alphabetically, inverts the sign of the whole sentiment signal while still
    producing plausible-looking numbers.
    """

    def _scorer(self, id2label: dict[int, str], favour_index: int) -> FinBertTextScorer:
        import torch

        logits = torch.full((2, 3), -5.0)
        logits[:, favour_index] = 5.0

        s = FinBertTextScorer(cache_root=".cache/test-finbert")
        s._tok = _FakeTokenizer()
        s._model = _FakeModel(logits)
        s._label_index = {v.lower(): k for k, v in id2label.items()}
        s._torch = torch
        return s

    def test_resolves_positive_by_name_not_position(self):
        # index 0 is POSITIVE in the real FinBERT config
        s = self._scorer({0: "positive", 1: "negative", 2: "neutral"}, favour_index=0)
        probs = s._probabilities(["a", "b"])
        # _probabilities returns columns ordered [negative, neutral, positive]
        assert probs[:, 2].mean() > 0.9, "positive probability landed in the wrong column"
        assert probs[:, 0].mean() < 0.1

    def test_resolves_negative_by_name_not_position(self):
        s = self._scorer({0: "positive", 1: "negative", 2: "neutral"}, favour_index=1)
        probs = s._probabilities(["a", "b"])
        assert probs[:, 0].mean() > 0.9, "negative probability landed in the wrong column"

    def test_handles_a_differently_ordered_model(self):
        """A model with the opposite layout must give the same answer."""
        s = self._scorer({0: "negative", 1: "neutral", 2: "positive"}, favour_index=0)
        probs = s._probabilities(["a", "b"])
        assert probs[:, 0].mean() > 0.9

    def test_rows_sum_to_one(self):
        s = self._scorer({0: "positive", 1: "negative", 2: "neutral"}, favour_index=1)
        probs = s._probabilities(["a", "b"])
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


class TestFinBertScorer:
    def test_empty_utterances_return_an_empty_block(self):
        s = FinBertTextScorer(cache_root=".cache/test-finbert")
        block = s.score([])
        assert block.values == {}
        assert block.n_samples == 0

    def test_text_too_short_to_split_returns_empty(self):
        s = FinBertTextScorer(cache_root=".cache/test-finbert")
        block = s.score([_utt("Yes.")])
        assert block.values == {}

    def test_health_check_reports_availability(self):
        s = FinBertTextScorer(cache_root=".cache/test-finbert")
        status = s.health_check()
        assert status.name == "text:finbert"
        assert isinstance(status.ok, bool)
