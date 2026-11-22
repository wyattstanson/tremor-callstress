"""Lexical stress markers. Pure Python - no model, no network.

This is deliberately not a connector: it crosses no external boundary, so it
needs no health check, no cache and no dependency guard.

What is measured, and why each one plausibly tracks stress:

    hedging          uncertainty under pressure              hedge_rate
    deflection       declining to answer the question        deflection_rate
    negation         defensive framing                       negation_rate
    pronoun shift    diffusing responsibility onto the team  we_i_ratio
    intensifiers     overclaiming to compensate              intensifier_rate
    verbosity        over-explaining a weak answer           words_per_answer
    lexical variety  cognitive load narrows vocabulary       type_token_ratio
    repair           restarting a sentence mid-thought       immediate_repeat_rate

An honest limitation, and the reason fillers are excluded from the composite
score by default:

    Whisper does not faithfully transcribe disfluencies. It is trained to
    produce clean, readable text and it drops most "um"s and "uh"s, repairs
    false starts, and tidies stammers. So a filler *rate* computed from a
    Whisper transcript mostly measures how aggressively the model cleaned up,
    not how much the speaker hesitated. The features are still computed and
    reported, because they are informative when you have a human transcript,
    but they sit in ASR_UNRELIABLE and the scorer leaves them out unless you
    opt in explicitly.

Silent hesitation is captured properly elsewhere: pause rate and pause duration
come from word timings in the acoustic connector, and Whisper's timings survive
its text cleanup.
"""
from __future__ import annotations

import re
from collections import Counter

from callstress.models import FeatureBlock, Utterance

# Features that an ASR transcript cannot measure trustworthily.
ASR_UNRELIABLE = ("filler_rate", "immediate_repeat_rate")

# --------------------------------------------------------------------------- #
# lexicons
# --------------------------------------------------------------------------- #
# Hedges and markers of uncertainty. Overlaps the Loughran-McDonald
# "uncertainty" category, restricted to terms that occur in spoken answers.
HEDGES = {
    "about", "approximately", "roughly", "around", "somewhat", "fairly", "relatively",
    "probably", "possibly", "perhaps", "maybe", "might", "may", "could", "would",
    "seems", "appears", "suggests", "tends", "generally", "typically", "usually",
    "likely", "unlikely", "uncertain", "unclear", "unsure", "assume", "assuming",
    "believe", "think", "guess", "estimate", "expect", "anticipate", "hopefully",
    "sort", "kind", "bit", "little", "somehow", "presumably", "arguably",
    "potentially", "conceivably", "ballpark", "directionally", "modestly",
}

# Phrases used to avoid answering. Multi-word, matched on the raw text.
DEFLECTIONS = [
    "as i said", "as i mentioned", "as we said", "like i said", "as i noted",
    "i can't comment", "i cannot comment", "we don't comment", "we do not comment",
    "we don't disclose", "we do not disclose", "we're not disclosing",
    "we're not going to", "we are not going to", "not going to get into",
    "too early to tell", "too early to say", "it's too early",
    "hard to say", "difficult to say", "hard to predict", "time will tell",
    "at this point", "at this time", "at this juncture", "going forward",
    "we'll have to see", "we will have to see", "we'll see", "remains to be seen",
    "more to come", "stay tuned", "we'll update you", "we will update you",
    "i don't have that", "i don't have the", "we haven't disclosed",
    "no update", "nothing to announce", "can't get into specifics",
    "without getting into", "i won't get into", "not something we",
    "that's not something", "i'd rather not", "we're not prepared to",
]

NEGATIONS = {
    "no", "not", "never", "none", "nothing", "neither", "nor", "cannot", "can't",
    "won't", "wouldn't", "shouldn't", "couldn't", "didn't", "doesn't", "don't",
    "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't",
    "without", "lack", "fail", "failed", "unable",
}

INTENSIFIERS = {
    "very", "really", "extremely", "absolutely", "completely", "totally",
    "incredibly", "tremendously", "hugely", "massively", "definitely",
    "certainly", "clearly", "obviously", "frankly", "honestly", "truly",
    "significantly", "substantially", "dramatically", "exceptionally",
}

FILLERS = [
    "um", "uh", "er", "ah", "hmm", "mm",
    "you know", "i mean", "sort of", "kind of", "like i say",
    "right?", "okay?", "if you will", "so to speak",
]

FIRST_SINGULAR = {"i", "me", "my", "mine", "myself", "i'm", "i've", "i'll", "i'd"}
FIRST_PLURAL = {"we", "us", "our", "ours", "ourselves", "we're", "we've", "we'll", "we'd"}

_WORD = re.compile(r"[a-z']+")
_SENT_END = re.compile(r"[.!?]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _phrase_count(low: str, phrases: list[str]) -> int:
    return sum(low.count(p) for p in phrases)


def _immediate_repeats(tokens: list[str]) -> int:
    """Count adjacent duplicate words - "the the", "we we" - a repair marker."""
    return sum(1 for a, b in zip(tokens, tokens[1:]) if a == b and len(a) > 1)


def extract_linguistic_features(utterances: list[Utterance]) -> FeatureBlock:
    """Per-1000-word rates plus a few ratios, over the given utterances."""
    texts = [u.text.strip() for u in utterances if u.text.strip()]
    if not texts:
        return FeatureBlock(
            kind="linguistic", values={}, n_samples=0, notes="no text to analyse"
        )

    joined = " ".join(texts)
    low = " ".join(joined.lower().split())
    tokens = _tokens(joined)
    n = len(tokens)
    if n < 50:
        return FeatureBlock(
            kind="linguistic",
            values={},
            n_samples=n,
            notes=f"only {n} words; too few for stable rates (need 50+)",
        )

    counts = Counter(tokens)
    per_k = 1000.0 / n

    hedge_n = sum(counts[w] for w in HEDGES)
    negation_n = sum(counts[w] for w in NEGATIONS)
    intensifier_n = sum(counts[w] for w in INTENSIFIERS)
    singular_n = sum(counts[w] for w in FIRST_SINGULAR)
    plural_n = sum(counts[w] for w in FIRST_PLURAL)
    deflection_n = _phrase_count(low, DEFLECTIONS)
    filler_n = _phrase_count(low, FILLERS)

    sentences = [s for s in _SENT_END.split(joined) if s.strip()]
    n_answers = max(1, len(texts))

    values = {
        "hedge_rate": hedge_n * per_k,
        "deflection_rate": deflection_n * per_k,
        "negation_rate": negation_n * per_k,
        "intensifier_rate": intensifier_n * per_k,
        # Pronoun shift. +1 in the denominator keeps this finite when a speaker
        # never says "I", which is common and not an error.
        "we_i_ratio": plural_n / (singular_n + 1.0),
        "first_singular_rate": singular_n * per_k,
        "first_plural_rate": plural_n * per_k,
        # Verbosity and structure
        "words_per_answer": n / n_answers,
        "words_per_sentence": (n / len(sentences)) if sentences else float("nan"),
        # Vocabulary narrowing under load. Computed on a fixed-size window so it
        # is comparable across answers of different length: type-token ratio
        # falls mechanically as text grows, which would otherwise make a long
        # Q&A section look less diverse than a short one by construction.
        "type_token_ratio": _windowed_ttr(tokens, window=400),
        # ASR-unreliable, reported but not scored by default
        "filler_rate": filler_n * per_k,
        "immediate_repeat_rate": _immediate_repeats(tokens) * per_k,
    }

    return FeatureBlock(
        kind="linguistic",
        values=values,
        n_samples=n,
        proxy=ASR_UNRELIABLE,
        notes=(
            f"{n} words across {n_answers} utterances. filler_rate and "
            "immediate_repeat_rate are excluded from the composite: Whisper "
            "normalises disfluencies away, so they measure the ASR, not the speaker."
        ),
    )


def _windowed_ttr(tokens: list[str], window: int = 400) -> float:
    """Mean type-token ratio over fixed-size windows.

    Raw TTR is length-dependent, so comparing a 2000-word Q&A against a
    600-word prepared section with plain TTR would measure length, not variety.
    """
    if len(tokens) < window:
        return len(set(tokens)) / len(tokens) if tokens else float("nan")
    ratios = [
        len(set(tokens[i : i + window])) / window
        for i in range(0, len(tokens) - window + 1, window)
    ]
    return sum(ratios) / len(ratios) if ratios else float("nan")


def answer_latency_features(utterances: list[Utterance]) -> dict[str, float]:
    """How long answers run relative to the questions that prompted them.

    Over-explaining is a documented stress response: a speaker who is
    uncomfortable with a question tends to talk around it at length.
    """
    pairs = [
        (len(_tokens(u.question_text)), len(_tokens(u.text)))
        for u in utterances
        if u.question_text and u.text
    ]
    pairs = [(q, a) for q, a in pairs if q > 0]
    if not pairs:
        return {}
    ratios = [a / q for q, a in pairs]
    return {
        "answer_question_word_ratio": sum(ratios) / len(ratios),
        "n_question_answer_pairs": float(len(pairs)),
    }
