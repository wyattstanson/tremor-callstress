"""Generate synthetic earnings calls with Windows SAPI, for end-to-end testing.

Why this exists: the pipeline cannot be verified without audio, and real
earnings-call audio has no ground truth for "how stressed was the CEO". So we
synthesise calls where the prosodic contrast between prepared remarks and Q&A is
something we chose, then check the detector recovers the ordering we built in.

WHAT THIS DOES AND DOES NOT VALIDATE

  validates    the whole chain runs: decode -> Whisper -> word timings ->
               librosa -> FinBERT -> differencing -> panel z-scores, and that
               the composite responds in the right DIRECTION to slower speech,
               longer pauses and raised pitch in the Q&A section.

  does NOT     that the score measures human stress. Text-to-speech has no
  validate     emotional state. Three synthetic calls say nothing about whether
               a real CEO's voice predicts a real stock move - only that the
               instrument reacts to the signal it claims to react to.

Each call is built segment by segment so pause lengths are exact rather than
whatever the synthesiser felt like, which matters because the timing features
are computed from inter-word gaps.
"""
from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

MANAGEMENT_VOICE = "Microsoft David Desktop"
ANALYST_VOICE = "Microsoft Zira Desktop"
TARGET_SR = 16_000


@dataclass
class Segment:
    text: str
    voice: str = MANAGEMENT_VOICE
    rate: int = 0           # SAPI rate, -10..10
    pitch: str = "+0%"      # SSML prosody pitch
    gap_after: float = 0.2  # seconds of silence appended


def _ssml(seg: Segment) -> str:
    text = (
        seg.text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
    return (
        "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' "
        f"xml:lang='en-US'><voice name='{seg.voice}'>"
        f"<prosody pitch='{seg.pitch}'>{text}</prosody></voice></speak>"
    )


def synthesize(segments: list[Segment], out_path: Path) -> float:
    """Render segments to one mono 16 kHz WAV. Returns duration in seconds."""
    tmpdir = Path(tempfile.mkdtemp(prefix="callstress_tts_"))
    ps_lines = [
        "Add-Type -AssemblyName System.Speech",
        "$ErrorActionPreference = 'Stop'",
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
    ]
    for i, seg in enumerate(segments):
        wav = tmpdir / f"seg{i:03d}.wav"
        ssml_file = tmpdir / f"seg{i:03d}.xml"
        ssml_file.write_text(_ssml(seg), encoding="utf-8")
        ps_lines += [
            f"$s.Rate = {seg.rate}",
            f"$s.SetOutputToWaveFile('{wav}')",
            f"$s.SpeakSsml([IO.File]::ReadAllText('{ssml_file}'))",
        ]
    ps_lines += ["$s.SetOutputToNull()", "$s.Dispose()", "Write-Output 'done'"]

    script = tmpdir / "speak.ps1"
    script.write_text("\n".join(ps_lines), encoding="utf-8")
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"SAPI failed: {proc.stderr[:600]}")

    pieces: list[np.ndarray] = []
    for i, seg in enumerate(segments):
        wav = tmpdir / f"seg{i:03d}.wav"
        if not wav.exists():
            raise RuntimeError(f"segment {i} was not rendered: {wav}")
        data, sr = sf.read(str(wav), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != TARGET_SR:
            import librosa

            data = librosa.resample(data, orig_sr=sr, target_sr=TARGET_SR)
        pieces.append(np.asarray(data, dtype=np.float32))
        pieces.append(np.zeros(int(seg.gap_after * TARGET_SR), dtype=np.float32))

    audio = np.concatenate(pieces)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio, TARGET_SR)
    return len(audio) / TARGET_SR


# --------------------------------------------------------------------------- #
# call scripts
# --------------------------------------------------------------------------- #
_INTRO = [
    "Good morning, and welcome to the fourth quarter earnings conference call.",
    "Joining us today are Jane Harper, Chief Executive Officer, "
    "and Mark Delgado, Chief Financial Officer.",
    # The handoff is not decoration. Prepared remarks carry no speaker labels,
    # so this sentence is the only thing that tells the pipeline who is reading
    # the script - and `diarize.select_spans` excludes a prepared section it
    # cannot attribute, rather than differencing the CEO's answers against a
    # mixture of voices. A fixture without a handoff is unscorable, which is
    # also true of a real call, so leaving it out made the fixture unrealistic
    # in exactly the dimension the audio path depends on.
    "I will now turn the call over to Jane Harper, Chief Executive Officer.",
]

_PREPARED = [
    "Revenue for the quarter was four hundred and twelve million dollars, "
    "an increase of fourteen percent year over year.",
    "Gross margin expanded to sixty one percent, up two hundred basis points, "
    "driven by favourable product mix and disciplined pricing.",
    "Operating income was eighty four million dollars, and we generated "
    "sixty seven million dollars of free cash flow in the period.",
    "We added nine hundred new enterprise customers, and net revenue retention "
    "remained strong at one hundred and sixteen percent.",
    "Our balance sheet remains solid, with three hundred million dollars in cash "
    "and no outstanding debt at quarter end.",
]

_CUE = "We will now begin the question-and-answer session."


# Each answer is a LIST of sentences, rendered as separate segments so the
# hesitation gap lands *inside* the answer. An earlier version put the extra
# silence only between turns, where the within-answer pause features never saw
# it - and the timing channel came out flat as a result.
_QA_PAIRS = [
    (
        "Our next question comes from Alex Chen with Northbridge Research.",
        "Thanks for taking my question. Can you walk through the drivers of "
        "margin expansion and whether that level is sustainable next year?",
        [
            "Thanks Alex.",
            "We think margin could possibly hold around this level,",
            "although it is probably too early to say with real confidence.",
            "As I mentioned, mix was favourable this quarter,",
            "and we are not going to guide beyond what we already disclosed.",
        ],
    ),
    (
        "Our next question comes from Priya Raman with Lakeside Capital.",
        "On the enterprise side, how should we think about the pipeline "
        "heading into the first quarter?",
        [
            "Yeah, so, the pipeline is roughly in line with what we expected,",
            "maybe somewhat better in certain segments.",
            "We do not disclose pipeline figures,",
            "and at this point we will have to see how the quarter develops",
            "before we say anything more definitive about the full year.",
        ],
    ),
    (
        "Our next question comes from Daniel Okafor with Harrow Securities.",
        "Can you comment on the competitive environment and pricing pressure?",
        [
            "Sure. Competition is always present,",
            "and frankly it is difficult to predict how pricing evolves.",
            "We believe our position is relatively strong,",
            "but I would rather not get into specifics on individual deals",
            "or discount levels during this particular quarter.",
        ],
    ),
    (
        "Our next question comes from Sofia Marchetti with Vantage Partners.",
        "How are you thinking about operating expense growth from here?",
        [
            "That is a fair question.",
            "We are going to remain disciplined, broadly speaking,",
            "though it is hard to say exactly where we land for the year.",
            "We have not committed to a specific expense target,",
            "and I do not want to get ahead of our planning process.",
        ],
    ),
    (
        "Our next question comes from Tom Birkeland with Castle Equity.",
        "Any update on the integration of the acquisition you closed last year?",
        [
            "Nothing really new to announce on that front today.",
            "Integration is progressing more or less as planned,",
            "but we are not disclosing separate figures for that business.",
            "Time will tell how the synergies ultimately play out,",
            "and we will update you when there is something concrete to share.",
        ],
    ),
]


def _qa_segments(rate: int, pitch: str, intra_gap: float, pair_indices: list[int]) -> list[Segment]:
    """Q&A turns. `rate`, `pitch` and `intra_gap` affect management answers only.

    The analyst and operator are rendered at a fixed rate with a different
    voice, so their delivery never varies between calls. Any separation the
    detector finds has to come from the management answers.
    """
    out: list[Segment] = []
    for idx in pair_indices:
        operator, question, answer_lines = _QA_PAIRS[idx]
        out.append(Segment(operator, ANALYST_VOICE, rate=0, gap_after=0.3))
        out.append(Segment(question, ANALYST_VOICE, rate=0, gap_after=0.4))
        for j, line in enumerate(answer_lines):
            last = j == len(answer_lines) - 1
            out.append(
                Segment(
                    line,
                    MANAGEMENT_VOICE,
                    rate=rate,
                    pitch=pitch,
                    gap_after=0.5 if last else intra_gap,
                )
            )
    return out


PROFILES = {
    # SAPI rate, SSML pitch, silence between sentences WITHIN an answer
    "calm": (0, "+0%", 0.10),
    "tense": (-2, "+6%", 0.55),
    "strained": (-4, "+12%", 1.10),
}


def build_call(level: str, instance: int = 0) -> list[Segment]:
    """One call. Identical words per level; delivery varies by level.

    `instance` rotates which four of the five Q&A pairs are used, so two calls
    at the same stress level are not byte-identical audio - a panel of
    duplicates would have zero within-level variance and tell us nothing.
    """
    rate, pitch, intra_gap = PROFILES[level]
    pair_indices = [(instance + k) % len(_QA_PAIRS) for k in range(4)]

    segs = [Segment(t, MANAGEMENT_VOICE, rate=0, gap_after=0.25) for t in _INTRO]
    segs += [Segment(t, MANAGEMENT_VOICE, rate=0, gap_after=0.25) for t in _PREPARED]
    segs.append(Segment(_CUE, ANALYST_VOICE, rate=0, gap_after=0.4))
    segs += _qa_segments(rate, pitch, intra_gap, pair_indices)
    return segs


def main() -> int:
    out_dir = Path("data/audio")
    rows = []

    # Two calls per stress level. Six is still far too few to infer anything
    # about markets - the pipeline will correctly report UNDERPOWERED - but it
    # is enough to see whether same-level calls land near each other and
    # different levels separate.
    # Real tickers so the market side exercises real data. The audio is
    # synthetic, so any stress/return relationship found here is meaningless by
    # construction: this run tests plumbing and direction, nothing more.
    plan = [
        ("calm", 0, "MSFT", "Calm Industries A", "2026-02-05", "after_close"),
        ("calm", 1, "JNJ", "Calm Industries B", "2026-02-10", "before_open"),
        ("tense", 0, "AAPL", "Tense Corp A", "2026-02-12", "after_close"),
        ("tense", 1, "PEP", "Tense Corp B", "2026-02-17", "after_close"),
        ("strained", 0, "KO", "Strained PLC A", "2026-02-19", "before_open"),
        ("strained", 1, "CSCO", "Strained PLC B", "2026-02-24", "after_close"),
    ]

    for level, instance, ticker, company, call_date, timing in plan:
        call_id = f"synthetic_{level}_{instance}"
        path = out_dir / f"{call_id}.wav"
        print(f"synthesising {call_id} -> {path}", flush=True)
        dur = synthesize(build_call(level, instance), path)
        print(f"  {dur:.1f}s", flush=True)
        rows.append(
            {
                "call_id": call_id,
                "ticker": ticker,
                "company": company,
                "call_date": call_date,
                "timing": timing,
                "audio_path": str(path).replace("\\", "/"),
                "ceo_name": "Jane Harper",
                "fiscal_period": "Q4 2025",
            }
        )

    manifest = Path("data/calls_synthetic.csv")
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {manifest} ({len(rows)} calls)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
