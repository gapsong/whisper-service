"""How whisper decodes one utterance: greedy only, a language-aware prompt,
and a repetition-loop guard that never samples.

mlx_whisper's default is a temperature fallback (0.0, 0.2, ... 1.0): when the
greedy pass looks bad (low avg_logprob or compression ratio > 2.4) it decodes
again with sampling and returns the t=1.0 pass if nothing passes. On noisy
German dictation the sampled passes drift into an English translation, and the
bare English word-list prompt makes that more likely. Measured with forced
`language="de"` on 130 noisy TTS clips: 34 of 650 runs came back in English
with the fallback, 0 of 260 with greedy decoding, the German prompt prefix
below and the loop guard; median WER unchanged.

So every decode here runs at temperature 0.0. The fallback had one real job,
breaking repetition loops; that is done by one more greedy decode without the
prompt (the prompt is what most often starts a loop), never by sampling.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Optional

GREEDY = 0.0

# whisper's own "too repetitive" threshold (compression_ratio_threshold).
LOOP_COMPRESSION_RATIO = 2.4

# Text put in front of the dictionary words, per forced language. A prompt in
# the spoken language keeps the decoder in that language; a bare list of
# (mostly English) product names pulls it towards English.
PROMPT_PREFIXES: Mapping[str, str] = {
    "de": "Diktat auf Deutsch: ",
}


def whisper_prompt(hints: Optional[str], language: Optional[str]) -> Optional[str]:
    """The initial_prompt for whisper: dictionary hints, prefixed for the language."""
    words = (hints or "").strip()
    prefix = PROMPT_PREFIXES.get((language or "").lower(), "")
    return prefix + words if words else None


class Attempt(Enum):
    PROMPTED = "prompted"
    UNPROMPTED = "unprompted"


class Quality(Enum):
    CLEAN = "clean"
    LOOP = "loop"


class Step(Enum):
    ACCEPT = "accept"
    RETRY_WITHOUT_PROMPT = "retry_without_prompt"
    GIVE_UP = "give_up"


_NEXT_STEP: Mapping[tuple[Attempt, Quality], Step] = {
    (Attempt.PROMPTED, Quality.CLEAN): Step.ACCEPT,
    (Attempt.PROMPTED, Quality.LOOP): Step.RETRY_WITHOUT_PROMPT,
    (Attempt.UNPROMPTED, Quality.CLEAN): Step.ACCEPT,
    # Greedy decoding is deterministic: the same input again loops again.
    (Attempt.UNPROMPTED, Quality.LOOP): Step.GIVE_UP,
}


def first_attempt(prompt: Optional[str]) -> Attempt:
    return Attempt.PROMPTED if prompt else Attempt.UNPROMPTED


def quality_of(compression_ratio: float) -> Quality:
    return Quality.LOOP if compression_ratio > LOOP_COMPRESSION_RATIO else Quality.CLEAN


def next_step(attempt: Attempt, quality: Quality) -> Step:
    return _NEXT_STEP[(attempt, quality)]


@dataclass(frozen=True)
class Decoded:
    """One greedy decode, reduced to what the guard and the log need."""

    attempt: Attempt
    text: str
    language: Optional[str]
    avg_logprob: float
    compression_ratio: float

    @classmethod
    def from_whisper(cls, attempt: Attempt, result: Mapping) -> "Decoded":
        segments = result.get("segments") or []
        return cls(
            attempt=attempt,
            text=result["text"].strip(),
            language=result.get("language"),
            # The worst 30-second window decides: one looping window is a loop.
            avg_logprob=min((s["avg_logprob"] for s in segments), default=0.0),
            compression_ratio=max((s["compression_ratio"] for s in segments), default=0.0),
        )

    @property
    def quality(self) -> Quality:
        return quality_of(self.compression_ratio)

    def describe(self) -> str:
        """Numbers only: the log must never contain what the user said."""
        return (
            f"{self.attempt.value}(temperature={GREEDY} avg_logprob={self.avg_logprob:.2f} "
            f"compression_ratio={self.compression_ratio:.2f})"
        )


def final_text(step: Step, decodes: tuple[Decoded, ...]) -> str:
    """What the user gets once the guard has stopped.

    Giving up returns empty text: a repetition loop pasted into the user's
    document is worse than nothing, and the client already handles "".
    Measured: 1 of 130 noisy clips looped with and without the prompt; both
    loops were 8-10 times longer than what was said and had no usable words.
    """
    return {Step.ACCEPT: decodes[-1].text, Step.GIVE_UP: ""}[step]
