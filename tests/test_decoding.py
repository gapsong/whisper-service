"""The decode policy as pure tables: prompt per language and the loop guard."""

import pytest

from app.decoding import (
    LOOP_COMPRESSION_RATIO,
    Attempt,
    Decoded,
    Quality,
    Step,
    final_text,
    first_attempt,
    next_step,
    quality_of,
    whisper_prompt,
)


@pytest.mark.parametrize(
    "hints, language, expected",
    [
        ("Flocta, Vercel", "de", "Diktat auf Deutsch: Flocta, Vercel"),
        ("Flocta, Vercel", "DE", "Diktat auf Deutsch: Flocta, Vercel"),
        ("Flocta, Vercel", "en", "Flocta, Vercel"),
        ("Flocta, Vercel", None, "Flocta, Vercel"),
        ("Flocta, Vercel", "", "Flocta, Vercel"),
        ("Flocta, Vercel", "fr", "Flocta, Vercel"),
        ("Flocta", "de", "Diktat auf Deutsch: Flocta"),
        ("  Flocta  ", "de", "Diktat auf Deutsch: Flocta"),
        (None, "de", None),
        ("", "de", None),
        ("   ", "de", None),
        (None, "en", None),
        (None, None, None),
    ],
)
def test_whisper_prompt(hints, language, expected):
    assert whisper_prompt(hints, language) == expected


@pytest.mark.parametrize(
    "prompt, expected",
    [
        ("Diktat auf Deutsch: Flocta", Attempt.PROMPTED),
        ("Flocta", Attempt.PROMPTED),
        (None, Attempt.UNPROMPTED),
        ("", Attempt.UNPROMPTED),
    ],
)
def test_first_attempt(prompt, expected):
    assert first_attempt(prompt) is expected


@pytest.mark.parametrize(
    "ratio, expected",
    [
        (0.0, Quality.CLEAN),
        (1.3, Quality.CLEAN),
        (LOOP_COMPRESSION_RATIO, Quality.CLEAN),  # whisper's rule is strictly greater
        (2.41, Quality.LOOP),
        (12.0, Quality.LOOP),
    ],
)
def test_quality_of(ratio, expected):
    assert quality_of(ratio) is expected


@pytest.mark.parametrize(
    "attempt, quality, expected",
    [
        (Attempt.PROMPTED, Quality.CLEAN, Step.ACCEPT),
        (Attempt.PROMPTED, Quality.LOOP, Step.RETRY_WITHOUT_PROMPT),
        (Attempt.UNPROMPTED, Quality.CLEAN, Step.ACCEPT),
        (Attempt.UNPROMPTED, Quality.LOOP, Step.GIVE_UP),
    ],
)
def test_next_step(attempt, quality, expected):
    assert next_step(attempt, quality) is expected


def segment(logprob, ratio):
    return {"avg_logprob": logprob, "compression_ratio": ratio}


@pytest.mark.parametrize(
    "result, expected_logprob, expected_ratio, expected_quality",
    [
        ({"text": " Hallo.", "segments": [segment(-0.2, 1.1)]}, -0.2, 1.1, Quality.CLEAN),
        # Two 30-second windows: the looping one decides.
        ({"text": " a b", "segments": [segment(-0.2, 1.1), segment(-0.1, 8.0)]}, -0.2, 8.0, Quality.LOOP),
        ({"text": "", "segments": []}, 0.0, 0.0, Quality.CLEAN),
        ({"text": ""}, 0.0, 0.0, Quality.CLEAN),
    ],
)
def test_decoded_from_whisper(result, expected_logprob, expected_ratio, expected_quality):
    decoded = Decoded.from_whisper(Attempt.PROMPTED, result)
    assert decoded.avg_logprob == expected_logprob
    assert decoded.compression_ratio == expected_ratio
    assert decoded.quality is expected_quality
    assert decoded.text == result["text"].strip()


def decoded(text, ratio, attempt=Attempt.PROMPTED):
    return Decoded(attempt=attempt, text=text, language="de", avg_logprob=-0.2, compression_ratio=ratio)


CLEAN = decoded("Hallo Welt.", 1.1)
LOOP = decoded("ja, ja, ja, ja, ja, ja", 9.0)
CLEAN_RETRY = decoded("Hallo Welt, ohne Prompt.", 1.2, Attempt.UNPROMPTED)
LOOP_RETRY = decoded("Welt, Welt, Welt, Welt", 3.0, Attempt.UNPROMPTED)


@pytest.mark.parametrize(
    "step, decodes, expected",
    [
        (Step.ACCEPT, (CLEAN,), "Hallo Welt."),
        (Step.ACCEPT, (LOOP, CLEAN_RETRY), "Hallo Welt, ohne Prompt."),
        (Step.GIVE_UP, (LOOP, LOOP_RETRY), ""),
        (Step.GIVE_UP, (decoded("ja, ja, ja, ja", 9.0, Attempt.UNPROMPTED),), ""),
    ],
)
def test_final_text(step, decodes, expected):
    assert final_text(step, decodes) == expected


def test_describe_has_numbers_and_never_the_text():
    line = decoded("Geheimer Text", 1.234).describe()
    assert line == "prompted(temperature=0.0 avg_logprob=-0.20 compression_ratio=1.23)"
