"""Unit tests for custom dictionary normalization, replacements, and disk persistence."""

import json
import os

import pytest

from app.dictionary import (
    MAX_ENTRY_LENGTH,
    MAX_WORDS,
    DictionaryData,
    DictionaryStore,
    DictionaryValidationError,
)


def test_normalize_trims_and_deduplicates_case_insensitively():
    data = DictionaryData.normalize(
        words=["  Supabase ", "supabase", "", "   ", "Kubernetes", "KUBERNETES"],
        replacements={" Super base ": " Supabase ", "super base": "Supabase", "": "x", "y": "   "},
    )
    assert data.words == ("Supabase", "Kubernetes")
    assert dict(data.replacements) == {"super base": "Supabase"}
    assert data.initial_prompt() == "Supabase, Kubernetes"


def test_empty_words_yields_none_initial_prompt():
    assert DictionaryData().initial_prompt() is None


def test_replacements_are_case_insensitive_and_respect_word_boundaries():
    data = DictionaryData.normalize(
        replacements={
            "Super base": "Supabase",
            "base": "BASE",
        }
    )
    # "Super base" (longer) wins over "base"; "baseline" must not be touched.
    assert data.apply_replacements("Use super base for baseline, or Base.") == (
        "Use Supabase for baseline, or BASE."
    )


def test_replacements_do_not_interpret_regex_backreferences():
    data = DictionaryData.normalize(replacements={"foo": r"\1\g<0>"})
    assert data.apply_replacements("foo bar") == r"\1\g<0> bar"


def test_validation_rejects_oversized_entries():
    with pytest.raises(DictionaryValidationError):
        DictionaryData.normalize(words=["a" * (MAX_ENTRY_LENGTH + 1)])

    with pytest.raises(DictionaryValidationError):
        DictionaryData.normalize(words=[f"w{i}" for i in range(MAX_WORDS + 1)])


def test_store_roundtrip_and_external_edit_reload(tmp_path):
    path = tmp_path / "nested" / "dictionary.json"
    store = DictionaryStore(path)

    # Missing file yields empty dictionary.
    assert store.load() == DictionaryData()

    saved = store.save(
        DictionaryData.normalize(
            words=["Supabase", "Scaleway"],
            replacements={"Super base": "Supabase"},
        )
    )
    assert saved.words == ("Supabase", "Scaleway")
    assert path.exists()
    assert store.load() == saved

    # Simulate a manual edit in an editor (bump mtime to guarantee cache miss).
    path.write_text(
        json.dumps({"words": ["Supabase", "Kubernetes"], "replacements": {"Kube net": "Kubernetes"}}),
        encoding="utf-8",
    )
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    reloaded = store.load()
    assert reloaded.words == ("Supabase", "Kubernetes")
    assert dict(reloaded.replacements) == {"Kube net": "Kubernetes"}


def test_store_ignores_malformed_json_gracefully(tmp_path):
    path = tmp_path / "dictionary.json"
    path.write_text("{not valid json", encoding="utf-8")
    store = DictionaryStore(path)
    assert store.load() == DictionaryData()
