from __future__ import annotations

import io
from types import SimpleNamespace

import pytest


@pytest.fixture
def vocabulary(monkeypatch):
    from services import asr_vocabulary as av

    store = {av.PREF_KEY: "Nakamura\nOlaf Haas -> Olaf Hars\nHaas -> Hars\nHars -> Other"}
    monkeypatch.setattr(av.prefs, "get", lambda key, default=None: store.get(key, default))
    return av, store


def test_literal_longest_boundary_and_non_cascading(vocabulary):
    av, _ = vocabulary
    cfg = av.saved_vocabulary()
    assert cfg.correct("OLAF HAAS (Haas), Haasler.") == "Olaf Hars (Hars), Haasler."
    assert av.parse_vocabulary(r"foo.bar -> \1").correct("fooXbar foo.bar") == r"fooXbar \1"
    assert av.parse_vocabulary("").correct("Keep it.") == "Keep it."
    assert cfg.hint == "Nakamura"


@pytest.mark.parametrize("value", ["a ->", "-> b", "a -> b -> c", "a -> b\nA -> c", "x" * 4097, "x\n" * 65])
def test_bad_preference_leaves_transcript_unchanged(vocabulary, value):
    av, store = vocabulary
    with pytest.raises(ValueError):
        av.parse_vocabulary(value)
    store[av.PREF_KEY] = value
    assert av.saved_vocabulary().correct("a") == "a"


def test_hint_is_not_forwarded_to_remote_or_unsupported_backends(vocabulary):
    av, _ = vocabulary
    for engine in ("whisperx", "faster-whisper", "mlx-whisper", "openai-compat-asr", "nemo-parakeet", "sherpa-onnx-asr"):
        assert av.local_prompt(SimpleNamespace(id=engine), av.saved_vocabulary()) == (
            "Nakamura" if engine in ("faster-whisper", "mlx-whisper") else ""
        )


def test_dictation_final_applies_saved_corrections_without_llm(vocabulary):
    from services.dictation_cleanup import polish_dictation

    assert polish_dictation("Olaf Haas", "de", spoken_punctuation=False) == "Olaf Hars."


def test_new_reference_transcripts_reuse_raw_cache_but_refresh_rules_and_hint(vocabulary, monkeypatch, tmp_path):
    from collections import OrderedDict
    from services import asr_backend as ab

    av, store = vocabulary
    seen = []

    class Backend:
        id = "faster-whisper"

        def transcribe(self, audio, *, word_timestamps, initial_prompt=None):
            seen.append(initial_prompt)
            return {"text": "Olaf Haas"}

    audio = tmp_path / "source.wav"
    audio.write_bytes(b"fixture")
    monkeypatch.setattr(ab, "_ref_transcript_cache", OrderedDict())
    monkeypatch.setattr(ab, "_discover_reference_candidates", lambda: [Backend()])
    monkeypatch.setattr(ab, "ensure_backend_licence", lambda backend: None)
    assert ab.transcribe_reference(str(audio)) == "Olaf Hars"
    store[av.PREF_KEY] = "Nakamura\nOlaf Haas -> Olaf Hansen"
    assert ab.transcribe_reference(str(audio)) == "Olaf Hansen"
    assert seen == ["Nakamura"]
    store[av.PREF_KEY] = "Hansen\nOlaf Haas -> Olaf Hansen"
    assert ab.transcribe_reference(str(audio)) == "Olaf Hansen"
    assert seen == ["Nakamura", "Hansen"]


@pytest.mark.asyncio
async def test_file_transcribe_applies_vocab_without_changing_timestamps(vocabulary, monkeypatch):
    from fastapi import UploadFile
    from api.routers import capture
    from services import asr_backend as ab

    seen = []

    class Backend:
        id = "faster-whisper"

        def transcribe(self, audio, *, word_timestamps, initial_prompt=None):
            seen.append((word_timestamps, initial_prompt))
            return {"text": "Olaf Haas", "language": "de", "segments": [
                {"text": "Olaf Haas", "start": 1.0, "end": 2.0},
            ]}

    async def guard(pool, run, **kwargs):
        return run()

    async def deadline(*args, **kwargs):
        return 0

    monkeypatch.setattr(ab, "asr_model_missing_error", lambda **kwargs: None)
    monkeypatch.setattr(ab, "load_active_asr_backend", lambda **kwargs: Backend())
    monkeypatch.setattr(ab, "probe_transcribe_deadline", deadline)
    monkeypatch.setattr(ab, "run_transcribe_guarded", guard)
    result = await capture.transcribe_audio(
        UploadFile(filename="source.wav", file=io.BytesIO(b"fixture")),
        language="de", model=None, mode="accurate", refine=None,
        dictation=None, diarize=None, num_speakers=None,
    )
    assert result["text"] == "Olaf Hars."
    assert result["segments"] == [{"text": "Olaf Hars", "start": 1.0, "end": 2.0}]
    assert seen == [(True, "Nakamura")]

def test_preferences_route_round_trip(monkeypatch, vocabulary):
    from api.routers import dictation
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    _, store = vocabulary
    monkeypatch.setattr(dictation.prefs, "set_", store.__setitem__)
    app = FastAPI()
    app.include_router(dictation.router)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        endpoint = "/dictation/prefs"
        cfg = "Nakamura\nOlaf Haas -> Olaf Hars"
        assert client.post(endpoint, json={"asr_vocabulary": cfg}).status_code == 200
        assert client.get(endpoint).json()["asr_vocabulary"] == cfg
        assert client.post(endpoint, json={"asr_vocabulary": "Olaf Haas ->"}).status_code == 400
        assert client.get(endpoint).json()["asr_vocabulary"] == cfg
        assert client.post(endpoint, json={"asr_vocabulary": ""}).json()["asr_vocabulary"] == ""
