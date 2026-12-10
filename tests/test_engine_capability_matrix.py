"""Speech discovery advertises the same TTS capabilities the catalogue uses."""
from fastapi import FastAPI
from fastapi.testclient import TestClient


def test_speech_discovery_links_to_tts_matrix():
    from api.routers import speech_platform

    app = FastAPI()
    app.include_router(speech_platform.router)
    with TestClient(app) as client:
        for path in ("/v1/audio/capabilities", "/.well-known/voicestudio-speech"):
            response = client.get(path)
            assert response.status_code == 200
            assert response.json()["endpoints"]["tts_engine_capabilities"] == {
                "path": "/engines/tts",
                "transport": "http",
                "method": "GET",
                "protocol": "voicestudio.tts-engine-capabilities.v1",
            }


def test_tts_row_derives_capabilities_without_treating_unknowns_as_support():
    from api.public_engine_metadata import tts_engine_capabilities

    metadata = tts_engine_capabilities({
        "id": "test", "supports_cloning": None, "supports_voice_design": True,
        "supports_voice_conversion": True, "expression_caps": {
            "emotion": "direction", "tags": ["[breath]"],
        },
        "gpu_compat": ["cuda", "cpu"], "min_vram_gb": 6.0,
        "isolation_mode": "subprocess", "catalogue_language_codes": ["en", "pt"],
    })
    assert metadata == {
        "language_codes": ["en", "pt"],
        "modes": ["design", "instruct", "voice_conversion"],
        "jobs": ["voice_design", "expressive", "cpu"],
        "native_reaction_tags": ["[breath]"],
        "platforms": ["cuda", "cpu"], "isolation_mode": "subprocess",
        "recommended_vram_gb": 6.0, "quantizations_endpoint": None,
        "docs_url": None,
    }


def test_tts_matrix_keeps_missing_floors_and_dynamic_languages_unknown():
    from api.public_engine_metadata import tts_engine_capabilities

    metadata = tts_engine_capabilities({"id": "omnivoice-gguf"})
    assert metadata["quantizations_endpoint"] == "/engines/omnivoice-gguf/quants"
    assert metadata["recommended_vram_gb"] is None
    assert metadata["language_codes"] is None
    assert metadata["modes"] == []
    assert metadata["jobs"] == []


def test_catalogue_route_serves_the_descriptor_without_exposing_internal_fields(monkeypatch):
    from api.routers import engines
    from services import tts_backend

    monkeypatch.setattr(tts_backend, "active_backend_id", lambda: "test")
    monkeypatch.setattr(tts_backend, "list_backends", lambda: [
        {
            "id": "test", "reason": "not installed",
            "supports_cloning": True, "gpu_compat": ["cpu"],
            "catalogue_language_codes": ["en"],
        },
    ])
    monkeypatch.setattr(tts_backend, "output_sample_rate", lambda _id: None)
    monkeypatch.setattr(tts_backend, "language_options", lambda _id: None)
    monkeypatch.setattr(tts_backend, "rendered_dialects", lambda _id: None)
    app = FastAPI()
    app.include_router(engines.router)
    with TestClient(app) as client:
        response = client.get("/engines/tts")
    assert response.status_code == 200
    (row,) = response.json()["backends"]
    assert row["capabilities"]["language_codes"] == ["en"]
    assert row["capabilities"]["jobs"] == ["voice_cloning", "cpu"]
    assert "catalogue_language_codes" not in row
