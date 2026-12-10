"""Offline contract tests for the standalone Kokoro CPU candidate probe."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "bench" / "kokoro_cpu_probe.py"
)
_SPEC = importlib.util.spec_from_file_location("kokoro_cpu_probe", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


@pytest.fixture
def verified_assets(monkeypatch, tmp_path):
    payload = (b"model fixture", b"voices fixture")
    files = [tmp_path / name for name in probe.ASSETS]
    for path, wire in zip(files, payload, strict=True):
        path.write_bytes(wire)
    monkeypatch.setattr(
        probe,
        "ASSETS",
        {
            path.name: hashlib.sha256(wire).hexdigest()
            for path, wire in zip(files, payload, strict=True)
        },
    )
    return files


def test_rejects_bundle_changes_before_loading_sdk(
    monkeypatch, tmp_path, verified_assets
):
    def unexpected_call(*args):
        pytest.fail("A failed asset check must prevent SDK initialization")

    monkeypatch.setattr(probe, "load_engine", unexpected_call)
    verified_assets[1].unlink()
    with pytest.raises(ValueError, match="Missing candidate asset"):
        probe.probe(tmp_path)
    verified_assets[1].write_bytes(b"wrong bank")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        probe.probe(tmp_path)


def test_runs_labeled_locale_cases_and_reports_cold_and_warm(
    monkeypatch, tmp_path, verified_assets
):
    calls = []

    class StubEngine:
        def create(self, text, *, voice, speed, lang):
            calls.append((lang, voice, speed))
            return [0.2] * probe.SAMPLE_RATE, probe.SAMPLE_RATE

    def load(model, voices):
        assert [model, voices] == verified_assets
        return StubEngine()

    monkeypatch.setattr(probe, "load_engine", load)
    result = probe.probe(tmp_path)
    expected = [
        ("en-us", "af_heart", 1.0),
        ("es", "ef_dora", 1.0),
        ("pt-br", "pf_dora", 1.0),
    ]
    assert calls == expected * 4
    assert result["warm_batches"] == 3
    assert [row["audio_s"] for row in result["first_batch"]] == [1.0, 1.0, 1.0]
    assert [row["language"] for row in result["warm"]] == [
        lang for lang, _, _ in expected
    ]


@pytest.mark.parametrize(
    ("samples", "rate"),
    [
        ([], 24_000),
        ([0.2], 22_050),
        ([0.0], 24_000),
        ([float("inf")], 24_000),
    ],
)
def test_rejects_invalid_synthesis(samples, rate):
    class StubEngine:
        def create(self, text, **kwargs):
            return samples, rate

    with pytest.raises(ValueError, match="Invalid audio"):
        probe.render_batch(StubEngine())


def test_loader_selects_cpu_session_without_auto_device_fallback(
    monkeypatch, verified_assets
):
    model, voices = verified_assets
    inputs = []
    worker = object()

    class Session:
        def __init__(self, path, *, sess_options, providers):
            inputs.append((path, sess_options.intra_op_num_threads, providers))

        def get_providers(self):
            return ["CPUExecutionProvider"]

    def from_session(session, bank):
        assert isinstance(session, Session)
        assert bank == str(voices)
        return worker

    monkeypatch.setattr(probe, "version", lambda _: "0.6.1")
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=Session),
    )
    monkeypatch.setitem(
        sys.modules,
        "kokoro_onnx",
        SimpleNamespace(Kokoro=SimpleNamespace(from_session=from_session)),
    )
    assert probe.load_engine(model, voices) is worker
    assert inputs == [(str(model), 2, ["CPUExecutionProvider"])]
