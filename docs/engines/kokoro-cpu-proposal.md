# Proposed Kokoro-82M ONNX CPU adapter (#4702)

This is an implementation and acceptance plan, not an available engine.
Kokoro via the current MLX-Audio picker remains an Apple Silicon path. The
existing Sherpa-ONNX desktop adapter constructs a VITS config, so pointing it at
a Kokoro bundle does not provide Kokoro support.

## First implementation

- Introduce the opt-in `kokoro` engine ID, separate from `mlx-audio` and
  `sherpa-onnx`. Advertise CPU only, preset voices only, no cloning, voice
  design, emotion, or native streaming until those capabilities are verified.
- Evaluate the official Sherpa-ONNX
  [Kokoro CPU example](https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-tts.py)
  in an isolated worker. Verify the pinned model bundle's language coverage,
  speaker-index order, required frontend files, model/voice licenses and asset
  hashes before adding it to the catalogue. Do not copy the existing MLX
  speaker roster onto a different ONNX export; the names and indices must
  agree with the selected bundle.
- Use the existing sidecar lifecycle for readiness, cancellation and cleanup.
  A status query may validate the declared manifest and local files but does
  not import the runtime or download models. Start with an operator-provisioned
  bundle. Only add an installer after release assets and license are verified.
- Map stable voice names and language codes through a pinned manifest. Separate
  Brazilian Portuguese from other Portuguese locales; declare only languages
  actually covered by the bundle and frontend. Reject unsupported languages,
  wrong voice/language combinations, missing assets and reference audio before
  synthesis instead of speaking with a different default.
- Populate the existing catalogue and /generate preset voice field. Do not
  add a second preference or a separate mobile-specific contract for this
  desktop opt-in.

## Acceptance

1. Offline deterministic tests: manifest/asset validation; no model load during
   enumeration; preset selection, invalid language and missing assets; no clone
   fallback; worker cancellation and file cleanup. Stub inference in CI.
2. On native Windows x64 and Linux x64, make cold and warmed CPU requests using
   pinned assets, no GPU runtime and no network. Verify nonempty, playable WAV,
   model-reported sample rate, and the expected speaker/language using
   explicitly selected English, Spanish and Brazilian Portuguese takes (and all
   other languages intended for launch). Unsupported combinations must fail
   clearly. Confirm support for each locale using the actual bundle.
3. Record median startup, first audio, real-time factor and peak RSS for the
   same scripts; compare with the current CPU baseline on the same hosts.
   Report the measured numbers and SPDX/asset notices before labeling the
   engine fastest or bundling it. Follow the
   [VoiceStudio engine acceptance checklist](../engine-acceptance.md).

## Reproducible candidate probe

The reporter's diagnostic can now be reproduced separately from the app. The
[`kokoro-onnx==0.6.1` package](https://pypi.org/project/kokoro-onnx/0.6.1/)
requires Python 3.10 through 3.13; use a separate virtual environment rather
than adding it to the app's Python 3.14 environment. Use the CPU package, not the
GPU extra. Record the transitive runtime versions when you run a native test.

`scripts/bench/kokoro_cpu_probe.py` accepts a directory with two existing assets
from the [upstream `model-files-v1.1` release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1):

| Asset | Bytes | SHA-256 |
| --- | ---: | --- |
| `kokoro-v1.0.int8.onnx` | 114119327 | `ae315a79b623f244700e4afb9246c46a26066782e049ba174bf3ba433970ee9c` |
| `voices-v1.0.bin` | 28214398 | `bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d` |

With that separate environment activated, use
`python scripts/bench/kokoro_cpu_probe.py /path/to/authorized-local-assets`.
The probe verifies both hashes first, uses ONNX Runtime's CPU provider with
two intra-op threads, and reports initialization, first-pass timings and
three-run warm medians for fixed English, Spanish and Brazilian Portuguese
sentences. The [package's provider example](https://github.com/thewh1teagle/kokoro-onnx/blob/main/examples/with_provider.py)
shows the explicit-session API used here. The probe downloads nothing,
writes no audio or settings, and does not enable an engine. A non-silent
24-kHz signal is a basic health gate, not evidence of pronunciation, speaker
identity, installed native integration or comparative speed. Fixture-only
tests use synthetic bytes and a fake engine:
`python -m pytest -q tests/test_kokoro_cpu_probe.py`.

The model repository declares Apache-2.0, but that is not proof of terms for
the separately packed voice bank or all of its contents.
[Upstream issue #214](https://github.com/thewh1teagle/kokoro-onnx/issues/214)
asks about this exact voice bank and is unresolved. Do not copy the bank into
VoiceStudio or wire up an installer until its redistribution terms and the
frontend components' notices are reviewed. Keep the Sherpa alternative open;
its published multilingual examples do not by themselves establish the
Brazilian Portuguese acceptance requirement.
