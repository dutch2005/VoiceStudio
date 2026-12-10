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
