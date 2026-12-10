"""CUDA Qwen3-TTS adapters for locally provisioned checkpoints."""
from collections import OrderedDict
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from threading import Lock

import torch

from services.tts_backend import TTSBackend, TTSInputError


class QwenCUDABackend(TTSBackend):
    id = "qwen3-tts"
    display_name = "Qwen3-TTS Base"
    gpu_compat = ("cuda",)
    supports_voice_design = False
    supports_generation_seed = True
    supports_num_step = False
    supports_guidance_scale = False
    model_env = "VOICESTUDIO_QWEN_CUDA_MODEL"
    sample_rate = 24000
    languages = dict(en="English", de="German", fr="French", es="Spanish",
                     it="Italian", pt="Portuguese", ru="Russian", zh="Chinese",
                     ja="Japanese", ko="Korean")
    catalogue_language_codes = tuple(languages)

    def __init__(self):
        self._model = None
        self._prompts = OrderedDict()
        self._load_lock = Lock()
        self._lock = Lock()

    @property
    def supported_languages(self):
        return list(self.catalogue_language_codes)

    @classmethod
    def is_available(cls):
        from importlib.util import find_spec

        path = os.environ.get("VOICESTUDIO_QWEN_CUDA_MODEL")
        if not path or not (Path(path) / "config.json").is_file():
            return False, "Set VOICESTUDIO_QWEN_CUDA_MODEL to a local Qwen3-TTS Base checkpoint."
        if not torch.cuda.is_available() or find_spec("faster_qwen3_tts") is None:
            return False, "Requires CUDA and faster-qwen3-tts."
        return True, "ready"

    def _ensure_loaded(self):
        with self._load_lock:
            if self._model is None:
                from faster_qwen3_tts import FasterQwen3TTS

                engine = FasterQwen3TTS.from_pretrained(
                    os.environ[self.model_env], local_files_only=True,
                )
                model = engine.model.model
                # The prompt encoder receives mel features in the main model
                # dtype. Keep its convolution weights and biases in that dtype.
                model.speaker_encoder.to(dtype=model.dtype)
                self._model = engine

    def unload(self):
        self._prompts.clear()
        super().unload()

    def can_stream(self, **kw):
        return kw.get("speed", 1.0) == 1.0 and kw.get("duration") is None

    def stream_audio(self, text, *, ref_audio=None, ref_text=None, language=None,
                     seed=None, **kw):
        import numpy as np
        import soundfile as sf

        if not ref_audio or not ref_text:
            raise TTSInputError("Qwen3-TTS Base requires a voice reference and transcript.")
        code = self._check_language(language)
        try:
            audio = Path(ref_audio).read_bytes()
        except OSError as exc:
            raise TTSInputError("The reference audio file is missing or unreadable.") from exc
        key = (sha256(audio).digest(), ref_text)
        self._ensure_loaded()
        # A native response can hold the engine across network writes.
        # Buffered callers must not park the shared GPU worker behind it.
        if not self._lock.acquire(blocking=False):
            from services.model_manager import GpuPoolBusyError

            raise GpuPoolBusyError("Qwen3-TTS Base is already generating speech.", retry_after=1)
        try:
            if key not in self._prompts:
                try:
                    samples, rate = sf.read(BytesIO(audio), dtype="float32", always_2d=True)
                except (ValueError, sf.LibsndfileError) as exc:
                    raise TTSInputError("The reference audio file could not be decoded.") from exc
                self._prompts[key] = self._model.model.create_voice_clone_prompt(
                    ref_audio=(samples.mean(axis=1), rate), ref_text=ref_text,
                )
                if len(self._prompts) > 8:
                    self._prompts.popitem(last=False)
            self._prompts.move_to_end(key)
            with torch.random.fork_rng(devices=[0], enabled=seed is not None):
                if seed is not None:
                    torch.manual_seed(seed)
                chunks = self._model.generate_voice_clone_streaming(
                    text=text, language=self.languages.get(code, "Auto"),
                    voice_clone_prompt=self._prompts[key],
                    chunk_size=8, non_streaming_mode=True,
                )
                with closing(chunks):
                    for audio, rate, _ in chunks:
                        if rate != self.sample_rate:
                            raise RuntimeError(f"Unexpected Qwen sample rate {rate}")
                        if len(audio):
                            yield torch.from_numpy(np.array(audio, dtype=np.float32, copy=True)).reshape(1, -1)
        finally:
            self._lock.release()

    def generate(self, text, **kw):
        if not self.can_stream(**kw):
            raise TTSInputError("Qwen3-TTS Base requires default speed and duration.")
        chunks = list(self.stream_audio(text, **kw))
        if not chunks:
            raise RuntimeError("Qwen3-TTS Base produced no audio.")
        return torch.cat(chunks, dim=-1)


class _QwenPromptedCUDA(QwenCUDABackend):
    """Voice variants that do not use Base-only reference conditioning."""

    supports_cloning = False
    # Both variants accept native prose; only CustomVoice takes it as style
    # applied to a built-in timbre rather than as the design itself.
    supports_instruct = True

    @classmethod
    def _checkpoint_error(cls):
        configured = os.environ.get(cls.model_env)
        if not configured:
            return f"Set {cls.model_env} to a local {cls.display_name} 1.7B checkpoint."
        try:
            config = json.loads((Path(configured) / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return f"Cannot read the local {cls.display_name} config.json."
        if not isinstance(config, dict) or (
            config.get("model_type"), config.get("tts_model_type"), config.get("tts_model_size")
        ) != ("qwen3_tts", cls.model_variant, "1b7"):
            return f"{cls.model_env} must point to a {cls.display_name} 1.7B checkpoint."
        return None

    @classmethod
    def is_available(cls):
        from importlib.util import find_spec

        error = cls._checkpoint_error()
        if error:
            return False, error
        if not torch.version.cuda or torch.version.hip or not torch.cuda.is_available():
            return False, "Requires NVIDIA CUDA (not ROCm)."
        if find_spec("faster_qwen3_tts") is None:
            return False, "Requires faster-qwen3-tts."
        return True, "ready"

    def _ensure_loaded(self):
        with self._load_lock:
            if self._model is not None:
                return
            ok, reason = self.is_available()
            if not ok:
                raise TTSInputError(reason)
            from faster_qwen3_tts import FasterQwen3TTS

            engine = FasterQwen3TTS.from_pretrained(
                os.environ[self.model_env], local_files_only=True,
            )
            if not callable(getattr(engine, self.streaming_method, None)):
                raise TTSInputError(
                    f"Installed faster-qwen3-tts does not provide {self.streaming_method}."
                )
            self._model = engine

    def stream_audio(self, text, *, ref_audio=None, ref_text=None, language=None,
                     instruct=None, voice=None, seed=None, **kw):
        import numpy as np

        if ref_audio or ref_text:
            raise TTSInputError(f"{self.display_name} does not accept a voice reference.")
        controls = self._voice_controls((instruct or "").strip(), voice)
        code = self._check_language(language)
        self._ensure_loaded()
        if not self._lock.acquire(blocking=False):
            from services.model_manager import GpuPoolBusyError

            raise GpuPoolBusyError(f"{self.display_name} is already generating speech.", retry_after=1)
        try:
            render = getattr(self._model, self.streaming_method)
            with torch.random.fork_rng(devices=[0], enabled=seed is not None):
                if seed is not None:
                    torch.manual_seed(seed)
                chunks = render(
                    text=text, language=self.languages.get(code, "Auto"),
                    chunk_size=8, non_streaming_mode=True, **controls,
                )
                with closing(chunks):
                    for audio, rate, _ in chunks:
                        if rate != self.sample_rate:
                            raise RuntimeError(f"Unexpected Qwen sample rate {rate}")
                        if len(audio):
                            yield torch.from_numpy(np.array(audio, dtype=np.float32, copy=True)).reshape(1, -1)
        finally:
            self._lock.release()

    def generate(self, text, **kw):
        if not self.can_stream(**kw):
            raise TTSInputError(f"{self.display_name} requires default speed and duration.")
        chunks = list(self.stream_audio(text, **kw))
        if not chunks:
            raise RuntimeError(f"{self.display_name} produced no audio.")
        return torch.cat(chunks, dim=-1)


class QwenVoiceDesignCUDA(_QwenPromptedCUDA):
    id = "qwen3-tts-design"
    display_name = "Qwen3-TTS VoiceDesign"
    model_env = "VOICESTUDIO_QWEN_CUDA_DESIGN_MODEL"
    model_variant = "voice_design"
    streaming_method = "generate_voice_design_streaming"
    supports_voice_design = True

    def _voice_controls(self, instruct, voice):
        if not instruct:
            raise TTSInputError("Qwen3-TTS VoiceDesign requires a voice description.")
        if voice:
            raise TTSInputError("Qwen3-TTS VoiceDesign does not use a preset voice.")
        return {"instruct": instruct}


class QwenCustomVoiceCUDA(_QwenPromptedCUDA):
    id = "qwen3-tts-custom"
    display_name = "Qwen3-TTS CustomVoice"
    model_env = "VOICESTUDIO_QWEN_CUDA_CUSTOM_MODEL"
    model_variant = "custom_voice"
    streaming_method = "generate_custom_voice_streaming"
    supports_preset_style = True
    PRESET_VOICES = (
        "Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden", "Ono_Anna", "Sohee",
    )
    DEFAULT_VOICE = "Ryan"

    def _voice_controls(self, instruct, voice):
        speaker = voice or self.DEFAULT_VOICE
        if speaker not in self.PRESET_VOICES:
            raise TTSInputError(f"Unsupported Qwen3-TTS speaker: {speaker!r}.")
        return {"speaker": speaker, "instruct": instruct or None}
