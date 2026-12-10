"""Opt-in CPU acceptance probe for locally provisioned Kokoro ONNX assets.

No downloads, installation, registration or bundled model. Use assets for
which you have the appropriate rights. Audio is not saved by this probe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from importlib.metadata import version
from pathlib import Path
from statistics import median

SDK_VERSION = "0.6.1"
ASSETS = {
    "kokoro-v1.0.int8.onnx": "ae315a79b623f244700e4afb9246c46a26066782e049ba174bf3ba433970ee9c",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}
PROVIDER = "CPUExecutionProvider"
SAMPLE_RATE = 24_000
# Fixed, non-personal probe text. Identity and intelligibility still need review.
CASES = (
    (
        "en-us",
        "af_heart",
        "The morning train left the station at a quarter past seven.",
    ),
    (
        "es",
        "ef_dora",
        "El tren de la mañana salió de la estación a las siete y cuarto.",
    ),
    ("pt-br", "pf_dora", "O trem da manhã saiu da estação às sete e quinze."),
)


def verify_bundle(directory: Path) -> tuple[Path, Path]:
    """Fail before importing a native runtime when any asset is missing or changed."""
    paths = []
    for filename, expected in ASSETS.items():
        path = directory / filename
        if not path.is_file():
            raise ValueError(f"Missing candidate asset: {filename}")
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            actual = digest.hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: {filename}")
        paths.append(path)
    return paths[0], paths[1]


def load_engine(model: Path, voices: Path):
    # The probe intentionally does not import these on module load.
    if version("kokoro-onnx") != SDK_VERSION:
        raise ValueError(
            f"Install kokoro-onnx=={SDK_VERSION} in an isolated environment first"
        )
    import onnxruntime
    from kokoro_onnx import Kokoro

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(
        str(model), sess_options=options, providers=[PROVIDER]
    )
    if session.get_providers() != [PROVIDER]:
        raise ValueError("The candidate did not start with the CPU provider only")
    return Kokoro.from_session(session, str(voices))


def render_batch(engine) -> list[dict]:
    reports = []
    for lang, voice, text in CASES:
        started = time.perf_counter()
        samples, rate = engine.create(text, voice=voice, speed=1.0, lang=lang)
        elapsed = time.perf_counter() - started
        if (
            rate != SAMPLE_RATE
            or not len(samples)
            or not all(math.isfinite(sample) for sample in samples)
            or max(abs(sample) for sample in samples) < 0.001
        ):
            raise ValueError(f"Invalid audio from the {lang} candidate")
        duration = len(samples) / rate
        reports.append(
            {
                "language": lang,
                "voice": voice,
                "sample_rate_hz": rate,
                "audio_s": duration,
                "render_s": elapsed,
                "real_time_factor": elapsed / duration,
            }
        )
    return reports


def probe(directory: Path) -> dict:
    model, voices = verify_bundle(directory)
    started = time.perf_counter()
    engine = load_engine(model, voices)
    load_s = time.perf_counter() - started
    first_batch = render_batch(engine)
    warm_batches = [render_batch(engine) for _ in range(3)]
    warm = []
    for rows in zip(*warm_batches, strict=True):
        warm.append(
            {
                "language": rows[0]["language"],
                "median_render_s": median(row["render_s"] for row in rows),
                "median_real_time_factor": median(
                    row["real_time_factor"] for row in rows
                ),
            }
        )
    return {
        "provider": PROVIDER,
        "sdk": SDK_VERSION,
        "load_s": load_s,
        "first_batch": first_batch,
        "warm_batches": len(warm_batches),
        "warm": warm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset_directory", type=Path)
    args = parser.parse_args()
    try:
        results = probe(args.asset_directory)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
