"""Core AI conversion, optimization, and inference package for Cohere Transcribe 2.0 models."""

import os
import sys
from pathlib import Path

# Work around coreai-core==1.0.0 checking distribution name "apple-coreai" instead of
# "coreai-core" on macOS 27+, which otherwise falls back to the CPU-only in-package runtime.
if sys.platform == "darwin" and "USE_LOCAL_COREAI" not in os.environ:
    os.environ.setdefault("USE_OS_COREAI", "1")

# Ensure venv bin directory (for ninja used by coreai-opt k-means C++ extension) is on PATH.
# Do NOT call .resolve() on sys.executable because venv python is a symlink to the base interpreter.
_venv_bin = str(Path(sys.executable).parent)
if _venv_bin not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = _venv_bin + os.pathsep + os.environ.get("PATH", "")

from .wrappers import (  # noqa: E402
    DEFAULT_MAX_DECODER_LENGTH,
    DEFAULT_MAX_ENCODER_FRAMES,
    CohereAsrV2AlignmentWrapper,
    CohereAsrV2DecoderWrapper,
    CohereAsrV2EncoderWrapper,
    COREAI_EXTERNALIZE_SPECS,
    encoder_output_length,
)

__all__ = [
    "COREAI_EXTERNALIZE_SPECS",
    "DEFAULT_MAX_DECODER_LENGTH",
    "DEFAULT_MAX_ENCODER_FRAMES",
    "CohereAsrV2AlignmentWrapper",
    "CohereAsrV2DecoderWrapper",
    "CohereAsrV2EncoderWrapper",
    "encoder_output_length",
]
