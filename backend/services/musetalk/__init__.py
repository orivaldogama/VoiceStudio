"""
MuseTalk Lip-Sync Service

Provides true visual lip-sync for dubbed videos using the MuseTalk model.
Integrates with VoiceStudio's dubbing pipeline: TTS Generate → Lip-Sync → Export.
"""
from __future__ import annotations

__version__ = "1.0.0"
MODEL_VERSION = "1.0"

# Model file names and expected SHA256 hashes
MODEL_FILES = {
    "musetalk": "musetalk.pth",
    "vae": "vae.pth", 
    "dwpose": "dwpose.pth",
    "face_parse": "face-parse-bisenet.pth",
}

# Hash-pinned model checksums (to be filled with actual values)
MODEL_SHA256 = {
    "musetalk": "REPLACE_WITH_ACTUAL_HASH",
    "vae": "REPLACE_WITH_ACTUAL_HASH",
    "dwpose": "REPLACE_WITH_ACTUAL_HASH",
    "face_parse": "REPLACE_WITH_ACTUAL_HASH",
}

# Default cache directory
DEFAULT_CACHE_DIR = "musetalk_cache"

# Inference settings
DEFAULT_BATCH_SIZE = 8
DEFAULT_FPS = 25
TARGET_RESOLUTION = (256, 256)

# Device priority: CUDA > MPS > CPU
DEVICE_PRIORITY = ["cuda", "mps", "cpu"]

# FP16 by default on CUDA
DEFAULT_PRECISION = {
    "cuda": "fp16",
    "mps": "fp32",
    "cpu": "fp32",
}

__all__ = [
    "MODEL_VERSION",
    "MODEL_FILES",
    "MODEL_SHA256",
    "DEFAULT_CACHE_DIR",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_FPS",
    "TARGET_RESOLUTION",
    "DEVICE_PRIORITY",
    "DEFAULT_PRECISION",
]