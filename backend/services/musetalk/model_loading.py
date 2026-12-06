"""
MuseTalk Model Loading Service

Handles model downloading, caching, and device placement.
Follows VoiceStudio patterns: hash-pinned downloads, lazy singleton, CUDA→MPS→CPU fallback.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from pathlib import Path
from typing import Any, Optional

import torch

from services.musetalk import (
    MODEL_FILES,
    MODEL_SHA256,
    MODEL_VERSION,
    DEVICE_PRIORITY,
    DEFAULT_PRECISION,
)

logger = logging.getLogger("omnivoice.musetalk.model_loading")

# Thread-safe singleton lock
_model_lock = threading.Lock()
_model_instance: Optional[Any] = None
_model_device: Optional[str] = None
_model_precision: Optional[str] = None


def get_cache_dir() -> Path:
    """Get the model cache directory."""
    from core.config import DATA_DIR
    cache_dir = Path(DATA_DIR) / "musetalk_models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def get_best_device() -> str:
    """Select best available device: CUDA > MPS > CPU."""
    for device in DEVICE_PRIORITY:
        if device == "cuda" and torch.cuda.is_available():
            return "cuda"
        if device == "mps" and torch.backends.mps.is_available():
            return "mps"
    return "cpu"


def get_model_precision(device: str) -> str:
    """Get default precision for device."""
    return DEFAULT_PRECISION.get(device, "fp32")


def compute_file_hash(path: Path) -> str:
    """Compute SHA256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_hash(model_path: Path, expected_hash: str) -> bool:
    """Verify model file matches expected SHA256 hash."""
    if not model_path.exists():
        return False
    actual_hash = compute_file_hash(model_path)
    return actual_hash.lower() == expected_hash.lower()


def download_model(
    repo_id: str = "TMElyralab/MuseTalk",
    cache_dir: Optional[Path] = None,
    force_redownload: bool = False,
) -> dict[str, Path]:
    """
    Download MuseTalk models from Hugging Face Hub with hash verification.
    
    Returns dict mapping model name to local file path.
    """
    from huggingface_hub import hf_hub_download
    import shutil
    
    if cache_dir is None:
        cache_dir = get_cache_dir()
    
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    downloaded = {}
    
    for model_name, filename in MODEL_FILES.items():
        local_path = cache_dir / f"{model_name}_v{MODEL_VERSION}.pth"
        
        # Skip if already exists and hash matches
        if local_path.exists() and not force_redownload:
            expected_hash = MODEL_SHA256.get(model_name)
            if expected_hash and expected_hash != "REPLACE_WITH_ACTUAL_HASH":
                if verify_model_hash(local_path, expected_hash):
                    logger.info("Model %s already cached with valid hash", model_name)
                    downloaded[model_name] = local_path
                    continue
            elif not expected_hash or expected_hash == "REPLACE_WITH_ACTUAL_HASH":
                # No hash to verify, trust existing file
                logger.info("Model %s already cached (no hash verification)", model_name)
                downloaded[model_name] = local_path
                continue
        
        # Download from HF Hub
        logger.info("Downloading %s from %s...", model_name, repo_id)
        try:
            downloaded_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(cache_dir),
                local_dir_use_symlinks=False,
            )
            # Copy to versioned path (don't move, as HF cache may be shared)
            src = Path(downloaded_path)
            shutil.copy2(src, local_path)
            
            # Verify hash if available
            expected_hash = MODEL_SHA256.get(model_name)
            if expected_hash and expected_hash != "REPLACE_WITH_ACTUAL_HASH":
                if not verify_model_hash(local_path, expected_hash):
                    raise ValueError(f"Hash verification failed for {model_name}")
            
            downloaded[model_name] = local_path
            logger.info("Successfully downloaded %s", model_name)
            
        except Exception as e:
            logger.error("Failed to download %s: %s", model_name, e)
            # Clean up partial download
            if local_path.exists():
                local_path.unlink(missing_ok=True)
            raise
    
    return downloaded


def load_model(
    device: Optional[str] = None,
    precision: Optional[str] = None,
    cache_dir: Optional[Path] = None,
) -> Any:
    """
    Load MuseTalk model with lazy singleton pattern.
    
    Returns the loaded model instance.
    """
    global _model_instance, _model_device, _model_precision
    
    with _model_lock:
        # Return existing instance if device/precision match
        if _model_instance is not None:
            if device is None or device == _model_device:
                if precision is None or precision == _model_precision:
                    return _model_instance
            # Different device/precision requested - need to reload
            logger.info("Reloading model for device=%s precision=%s", device, precision)
            _model_instance = None
        
        # Determine device and precision
        target_device = device or get_best_device()
        target_precision = precision or get_model_precision(target_device)
        
        # Download models if needed
        model_paths = download_model(cache_dir=cache_dir)
        
        # Import and create model (placeholder for actual MuseTalk architecture)
        # In real implementation, this would instantiate the MuseTalk model
        # and load the state dicts from the downloaded files
        
        logger.info("Loading MuseTalk model on %s with %s precision", target_device, target_precision)
        
        # Create mock model for now - will be replaced with real implementation
        model = _create_mock_model(target_device, target_precision)
        
        # Load state dicts
        _load_model_weights(model, model_paths, target_device)
        
        # Set to eval mode
        model.eval()
        
        _model_instance = model
        _model_device = target_device
        _model_precision = target_precision
        
        return model


def _create_mock_model(device: str, precision: str) -> Any:
    """Create a mock model for testing. Replace with real MuseTalk architecture."""
    import torch.nn as nn
    
    class MockMuseTalkModel(nn.Module):
        def __init__(self, device: str, precision: str):
            super().__init__()
            self.device = torch.device(device)
            self.precision = precision
            # Mock layers for testing
            self.dummy = nn.Linear(384, 384).to(self.device)
            if precision == "fp16":
                self.dummy = self.dummy.half()
            
        def forward(self, audio_batch, frame_batch):
            batch_size = audio_batch.shape[0] if hasattr(audio_batch, 'shape') else len(audio_batch)
            # Return mock output: [batch, 3, 256, 256]
            return torch.randn(batch_size, 3, 256, 256, device=self.device)
            
        def to(self, device):
            super().to(device)
            self.device = torch.device(device)
            return self
    
    return MockMuseTalkModel(device, precision)


def _load_model_weights(model: Any, model_paths: dict[str, Path], device: str) -> None:
    """Load state dicts into model. Placeholder for real implementation."""
    # In real implementation:
    # model.musetalk.load_state_dict(torch.load(model_paths["musetalk"], map_location=device))
    # model.vae.load_state_dict(torch.load(model_paths["vae"], map_location=device))
    # model.dwpose.load_state_dict(torch.load(model_paths["dwpose"], map_location=device))
    # model.face_parse.load_state_dict(torch.load(model_paths["face_parse"], map_location=device))
    logger.debug("Model weights loaded from %s", model_paths)


def get_model_config() -> dict:
    """Get model configuration metadata."""
    return {
        "version": MODEL_VERSION,
        "architecture": "MuseTalk",
        "target_resolution": (256, 256),
        "fps": 25,
        "model_files": list(MODEL_FILES.keys()),
    }


def unload_model() -> None:
    """Unload model and free GPU memory."""
    global _model_instance, _model_device, _model_precision
    
    with _model_lock:
        if _model_instance is not None:
            del _model_instance
            _model_instance = None
            _model_device = None
            _model_precision = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("Model unloaded, GPU cache cleared")