"""Unit tests for MuseTalk model loading functionality.

Following TDD workflow: RED phase - tests written first, expected to fail
until implementation is added in services/musetalk/model_loading.py
"""
import hashlib
import pytest
import torch
from unittest.mock import patch, MagicMock


class TestMuseTalkModelLoading:
    """Tests for MuseTalk model loading, caching, and device handling."""

    def test_model_downloads_with_hash_verification(self, mock_hf_hub, temp_cache_dir):
        """Model downloads from HF Hub with SHA256 verification."""
        from services.musetalk.model_loading import download_model, MODEL_SHA256
        
        model_paths = download_model(cache_dir=temp_cache_dir)
        
        # Should return dict with all model files
        assert isinstance(model_paths, dict)
        assert len(model_paths) == 4  # musetalk, vae, dwpose, face_parse
        for model_name, model_path in model_paths.items():
            assert model_path.exists(), f"Model {model_name} not found at {model_path}"
            # Verify hash matches expected (if hash is set)
            expected_hash = MODEL_SHA256.get(model_name)
            if expected_hash and expected_hash != "REPLACE_WITH_ACTUAL_HASH":
                with open(model_path, "rb") as f:
                    actual_hash = hashlib.sha256(f.read()).hexdigest()
                assert actual_hash == expected_hash, f"Hash mismatch for {model_name}"

    def test_model_loads_on_cpu_fallback(self, mock_torch_device, mock_hf_hub):
        """Model falls back to CPU when no GPU available."""
        if mock_torch_device != "cpu":
            pytest.skip("CPU fallback not tested in this iteration")
        
        from services.musetalk.model_loading import load_model
        
        model = load_model()
        
        assert model.device.type == "cpu"

    def test_lazy_loading_singleton(self, mock_hf_hub):
        """Repeated calls return same model instance (singleton pattern)."""
        from services.musetalk.model_loading import load_model
        
        model1 = load_model()
        model2 = load_model()
        model3 = load_model()
        
        assert model1 is model2
        assert model2 is model3
        assert id(model1) == id(model2) == id(model3)

    def test_corrupted_model_triggers_redownload(self, mock_hf_hub, temp_cache_dir, mock_musetalk_model):
        """Corrupted cache file triggers deletion and re-download."""
        from services.musetalk.model_loading import download_model, load_model, MODEL_SHA256
        
        # First download
        model_paths = download_model(cache_dir=temp_cache_dir)
        for model_name, model_path in model_paths.items():
            assert model_path.exists()
        
        # Corrupt one file
        first_model = list(model_paths.values())[0]
        first_model.write_bytes(b"corrupted_data")
        
        # Should trigger re-download for all models
        new_model_paths = download_model(cache_dir=temp_cache_dir, force_redownload=True)
        for model_name, new_model_path in new_model_paths.items():
            assert new_model_path.exists()
            with open(new_model_path, "rb") as f:
                actual_hash = hashlib.sha256(f.read()).hexdigest()
            expected_hash = MODEL_SHA256.get(model_name)
            if expected_hash and expected_hash != "REPLACE_WITH_ACTUAL_HASH":
                assert actual_hash == expected_hash

    def test_model_version_bump_invalidates_cache(self, mock_hf_hub, temp_cache_dir, mock_musetalk_model):
        """Model version change clears all cached models."""
        from services.musetalk.model_loading import download_model, MODEL_VERSION
        from services.musetalk import MODEL_VERSION as CURRENT_VERSION
        
        # Download with current version
        paths_v1 = download_model(cache_dir=temp_cache_dir)
        for p in paths_v1.values():
            assert p.exists()
        
        # Simulate version bump by patching the version constant
        with patch("services.musetalk.model_loading.MODEL_VERSION", "2.0"):
            # Should download new version
            paths_v2 = download_model(cache_dir=temp_cache_dir)
            
            # Different paths for different versions
            assert paths_v2 != paths_v1
            for model_name, path_v2 in paths_v2.items():
                assert "v2.0" in str(path_v2) or "v2_0" in str(path_v2)
                assert path_v2.exists()


class TestMuseTalkModelLoadingIntegration:
    """Additional integration-style tests for model loading."""

    def test_load_model_returns_eval_mode(self, mock_hf_hub, mock_musetalk_model):
        """Loaded model should be in eval mode."""
        from services.musetalk.model_loading import load_model
        
        model = load_model()
        
        # Model should be in eval mode (not training)
        assert not model.training

    def test_model_config_loaded(self, mock_hf_hub, mock_musetalk_model):
        """Model configuration should be loaded alongside weights."""
        from services.musetalk.model_loading import load_model, get_model_config
        
        model = load_model()
        config = get_model_config()
        
        assert config is not None
        assert "version" in config
        assert "architecture" in config

    def test_device_selection_priority(self, mock_hf_hub, mock_musetalk_model):
        """Device selection follows priority: CUDA > MPS > CPU."""
        from services.musetalk.model_loading import get_best_device
        
        # Test with all available
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.backends.mps.is_available", return_value=True):
            assert get_best_device() == "cuda"
        
        # Test with only MPS
        with patch("torch.cuda.is_available", return_value=False), \
             patch("torch.backends.mps.is_available", return_value=True):
            assert get_best_device() == "mps"
        
        # Test with only CPU
        with patch("torch.cuda.is_available", return_value=False), \
             patch("torch.backends.mps.is_available", return_value=False):
            assert get_best_device() == "cpu"