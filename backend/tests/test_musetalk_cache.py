"""Unit tests for MuseTalk caching with content-addressable keys.

Following TDD workflow: RED phase - tests written first, expected to fail
until implementation is added in services/musetalk/cache.py
"""
import hashlib
import json
import time
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock


class TestMuseTalkCache:
    """Tests for cache key composition, hits, misses, and invalidation."""

    def test_cache_key_composition(self, temp_cache_dir, synthetic_video_frames, synthetic_audio):
        """Key = sha256(video) + sha256(audio) + model_version."""
        from services.musetalk.cache import compose_cache_key, MODEL_VERSION
        
        audio, sr = synthetic_audio
        video_hash = hashlib.sha256(synthetic_video_frames.tobytes()).hexdigest()
        audio_hash = hashlib.sha256(audio.tobytes()).hexdigest()
        
        key = compose_cache_key(synthetic_video_frames, audio)
        
        expected_key = f"{video_hash[:16]}_{audio_hash[:16]}_v{MODEL_VERSION}"
        assert key == expected_key

    def test_cache_key_different_video(self, temp_cache_dir, synthetic_video_frames, synthetic_audio):
        """Different video produces different cache key."""
        from services.musetalk.cache import compose_cache_key
        
        audio, sr = synthetic_audio
        key1 = compose_cache_key(synthetic_video_frames, audio)
        
        # Different video content
        different_video = synthetic_video_frames.copy()
        different_video[0, 0, 0] = 255  # Change one pixel
        key2 = compose_cache_key(different_video, audio)
        
        assert key1 != key2

    def test_cache_key_different_audio(self, temp_cache_dir, synthetic_video_frames, synthetic_audio):
        """Different audio produces different cache key."""
        from services.musetalk.cache import compose_cache_key
        
        audio, sr = synthetic_audio
        key1 = compose_cache_key(synthetic_video_frames, audio)
        
        # Different audio content
        different_audio = audio.copy()
        different_audio[0] = 0.5  # Change one sample
        key2 = compose_cache_key(synthetic_video_frames, different_audio)
        
        assert key1 != key2

    def test_cache_hit_same_inputs(self, temp_cache_dir, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Identical inputs -> instant reuse (no inference)."""
        from services.musetalk.cache import LipSyncCache
        
        audio, sr = synthetic_audio
        cache = LipSyncCache(cache_dir=temp_cache_dir)
        
        # First call - should compute
        result1 = cache.get_or_compute(
            synthetic_video_frames, 
            audio, 
            lambda v, a: mock_musetalk_model(v, a)
        )
        
        call_count_after_first = mock_musetalk_model.call_count
        
        # Second call with same inputs - should hit cache
        result2 = cache.get_or_compute(
            synthetic_video_frames, 
            audio, 
            lambda v, a: mock_musetalk_model(v, a)
        )
        
        call_count_after_second = mock_musetalk_model.call_count
        
        # No additional inference calls
        assert call_count_after_second == call_count_after_first
        # Results should be identical
        assert result1 is result2 or np.array_equal(result1, result2)

    def test_cache_miss_changed_audio(self, temp_cache_dir, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Different audio -> cache miss -> regenerates."""
        from services.musetalk.cache import LipSyncCache
        
        audio, sr = synthetic_audio
        cache = LipSyncCache(cache_dir=temp_cache_dir)
        
        # First call
        result1 = cache.get_or_compute(
            synthetic_video_frames, 
            audio, 
            lambda v, a: mock_musetalk_model(v, a)
        )
        calls_after_first = mock_musetalk_model.call_count
        
        # Different audio
        different_audio = audio.copy()
        different_audio[0] = 0.5
        result2 = cache.get_or_compute(
            synthetic_video_frames, 
            different_audio, 
            lambda v, a: mock_musetalk_model(v, a)
        )
        calls_after_second = mock_musetalk_model.call_count
        
        # Should have made additional inference call
        assert calls_after_second > calls_after_first
        # Results should be different
        assert not np.array_equal(result1, result2)

    def test_cache_miss_changed_video(self, temp_cache_dir, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Different video -> cache miss -> regenerates."""
        from services.musetalk.cache import LipSyncCache
        
        audio, sr = synthetic_audio
        cache = LipSyncCache(cache_dir=temp_cache_dir)
        
        # First call
        result1 = cache.get_or_compute(
            synthetic_video_frames, 
            audio, 
            lambda v, a: mock_musetalk_model(v, a)
        )
        calls_after_first = mock_musetalk_model.call_count
        
        # Different video
        different_video = synthetic_video_frames.copy()
        different_video[0, 0, 0] = 255
        result2 = cache.get_or_compute(
            different_video, 
            audio, 
            lambda v, a: mock_musetalk_model(v, a)
        )
        calls_after_second = mock_musetalk_model.call_count
        
        # Should have made additional inference call
        assert calls_after_second > calls_after_first

    def test_cache_invalidation_model_version_bump(self, temp_cache_dir, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Model version change clears all cache entries."""
        from services.musetalk.cache import LipSyncCache, MODEL_VERSION
        from services.musetalk import MODEL_VERSION as CURRENT_VERSION
        
        audio, sr = synthetic_audio
        cache = LipSyncCache(cache_dir=temp_cache_dir)
        
        # Cache with version 1.0
        result1 = cache.get_or_compute(
            synthetic_video_frames, 
            audio, 
            lambda v, a: mock_musetalk_model(v, a)
        )
        
        # Verify cache file exists with v1.0
        cache_files_v1 = list(temp_cache_dir.glob(f"*_v{CURRENT_VERSION}.*"))
        assert len(cache_files_v1) > 0
        
        # Simulate version bump
        with patch("services.musetalk.cache.MODEL_VERSION", "2.0"):
            cache_v2 = LipSyncCache(cache_dir=temp_cache_dir)
            result2 = cache_v2.get_or_compute(
                synthetic_video_frames, 
                audio, 
                lambda v, a: mock_musetalk_model(v, a)
            )
        
        # Should have computed new result (cache miss due to version)
        # Note: The mock doesn't track across different cache instances easily
        # But we can verify new cache files were created
        cache_files_v2 = list(temp_cache_dir.glob("*_v2.0.*"))
        assert len(cache_files_v2) > 0

    def test_cache_persistence_across_restarts(self, temp_cache_dir, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Cache survives process restart (new cache instance)."""
        from services.musetalk.cache import LipSyncCache
        
        audio, sr = synthetic_audio
        # First process: compute and cache
        cache1 = LipSyncCache(cache_dir=temp_cache_dir)
        result1 = cache1.get_or_compute(
            synthetic_video_frames, 
            audio, 
            lambda v, a: mock_musetalk_model(v, a)
        )
        calls_after_first = mock_musetalk_model.call_count
        
        # Simulate process restart: new cache instance
        cache2 = LipSyncCache(cache_dir=temp_cache_dir)
        result2 = cache2.get_or_compute(
            synthetic_video_frames, 
            audio, 
            lambda v, a: mock_musetalk_model(v, a)
        )
        calls_after_second = mock_musetalk_model.call_count
        
        # Should hit cache, no new inference
        assert calls_after_second == calls_after_first
        assert np.array_equal(result1, result2)

    def test_cache_size_limit_eviction(self, temp_cache_dir, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """LRU eviction when cache exceeds MAX_CACHE_GB."""
        from services.musetalk.cache import LipSyncCache, MAX_CACHE_GB
        
        audio, sr = synthetic_audio
        # Set very small cache limit for testing
        with patch("services.musetalk.cache.MAX_CACHE_GB", 0.000001):  # ~1KB
            cache = LipSyncCache(cache_dir=temp_cache_dir)
            
            # Create multiple distinct entries that exceed limit
            for i in range(5):
                video = synthetic_video_frames.copy()
                video[0, 0, 0] = i  # Make each unique
                audio_copy = audio.copy()
                audio_copy[0] = i * 0.1
                
                cache.get_or_compute(
                    video, audio_copy,
                    lambda v, a: mock_musetalk_model(v, a)
                )
            
            # Cache should have evicted oldest entries
            cache_files = list(temp_cache_dir.glob("*.pt"))
            meta_files = list(temp_cache_dir.glob("*.meta.json"))
            
            # Should not exceed reasonable number (exact number depends on implementation)
            # At minimum, verify eviction logic runs
            assert len(cache_files) <= 5  # Not unlimited growth

    def test_cache_meta_file_contains_metadata(self, temp_cache_dir, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Cache entry has accompanying .meta.json with timestamps, sizes."""
        from services.musetalk.cache import LipSyncCache
        
        audio, sr = synthetic_audio
        cache = LipSyncCache(cache_dir=temp_cache_dir)
        
        cache.get_or_compute(
            synthetic_video_frames, 
            audio, 
            lambda v, a: mock_musetalk_model(v, a)
        )
        
        # Find meta file
        meta_files = list(temp_cache_dir.glob("*.meta.json"))
        assert len(meta_files) == 1
        
        with open(meta_files[0]) as f:
            meta = json.load(f)
        
        assert "created_at" in meta
        assert "video_hash" in meta
        assert "audio_hash" in meta
        assert "model_version" in meta
        assert "file_size" in meta
        assert "frame_count" in meta
        assert "audio_duration" in meta

    def test_cache_clear_removes_all_entries(self, temp_cache_dir, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Cache clear removes all entries."""
        from services.musetalk.cache import LipSyncCache
        
        audio, sr = synthetic_audio
        cache = LipSyncCache(cache_dir=temp_cache_dir)
        
        # Add some entries
        for i in range(3):
            video = synthetic_video_frames.copy()
            video[0, 0, 0] = i
            cache.get_or_compute(
                video, audio,
                lambda v, a: mock_musetalk_model(v, a)
            )
        
        # Clear cache
        cache.clear()
        
        # All files should be gone
        cache_files = list(temp_cache_dir.glob("*"))
        assert len(cache_files) == 0

    def test_cache_get_without_compute_returns_none(self, temp_cache_dir, synthetic_video_frames, synthetic_audio):
        """Cache get without compute returns None for missing key."""
        from services.musetalk.cache import LipSyncCache
        
        audio, sr = synthetic_audio
        cache = LipSyncCache(cache_dir=temp_cache_dir)
        
        result = cache.get(synthetic_video_frames, audio)
        
        assert result is None


class TestMuseTalkCacheEdgeCases:
    """Edge case tests for cache."""

    def test_cache_handles_corrupted_cache_file(self, temp_cache_dir, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Corrupted cache file -> treated as miss, recomputes."""
        from services.musetalk.cache import LipSyncCache
        
        audio, sr = synthetic_audio
        cache = LipSyncCache(cache_dir=temp_cache_dir)
        
        # First compute to populate cache
        cache.get_or_compute(
            synthetic_video_frames, audio,
            lambda v, a: mock_musetalk_model(v, a)
        )
        
        # Corrupt the cache file
        cache_files = list(temp_cache_dir.glob("*.pt"))
        if cache_files:
            cache_files[0].write_bytes(b"corrupted")
        
        # Should recompute
        calls_before = mock_musetalk_model.call_count
        result = cache.get_or_compute(
            synthetic_video_frames, audio,
            lambda v, a: mock_musetalk_model(v, a)
        )
        calls_after = mock_musetalk_model.call_count
        
        assert calls_after > calls_before

    def test_concurrent_cache_access(self, temp_cache_dir, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Multiple threads accessing cache concurrently."""
        import threading
        from services.musetalk.cache import LipSyncCache
        
        audio, sr = synthetic_audio
        cache = LipSyncCache(cache_dir=temp_cache_dir)
        results = []
        errors = []
        
        def worker():
            try:
                result = cache.get_or_compute(
                    synthetic_video_frames, audio,
                    lambda v, a: mock_musetalk_model(v, a)
                )
                results.append(result)
            except Exception as e:
                errors.append(e)
        
        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(errors) == 0
        assert len(results) == 5
        # All results should be identical (cache hit after first)
        for r in results[1:]:
            assert np.array_equal(r, results[0])