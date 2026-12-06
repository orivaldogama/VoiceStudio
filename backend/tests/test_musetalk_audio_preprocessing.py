"""Unit tests for MuseTalk audio preprocessing pipeline.

Following TDD workflow: RED phase - tests written first, expected to fail
until implementation is added in services/musetalk/audio_preprocessing.py
"""
import numpy as np
import pytest
from unittest.mock import patch, MagicMock


class TestMuseTalkAudioPreprocessing:
    """Tests for audio preprocessing: conversion, resampling, duration matching."""

    def test_stereo_to_mono_conversion(self, stereo_audio):
        """2-channel stereo -> 1-channel mono (average channels)."""
        from services.musetalk.audio_preprocessing import stereo_to_mono
        
        stereo, sr = stereo_audio
        mono = stereo_to_mono(stereo)
        
        assert mono.ndim == 1
        assert len(mono) == len(stereo)
        # Mono should be average of channels
        expected = (stereo[:, 0] + stereo[:, 1]) / 2
        np.testing.assert_allclose(mono, expected, rtol=1e-5)

    def test_stereo_to_mono_already_mono(self):
        """Mono input passed through unchanged."""
        from services.musetalk.audio_preprocessing import stereo_to_mono
        
        mono_input = np.random.randn(16000).astype(np.float32)
        result = stereo_to_mono(mono_input)
        
        np.testing.assert_array_equal(result, mono_input)

    def test_resample_44_1k_to_16k(self):
        """44.1kHz -> 16kHz resampling."""
        from services.musetalk.audio_preprocessing import resample_audio
        
        # 1 second at 44.1kHz
        audio_44k = np.random.randn(44100).astype(np.float32)
        resampled = resample_audio(audio_44k, orig_sr=44100, target_sr=16000)
        
        assert len(resampled) == 16000
        assert resampled.dtype == np.float32

    def test_resample_48k_to_16k(self):
        """48kHz -> 16kHz resampling."""
        from services.musetalk.audio_preprocessing import resample_audio
        
        # 1 second at 48kHz
        audio_48k = np.random.randn(48000).astype(np.float32)
        resampled = resample_audio(audio_48k, orig_sr=48000, target_sr=16000)
        
        assert len(resampled) == 16000
        assert resampled.dtype == np.float32

    def test_resample_8k_to_16k(self):
        """8kHz -> 16kHz upsampling."""
        from services.musetalk.audio_preprocessing import resample_audio
        
        # 1 second at 8kHz
        audio_8k = np.random.randn(8000).astype(np.float32)
        resampled = resample_audio(audio_8k, orig_sr=8000, target_sr=16000)
        
        assert len(resampled) == 16000
        assert resampled.dtype == np.float32

    def test_resample_same_rate_no_op(self):
        """Resampling at same rate returns original (or copy)."""
        from services.musetalk.audio_preprocessing import resample_audio
        
        audio = np.random.randn(16000).astype(np.float32)
        resampled = resample_audio(audio, orig_sr=16000, target_sr=16000)
        
        assert len(resampled) == 16000
        np.testing.assert_allclose(resampled, audio, rtol=1e-5)

    def test_duration_match_pad_short_audio(self):
        """Audio shorter than video duration -> pad with zeros."""
        from services.musetalk.audio_preprocessing import match_duration
        
        # 1 second audio, 2 second video (at 16kHz, 25fps -> 50 frames -> 2 seconds)
        audio = np.random.randn(16000).astype(np.float32)
        video_duration = 2.0
        target_sr = 16000
        
        matched = match_duration(audio, video_duration, target_sr)
        
        expected_len = int(video_duration * target_sr)
        assert len(matched) == expected_len
        # First part should match original
        np.testing.assert_allclose(matched[:16000], audio, rtol=1e-5)
        # Padded part should be zeros
        assert np.allclose(matched[16000:], 0.0)

    def test_duration_match_trim_long_audio(self):
        """Audio longer than video duration -> trim to video duration."""
        from services.musetalk.audio_preprocessing import match_duration
        
        # 3 second audio, 2 second video
        audio = np.random.randn(48000).astype(np.float32)
        video_duration = 2.0
        target_sr = 16000
        
        matched = match_duration(audio, video_duration, target_sr)
        
        expected_len = int(video_duration * target_sr)
        assert len(matched) == expected_len
        # Should match first part of original
        np.testing.assert_allclose(matched, audio[:expected_len], rtol=1e-5)

    def test_duration_match_exact_same(self):
        """Audio duration matches video duration -> no change."""
        from services.musetalk.audio_preprocessing import match_duration
        
        # 2 second audio, 2 second video
        audio = np.random.randn(32000).astype(np.float32)
        video_duration = 2.0
        target_sr = 16000
        
        matched = match_duration(audio, video_duration, target_sr)
        
        assert len(matched) == 32000
        np.testing.assert_allclose(matched, audio, rtol=1e-5)

    def test_output_float32_range(self, synthetic_audio):
        """Output dtype=float32, values in [-1, 1]."""
        from services.musetalk.audio_preprocessing import preprocess_audio
        
        audio, sr = synthetic_audio
        # Make sure audio is in valid range
        audio = np.clip(audio, -1.0, 1.0)
        
        processed = preprocess_audio(audio, sr, target_sr=16000, video_duration=2.0)
        
        assert processed.dtype == np.float32
        assert np.all(processed >= -1.0)
        assert np.all(processed <= 1.0)

    def test_preprocess_audio_full_pipeline(self, stereo_audio):
        """Full preprocessing pipeline: stereo->mono->resample->match_duration."""
        from services.musetalk.audio_preprocessing import preprocess_audio
        
        stereo, sr = stereo_audio
        video_duration = 1.0  # 1 second video
        
        processed = preprocess_audio(stereo, sr, target_sr=16000, video_duration=video_duration)
        
        assert processed.ndim == 1
        assert processed.dtype == np.float32
        assert len(processed) == 16000  # 1 second at 16kHz
        assert np.all(processed >= -1.0)
        assert np.all(processed <= 1.0)

    def test_preprocess_audio_preserves_signal_characteristics(self):
        """Preprocessing preserves frequency content (roughly)."""
        from services.musetalk.audio_preprocessing import preprocess_audio
        
        # Generate known sine wave
        sr = 44100
        duration = 1.0
        t = np.linspace(0, duration, int(sr * duration))
        freq = 440  # A4
        audio = 0.5 * np.sin(2 * np.pi * freq * t).astype(np.float32)
        
        processed = preprocess_audio(audio, sr, target_sr=16000, video_duration=1.0)
        
        # Check that dominant frequency is preserved (via FFT)
        fft = np.fft.rfft(processed)
        freqs = np.fft.rfftfreq(len(processed), 1/16000)
        peak_idx = np.argmax(np.abs(fft))
        detected_freq = freqs[peak_idx]
        
        # Should be close to 440Hz (within 10Hz tolerance due to resampling)
        assert abs(detected_freq - 440) < 10


class TestMuseTalkAudioPreprocessingEdgeCases:
    """Edge case tests for audio preprocessing."""

    def test_empty_audio_raises_error(self):
        """Empty audio array raises appropriate error."""
        from services.musetalk.audio_preprocessing import preprocess_audio, AudioProcessingError
        
        empty_audio = np.array([], dtype=np.float32)
        
        with pytest.raises(AudioProcessingError) as exc_info:
            preprocess_audio(empty_audio, 16000, target_sr=16000, video_duration=1.0)
        
        assert exc_info.value.error_code == "empty_audio"

    def test_nan_in_audio_raises_error(self):
        """NaN values in audio raise error."""
        from services.musetalk.audio_preprocessing import preprocess_audio, AudioProcessingError
        
        audio = np.array([1.0, np.nan, -1.0], dtype=np.float32)
        
        with pytest.raises(AudioProcessingError) as exc_info:
            preprocess_audio(audio, 16000, target_sr=16000, video_duration=1.0)
        
        assert exc_info.value.error_code == "invalid_audio_values"

    def test_inf_in_audio_raises_error(self):
        """Inf values in audio raise error."""
        from services.musetalk.audio_preprocessing import preprocess_audio, AudioProcessingError
        
        audio = np.array([1.0, np.inf, -1.0], dtype=np.float32)
        
        with pytest.raises(AudioProcessingError) as exc_info:
            preprocess_audio(audio, 16000, target_sr=16000, video_duration=1.0)
        
        assert exc_info.value.error_code == "invalid_audio_values"

    def test_very_short_audio_padded(self):
        """Very short audio (e.g., 0.1s) padded to video duration."""
        from services.musetalk.audio_preprocessing import preprocess_audio
        
        # 0.1 second audio (clipped to valid range)
        audio = np.clip(np.random.randn(1600).astype(np.float32), -1.0, 1.0)
        processed = preprocess_audio(audio, 16000, target_sr=16000, video_duration=2.0)
        
        assert len(processed) == 32000  # 2 seconds
        # First 1600 samples should match (approximately)
        np.testing.assert_allclose(processed[:1600], audio, rtol=1e-4)

    def test_resample_quality_preserves_energy(self):
        """Resampling approximately preserves signal energy."""
        from services.musetalk.audio_preprocessing import resample_audio
        
        # White noise - energy should be preserved
        audio_44k = np.random.randn(44100).astype(np.float32)
        audio_44k = audio_44k / np.std(audio_44k)  # Normalize
        
        resampled = resample_audio(audio_44k, orig_sr=44100, target_sr=16000)
        
        # Downsampling from 44.1kHz to 16kHz removes high frequencies above 8kHz.
        # White noise energy ratio should be roughly the bandwidth ratio (~0.36).
        # Accept a reasonable range accounting for anti-aliasing filter effects.
        energy_orig = np.mean(audio_44k ** 2)
        energy_resampled = np.mean(resampled ** 2)
        ratio = energy_resampled / energy_orig
        assert 0.2 < ratio < 0.6  # Physical expectation for white noise downsampling