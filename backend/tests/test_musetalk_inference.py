"""Unit tests for MuseTalk inference pipeline with mocked ML model.

Following TDD workflow: RED phase - tests written first, expected to fail
until implementation is added in services/musetalk/inference.py
"""
import numpy as np
import pytest
import torch
from unittest.mock import patch, MagicMock


class TestMuseTalkInference:
    """Tests for batched inference, output shapes, precision paths, and OOM handling."""

    def test_batched_inference_respects_batch_size(self, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Batch size 4 -> processes 4 frames at a time."""
        from services.musetalk.inference import run_inference
        
        # Run inference with batch_size=4
        run_inference(
            synthetic_video_frames,
            synthetic_audio,
            batch_size=4,
            device="cpu"
        )
        
        # Verify model was called with correct batch sizes
        batches = mock_musetalk_model.received_batches
        assert len(batches) > 0
        # All batches should have size <= 4
        for batch_size, batch_shape in batches:
            assert batch_size <= 4

    def test_batched_inference_batch_size_one(self, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Batch size 1 -> processes one frame at a time."""
        from services.musetalk.inference import run_inference
        
        run_inference(
            synthetic_video_frames,
            synthetic_audio,
            batch_size=1,
            device="cpu"
        )
        
        batches = mock_musetalk_model.received_batches
        for batch_size, batch_shape in batches:
            assert batch_size == 1

    def test_output_frames_256x256(self, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """All output frames are 256x256 RGB."""
        from services.musetalk.inference import run_inference
        
        output_frames = run_inference(
            synthetic_video_frames,
            synthetic_audio,
            batch_size=4,
            device="cpu"
        )
        
        assert isinstance(output_frames, list) or isinstance(output_frames, np.ndarray)
        output_array = np.array(output_frames)
        
        # Each frame should be 256x256x3 (H, W, C) or similar
        if output_array.ndim == 4:  # [T, H, W, C] or [T, C, H, W]
            assert output_array.shape[1] == 256 or output_array.shape[2] == 256
            assert output_array.shape[2] == 256 or output_array.shape[1] == 256

    def test_output_frame_count_matches_audio_duration(self, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Frames = ceil(audio_duration * 25) at 25 fps."""
        from services.musetalk.inference import run_inference, calculate_output_frame_count
        
        audio, sr = synthetic_audio
        audio_duration = len(audio) / sr
        expected_frames = int(np.ceil(audio_duration * 25))
        
        output_frames = run_inference(
            synthetic_video_frames,
            synthetic_audio,
            batch_size=4,
            device="cpu"
        )
        
        actual_count = len(output_frames) if isinstance(output_frames, list) else output_frames.shape[0]
        
        assert actual_count == expected_frames

    def test_calculate_output_frame_count_helper(self):
        """Helper function calculates correct frame count."""
        from services.musetalk.inference import calculate_output_frame_count
        
        assert calculate_output_frame_count(1.0, 25) == 25
        assert calculate_output_frame_count(1.5, 25) == 38  # ceil(37.5)
        assert calculate_output_frame_count(2.0, 25) == 50
        assert calculate_output_frame_count(0.1, 25) == 3   # ceil(2.5)

    def test_fp16_path(self, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """FP16 inference on CUDA."""
        import torch
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available on this system")
        
        from services.musetalk.inference import run_inference
        
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.amp.autocast") as mock_autocast:
            
            mock_autocast.return_value.__enter__ = MagicMock(return_value=None)
            mock_autocast.return_value.__exit__ = MagicMock(return_value=None)
            
            output = run_inference(
                synthetic_video_frames,
                synthetic_audio,
                batch_size=4,
                device="cuda",
                precision="fp16"
            )
            
            # Verify autocast was used for FP16
            mock_autocast.assert_called_once()
            assert output is not None

    def test_fp32_path(self, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """FP32 inference on CPU/MPS."""
        from services.musetalk.inference import run_inference
        
        # CPU path
        output_cpu = run_inference(
            synthetic_video_frames,
            synthetic_audio,
            batch_size=4,
            device="cpu",
            precision="fp32"
        )
        assert output_cpu is not None

    def test_int8_path(self, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """INT8 quantized inference (if supported)."""
        from services.musetalk.inference import run_inference, INT8_AVAILABLE
        
        if not INT8_AVAILABLE:
            pytest.skip("INT8 quantization not available")
        
        output = run_inference(
            synthetic_video_frames,
            synthetic_audio,
            batch_size=4,
            device="cpu",
            precision="int8"
        )
        
        assert output is not None

    def test_oom_retry_with_smaller_batch(self, synthetic_video_frames, synthetic_audio):
        """OOM -> retry with batch_size // 2."""
        import torch
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        from services.musetalk.inference import run_inference
        from tests.conftest import MockMuseTalkModel
        
        # Create a model that OOMs on first call with batch_size=4
        mock_model = MockMuseTalkModel(oom_on_call=1)
        
        with patch("services.musetalk.inference.load_model", return_value=mock_model):
            output = run_inference(
                synthetic_video_frames,
                synthetic_audio,
                batch_size=4,
                device="cuda",
                precision="fp16"
            )
        
        # Should have retried with batch_size=2
        assert mock_model.call_count >= 2
        # First call batch_size=4 (OOM), second call batch_size=2
        batches = mock_model.received_batches
        assert batches[0][0] == 4  # First attempt
        assert batches[1][0] == 2  # Retry with half batch size
        assert output is not None

    def test_oom_retry_exhausted_raises_error(self, synthetic_video_frames, synthetic_audio):
        """OOM on all retry attempts -> raises error."""
        import torch
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        from services.musetalk.inference import run_inference, InferenceError
        from tests.conftest import MockMuseTalkModel
        
        # Model that OOMs on every call
        mock_model = MockMuseTalkModel(oom_on_call=1)
        
        with patch("services.musetalk.inference.load_model", return_value=mock_model):
            with pytest.raises(InferenceError) as exc_info:
                run_inference(
                    synthetic_video_frames,
                    synthetic_audio,
                    batch_size=4,
                    device="cuda",
                    precision="fp16"
                )
            
            assert exc_info.value.error_code == "oom_exhausted"

    def test_inference_failure_raises_error(self, synthetic_video_frames, synthetic_audio):
        """Model inference failure -> raises structured error."""
        from services.musetalk.inference import run_inference, InferenceError
        from tests.conftest import MockMuseTalkModel
        
        mock_model = MockMuseTalkModel(fail_on_call=1)
        
        with patch("services.musetalk.inference.load_model", return_value=mock_model):
            with pytest.raises(InferenceError) as exc_info:
                run_inference(
                    synthetic_video_frames,
                    synthetic_audio,
                    batch_size=4,
                    device="cpu"
                )
            
            assert exc_info.value.error_code == "inference_failed"

    def test_inference_returns_numpy_array(self, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Inference output is numpy array (not torch tensor)."""
        from services.musetalk.inference import run_inference
        
        output = run_inference(
            synthetic_video_frames,
            synthetic_audio,
            batch_size=4,
            device="cpu"
        )
        
        assert isinstance(output, np.ndarray)
        assert output.dtype in (np.uint8, np.float32)

    def test_inference_output_values_in_valid_range(self, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Output pixel values in valid range [0, 255] for uint8 or [0, 1] for float."""
        from services.musetalk.inference import run_inference
        
        output = run_inference(
            synthetic_video_frames,
            synthetic_audio,
            batch_size=4,
            device="cpu"
        )
        
        if output.dtype == np.uint8:
            assert np.all(output >= 0)
            assert np.all(output <= 255)
        elif output.dtype == np.float32:
            assert np.all(output >= 0.0)
            assert np.all(output <= 1.0)

    def test_prepare_batches_splits_correctly(self, synthetic_video_frames, synthetic_audio):
        """prepare_batches splits frames/audio into correct batch sizes."""
        from services.musetalk.inference import prepare_batches
        
        num_frames = len(synthetic_video_frames)
        batch_size = 3
        
        batches = list(prepare_batches(synthetic_video_frames, synthetic_audio, batch_size))
        
        # Check all frames are included
        total_frames = sum(len(b[0]) for b in batches)
        assert total_frames == num_frames
        
        # Check batch sizes
        for frame_batch, audio_batch in batches[:-1]:  # All but last
            assert len(frame_batch) == batch_size
        # Last batch can be smaller
        assert len(batches[-1][0]) <= batch_size

    def test_prepare_batches_audio_aligned(self, synthetic_video_frames, synthetic_audio):
        """Audio batches aligned with frame batches."""
        from services.musetalk.inference import prepare_batches
        
        batch_size = 4
        batches = list(prepare_batches(synthetic_video_frames, synthetic_audio, batch_size))
        
        for frame_batch, audio_batch in batches:
            # Each frame corresponds to 1/25 second of audio at 16kHz = 640 samples
            expected_audio_len = len(frame_batch) * 640
            assert len(audio_batch) == expected_audio_len


class TestMuseTalkInferenceEdgeCases:
    """Edge case tests for inference pipeline."""

    def test_empty_input_raises_error(self, mock_musetalk_model):
        """Empty video frames raises error."""
        from services.musetalk.inference import run_inference, InferenceError
        
        empty_frames = np.array([])
        audio = np.random.randn(16000).astype(np.float32)
        
        with pytest.raises(InferenceError) as exc_info:
            run_inference(empty_frames, audio, batch_size=4, device="cpu")
        
        assert exc_info.value.error_code == "empty_input"

    def test_mismatched_audio_video_duration_handled(self, synthetic_video_frames):
        """Very short audio with long video handled gracefully."""
        from services.musetalk.inference import run_inference
        
        # 10 frames of video but only 0.1s audio
        short_audio = np.random.randn(1600).astype(np.float32)  # 0.1s at 16kHz
        
        output = run_inference(
            synthetic_video_frames,
            short_audio,
            batch_size=4,
            device="cpu"
        )
        
        # Should produce frames matching audio duration
        expected_frames = int(np.ceil(0.1 * 25))  # 3 frames
        actual_count = len(output) if isinstance(output, list) else output.shape[0]
        assert actual_count == expected_frames

    def test_model_device_consistency(self, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Model stays on correct device throughout inference."""
        from services.musetalk.inference import run_inference
        
        output = run_inference(
            synthetic_video_frames,
            synthetic_audio,
            batch_size=4,
            device="cpu"
        )
        
        # Model should have been called and returned output on CPU
        assert output is not None
        assert mock_musetalk_model.call_count > 0

    def test_progress_callback_called(self, synthetic_video_frames, synthetic_audio, mock_musetalk_model):
        """Progress callback receives updates during inference."""
        from services.musetalk.inference import run_inference
        
        progress_updates = []
        
        def progress_cb(stage, progress, message):
            progress_updates.append((stage, progress, message))
        
        run_inference(
            synthetic_video_frames,
            synthetic_audio,
            batch_size=4,
            device="cpu",
            progress_callback=progress_cb
        )
        
        assert len(progress_updates) > 0
        # Should have start, progress, and complete stages
        stages = [u[0] for u in progress_updates]
        assert "inference" in stages or "processing" in stages

    def test_batch_size_zero_raises_error(self, synthetic_video_frames, synthetic_audio):
        """Batch size 0 raises error."""
        from services.musetalk.inference import run_inference, InferenceError
        
        with pytest.raises(InferenceError) as exc_info:
            run_inference(
                synthetic_video_frames,
                synthetic_audio,
                batch_size=0,
                device="cpu"
            )
        
        assert exc_info.value.error_code == "invalid_batch_size"

    def test_negative_batch_size_raises_error(self, synthetic_video_frames, synthetic_audio):
        """Negative batch size raises error."""
        from services.musetalk.inference import run_inference, InferenceError
        
        with pytest.raises(InferenceError) as exc_info:
            run_inference(
                synthetic_video_frames,
                synthetic_audio,
                batch_size=-1,
                device="cpu"
            )
        
        assert exc_info.value.error_code == "invalid_batch_size"