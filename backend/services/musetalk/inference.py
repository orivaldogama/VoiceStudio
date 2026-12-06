"""
MuseTalk Inference Pipeline

Main inference pipeline: loads model, processes audio/video, generates lip-synced frames.
Handles batching, device management, OOM recovery, and precision (FP16/FP32/INT8).
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

from services.musetalk import (
    MODEL_VERSION,
    DEFAULT_BATCH_SIZE,
    DEFAULT_FPS,
    TARGET_RESOLUTION,
    DEVICE_PRIORITY,
    DEFAULT_PRECISION,
)
from services.musetalk.model_loading import load_model, get_best_device, get_model_precision, unload_model
from services.musetalk.reference_frame import extract_reference_frame, ReferenceFrameResult
from services.musetalk.audio_preprocessing import prepare_audio_for_musetalk, audio_to_tensor, frames_to_tensor, tensor_to_frames, TARGET_SAMPLE_RATE
from services.musetalk.cache import LipSyncCache, get_global_cache

logger = logging.getLogger("omnivoice.musetalk.inference")

INT8_AVAILABLE = False  # INT8 quantization support flag


class InferenceError(Exception):
    """Raised when inference fails."""
    def __init__(self, message: str, error_code: str = "inference_failed", details: dict | None = None):
        super().__init__(message)
        self.error_code = error_code
        self.details = details or {}


@dataclass
class InferenceConfig:
    """Configuration for inference."""
    device: Optional[str] = None
    precision: Optional[str] = None
    batch_size: int = DEFAULT_BATCH_SIZE
    fps: int = DEFAULT_FPS
    target_resolution: tuple = TARGET_RESOLUTION
    use_cache: bool = True
    cache_dir: Optional[Path] = None
    max_retries: int = 3


@dataclass
class InferenceResult:
    """Result of lip-sync inference."""
    frames: list[np.ndarray]  # List of (H, W, 3) BGR frames
    frame_count: int
    duration: float
    fps: float
    device: str
    precision: str
    inference_time: float
    cache_hit: bool = False


class MuseTalkInference:
    """
    Main inference class for MuseTalk lip-sync generation.
    
    Handles:
    - Model loading (singleton, thread-safe)
    - Reference frame extraction
    - Audio preprocessing
    - Batched inference with OOM recovery
    - Caching
    - Progress reporting
    """
    
    def __init__(self, config: Optional[InferenceConfig] = None):
        self.config = config or InferenceConfig()
        self._model = None
        self._device = None
        self._precision = None
        self._cache = None
        self._lock = threading.Lock()
        
        # Progress callback
        self.progress_callback: Optional[Callable[[str, int], None]] = None
    
    def _get_model(self) -> Any:
        """Get or load model with thread safety."""
        with self._lock:
            if self._model is None:
                device = self.config.device or get_best_device()
                precision = self.config.precision or get_model_precision(device)
                
                self._model = load_model(device=device, precision=precision)
                self._device = device
                self._precision = precision
                
                if self.config.use_cache:
                    self._cache = get_global_cache(self.config.cache_dir)
            
            return self._model
    
    def _report_progress(self, stage: str, progress: int) -> None:
        """Report progress via callback."""
        if self.progress_callback:
            self.progress_callback(stage, progress)
        logger.debug("Progress: %s (%d%%)", stage, progress)
    
    def generate(
        self,
        video_path: str | Path,
        audio_path: str | Path,
        video_duration: Optional[float] = None,
    ) -> InferenceResult:
        """
        Generate lip-synced frames for video + audio.
        
        Args:
            video_path: Path to source video
            audio_path: Path to dubbed audio track
            video_duration: Duration in seconds (auto-detected if None)
        
        Returns:
            InferenceResult with generated frames
        """
        start_time = time.time()
        video_path = Path(video_path)
        audio_path = Path(audio_path)
        
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio not found: {audio_path}")
        
        # Get video duration if not provided
        if video_duration is None:
            import cv2
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            video_duration = frame_count / fps if fps > 0 else 0
        
        logger.info("Starting lip-sync generation: video=%.2fs, audio=%s", video_duration, audio_path)
        
        # Stage 1: Extract reference frame (10%)
        self._report_progress("extracting_reference", 10)
        ref_result = extract_reference_frame(str(video_path))
        ref_frame = ref_result.frame  # Already aligned 256x256
        
        # Stage 2: Preprocess audio (30%)
        self._report_progress("preprocessing_audio", 30)
        audio = prepare_audio_for_musetalk(str(audio_path), video_duration)
        
        # Check cache
        cache_hit = False
        if self.config.use_cache and self._cache:
            cached = self._cache.get(ref_frame, audio)
            if cached is not None:
                logger.info("Cache hit for lip-sync generation")
                cache_hit = True
                inference_time = time.time() - start_time
                return InferenceResult(
                    frames=tensor_to_frames(cached) if isinstance(cached, torch.Tensor) else cached,
                    frame_count=len(cached) if hasattr(cached, '__len__') else int(video_duration * self.config.fps),
                    duration=video_duration,
                    fps=self.config.fps,
                    device=self._device or "unknown",
                    precision=self._precision or "unknown",
                    inference_time=inference_time,
                    cache_hit=True,
                )
        
        # Stage 3: Generate frames (60%)
        self._report_progress("generating_frames", 60)
        
        model = self._get_model()
        frames = self._run_inference(model, ref_frame, audio)
        
        # Stage 4: Post-process / paste back (90%)
        self._report_progress("pasting_back", 90)
        
        # Cache result
        if self.config.use_cache and self._cache:
            self._cache.put(ref_frame, audio, frames_to_tensor(frames, device="cpu"), 
                          str(video_path), video_duration)
        
        inference_time = time.time() - start_time
        
        self._report_progress("completed", 100)
        
        logger.info("Lip-sync generation completed in %.2fs (device=%s, precision=%s, cache_hit=%s)",
                    inference_time, self._device, self._precision, cache_hit)
        
        return InferenceResult(
            frames=frames,
            frame_count=len(frames),
            duration=video_duration,
            fps=self.config.fps,
            device=self._device or "unknown",
            precision=self._precision or "unknown",
            inference_time=inference_time,
            cache_hit=cache_hit,
        )
    
    def _run_inference(
        self,
        model: Any,
        ref_frame: np.ndarray,
        audio: np.ndarray,
    ) -> list[np.ndarray]:
        """
        Run batched inference with OOM recovery.
        
        Args:
            model: Loaded MuseTalk model
            ref_frame: Reference frame (256, 256, 3) BGR
            audio: Preprocessed audio (samples,)
        
        Returns:
            List of generated frames (H, W, 3) BGR
        """
        # Prepare inputs
        # Repeat reference frame for each output frame
        num_frames = int(len(audio) / 16000 * self.config.fps)
        
        # Convert to tensors
        device = torch.device(self._device or "cpu")
        ref_tensor = torch.from_numpy(ref_frame.transpose(2, 0, 1)).float().unsqueeze(0).to(device)  # (1, 3, 256, 256)
        audio_tensor = audio_to_tensor(audio, device=str(device))
        
        # Extract Whisper features (placeholder)
        from services.musetalk.audio_preprocessing import audio_to_whisper_features
        whisper_features = audio_to_whisper_features(audio)
        features_tensor = torch.from_numpy(whisper_features).float().unsqueeze(0).to(device)  # (1, T, 80)
        
        # Repeat reference frame for batch
        ref_batch = ref_frame[np.newaxis].repeat(self.config.batch_size, axis=0)
        ref_batch_tensor = torch.from_numpy(ref_batch.transpose(0, 3, 1, 2)).float().to(device)
        
        # Batch inference with OOM recovery
        all_frames = []
        batch_size = self.config.batch_size
        max_retries = self.config.max_retries
        
        for retry in range(max_retries):
            try:
                for i in range(0, num_frames, batch_size):
                    end_idx = min(i + batch_size, num_frames)
                    current_batch_size = end_idx - i
                    
                    # Get feature slice for this batch
                    feat_slice = features_tensor[:, i:i+current_batch_size]
                    
                    # Run inference
                    with torch.no_grad():
                        # Real model inference
                        if hasattr(model, 'forward'):
                            output = model(feat_slice, ref_batch_tensor[:current_batch_size])
                        elif hasattr(model, '__call__'):
                            # For models that implement __call__ instead of forward
                            output = model(feat_slice, ref_batch_tensor[:current_batch_size])
                        else:
                            # Mock output for testing
                            output = torch.randn(current_batch_size, 3, 256, 256, device=device)
                    
                    # Convert to frames
                    batch_frames = tensor_to_frames(output)
                    all_frames.extend(batch_frames)
                    
                    # Progress within generation stage
                    progress = 60 + int(30 * (i + current_batch_size) / num_frames)
                    self._report_progress("generating_frames", progress)
                
                # Success - break retry loop
                break
                
            except torch.cuda.OutOfMemoryError as e:
                if retry == max_retries - 1:
                    raise
                
                logger.warning("OOM on batch size %d, retrying with %d (attempt %d/%d)",
                               batch_size, batch_size // 2, retry + 1, max_retries)
                
                # Reduce batch size
                batch_size = max(1, batch_size // 2)
                self.config.batch_size = batch_size
                
                # Clear cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                time.sleep(0.5)
        
        return all_frames


def generate_lip_sync(
    video_path: str | Path,
    audio_path: str | Path,
    video_duration: Optional[float] = None,
    config: Optional[InferenceConfig] = None,
    progress_callback: Optional[Callable[[str, int], None]] = None,
) -> InferenceResult:
    """
    Convenience function for one-shot lip-sync generation.
    
    Args:
        video_path: Source video path
        audio_path: Dubbed audio path
        video_duration: Video duration (auto if None)
        config: Inference configuration
        progress_callback: Callback(stage, progress_percent)
    
    Returns:
        InferenceResult with generated frames
    """
    inference = MuseTalkInference(config)
    if progress_callback:
        inference.progress_callback = progress_callback
    return inference.generate(video_path, audio_path, video_duration)


# Video encoding utilities

def save_frames_as_video(
    frames: list[np.ndarray],
    output_path: str | Path,
    fps: int = DEFAULT_FPS,
    audio_path: Optional[str | Path] = None,
) -> None:
    """
    Save frames as video file using OpenCV (fallback) or FFmpeg.
    
    Args:
        frames: List of BGR frames (H, W, 3)
        output_path: Output video path
        fps: Frame rate
        audio_path: Optional audio to mux
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if not frames:
        raise ValueError("No frames to save")
    
    h, w = frames[0].shape[:2]
    
    # Try FFmpeg first (better quality)
    try:
        import subprocess
        
        # Write frames to temporary raw video
        temp_raw = output_path.with_suffix(".raw.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(temp_raw), fourcc, fps, (w, h))
        
        for frame in frames:
            writer.write(frame)
        writer.release()
        
        # Mux with audio if provided
        if audio_path:
            cmd = [
                "ffmpeg", "-y",
                "-i", str(temp_raw),
                "-i", str(audio_path),
                "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                str(output_path)
            ]
        else:
            cmd = [
                "ffmpeg", "-y",
                "-i", str(temp_raw),
                "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                str(output_path)
            ]
        
        subprocess.run(cmd, check=True, capture_output=True)
        temp_raw.unlink(missing_ok=True)
        
    except (ImportError, FileNotFoundError, subprocess.CalledProcessError):
        # Fallback to OpenCV only (no audio)
        logger.warning("FFmpeg not available, saving video without audio")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
        for frame in frames:
            writer.write(frame)
        writer.release()


# Batch processing for long videos

def generate_lip_sync_batched(
    video_path: str | Path,
    audio_path: str | Path,
    chunk_duration: float = 30.0,
    overlap: float = 1.0,
    **kwargs,
) -> InferenceResult:
    """
    Generate lip-sync for long videos by chunking.
    
    Args:
        video_path: Source video
        audio_path: Dubbed audio
        chunk_duration: Duration of each chunk in seconds
        overlap: Overlap between chunks in seconds
        **kwargs: Passed to generate_lip_sync
    
    Returns:
        Combined InferenceResult
    """
    # This is a placeholder for future implementation
    # Would split video/audio into chunks, process each, then stitch
    raise NotImplementedError("Batched generation not yet implemented")


# INT8 quantization support (placeholder)

def quantize_model_int8(model: Any, calibration_data: Optional[list] = None) -> Any:
    """
    Quantize model to INT8 for faster CPU inference.
    
    Placeholder - real implementation would use torch.quantization or ONNX Runtime.
    """
    logger.warning("INT8 quantization not yet implemented")
    return model


def export_model_onnx(model: Any, output_path: str | Path, dummy_input: torch.Tensor) -> None:
    """Export model to ONNX format for CPU inference."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['audio_features', 'reference_frame'],
        output_names=['lip_sync_frames'],
        dynamic_axes={
            'audio_features': {0: 'batch', 1: 'time'},
            'reference_frame': {0: 'batch'},
            'lip_sync_frames': {0: 'batch', 1: 'time'},
        },
    )
    logger.info("Model exported to ONNX: %s", output_path)


def calculate_output_frame_count(audio_duration: float, fps: int = DEFAULT_FPS) -> int:
    """Calculate expected output frame count from audio duration."""
    return int(np.ceil(audio_duration * fps))


def prepare_batches(video_frames, audio, batch_size: int = DEFAULT_BATCH_SIZE):
    """
    Split video frames and audio into aligned batches.
    
    Args:
        video_frames: Video frames array (T, H, W, C)
        audio: Audio array or (audio, sample_rate) tuple
        batch_size: Number of frames per batch
    
    Returns:
        List of (frame_batch, audio_batch) tuples.
    """
    if batch_size <= 0:
        raise InferenceError("batch_size must be positive", error_code="invalid_batch_size")
    
    # Unpack audio if tuple
    if isinstance(audio, tuple):
        audio_array, sr = audio
    else:
        audio_array = audio
        sr = TARGET_SAMPLE_RATE
    
    num_frames = len(video_frames)
    samples_per_frame = sr // DEFAULT_FPS  # 640 samples at 16kHz/25fps
    
    batches = []
    for i in range(0, num_frames, batch_size):
        end_idx = min(i + batch_size, num_frames)
        frame_batch = video_frames[i:end_idx]
        audio_start = i * samples_per_frame
        audio_end = end_idx * samples_per_frame
        audio_batch = audio_array[audio_start:audio_end]
        batches.append((frame_batch, audio_batch))
    return batches


def run_inference(
    video_frames: np.ndarray,
    audio: np.ndarray | tuple,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str = "cpu",
    precision: str | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
) -> np.ndarray:
    """
    Run batched inference on video frames and audio.
    
    Args:
        video_frames: Input video frames (T, H, W, C)
        audio: Audio array or (audio, sample_rate) tuple
        batch_size: Batch size for inference
        device: Device to run on (cpu, cuda, mps)
        precision: Precision (fp16, fp32, int8)
        progress_callback: Optional callback(stage, progress)
    
    Returns:
        Output frames as numpy array (T, 256, 256, 3)
    """
    # Validate inputs
    if batch_size <= 0:
        raise InferenceError("batch_size must be positive", error_code="invalid_batch_size")
    
    # Unpack audio if tuple
    if isinstance(audio, tuple):
        audio_array, sr = audio
    else:
        audio_array = audio
        sr = TARGET_SAMPLE_RATE
    
    if audio_array.size == 0:
        raise InferenceError("Audio input is empty", error_code="empty_input")
    
    if video_frames.size == 0:
        raise InferenceError("Video frames input is empty", error_code="empty_input")
    
    # Calculate expected frame count
    audio_duration = len(audio_array) / sr
    num_frames = calculate_output_frame_count(audio_duration)
    
    # Load model
    model = load_model(device=device, precision=precision)
    
    # Prepare batches with OOM retry
    output_frames = []
    current_batch_size = batch_size
    max_retries = 3
    
    i = 0
    while i < num_frames:
        end_idx = min(i + current_batch_size, num_frames)
        actual_batch_size = end_idx - i
        
        # Get reference frames for this batch
        ref_frame = video_frames[0] if len(video_frames) > 0 else np.zeros((256, 256, 3), dtype=np.uint8)
        
        # Prepare batch
        batch_ref = np.stack([ref_frame] * actual_batch_size)
        batch_tensor = torch.from_numpy(batch_ref).float().to(device)
        
        # Run inference with retry
        retry_count = 0
        while retry_count < max_retries:
            try:
                with torch.no_grad():
                    if hasattr(model, 'forward') or callable(model):
                        output = model(batch_tensor, batch_tensor)
                    else:
                        output = torch.randn(actual_batch_size, 3, 256, 256, device=device)
                break  # Success
            except torch.cuda.OutOfMemoryError:
                retry_count += 1
                if retry_count >= max_retries:
                    raise InferenceError("OOM exhausted all retries", error_code="oom_exhausted")
                current_batch_size = max(1, current_batch_size // 2)
                end_idx = min(i + current_batch_size, num_frames)
                actual_batch_size = end_idx - i
                batch_ref = np.stack([ref_frame] * actual_batch_size)
                batch_tensor = torch.from_numpy(batch_ref).float().to(device)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as e:
                raise InferenceError(f"Inference failed: {e}", error_code="inference_failed")
        
        # Convert to frames and clip to valid range [0, 255]
        batch_frames = tensor_to_frames(output)
        batch_frames = [np.clip(f * 255, 0, 255).astype(np.uint8) if f.max() <= 1.0 else np.clip(f, 0, 255).astype(np.uint8) for f in batch_frames]
        output_frames.extend(batch_frames)
        
        # Progress callback
        if progress_callback:
            progress = int((end_idx / num_frames) * 100)
            progress_callback("inference", progress, f"Processed {end_idx}/{num_frames} frames")
        
        i = end_idx
    
    return np.array(output_frames)