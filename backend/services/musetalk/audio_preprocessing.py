"""
MuseTalk Audio Preprocessing

Prepares audio for MuseTalk inference: resample to 16kHz, convert to mono,
match duration to video, output as float32 in [-1, 1].
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

logger = logging.getLogger("omnivoice.musetalk.audio_preprocessing")

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1  # Mono
TARGET_DTYPE = np.float32


class AudioProcessingError(Exception):
    """Raised when audio processing fails."""
    def __init__(self, message: str, error_code: str = "audio_processing_failed", details: dict | None = None):
        super().__init__(message)
        self.error_code = error_code
        self.details = details or {}


def stereo_to_mono(audio: np.ndarray) -> np.ndarray:
    """
    Convert stereo audio to mono by averaging channels.
    
    Args:
        audio: (samples, channels) or (samples,) array
    
    Returns:
        1D mono array (samples,)
    """
    if audio.ndim == 1:
        return audio
    # audio shape: (samples, channels)
    return audio.mean(axis=1).astype(np.float32)


def load_audio(
    audio_path: Union[str, Path],
    target_sr: int = TARGET_SAMPLE_RATE,
    target_channels: int = TARGET_CHANNELS,
) -> Tuple[np.ndarray, int]:
    """
    Load audio file and convert to target format.
    
    Returns:
        (audio_array, sample_rate) where audio_array is float32 in [-1, 1]
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    if SOUNDFILE_AVAILABLE:
        audio, sr = sf.read(audio_path, dtype='float32', always_2d=True)
        # soundfile returns (samples, channels)
        if audio.ndim == 2:
            audio = audio.T  # (channels, samples)
    elif LIBROSA_AVAILABLE:
        audio, sr = librosa.load(audio_path, sr=None, mono=False)
        if audio.ndim == 1:
            audio = audio[np.newaxis, :]  # (1, samples)
    else:
        raise ImportError("Either soundfile or librosa required for audio loading")
    
    # Convert to target channels
    if audio.shape[0] > target_channels:
        # Stereo to mono: average channels
        audio = audio.mean(axis=0, keepdims=True)
    elif audio.shape[0] < target_channels:
        # Mono to stereo (shouldn't happen for target_channels=1)
        audio = np.repeat(audio, target_channels, axis=0)
    
    # Resample if needed
    if sr != target_sr:
        audio = resample_audio(audio, sr, target_sr)
        sr = target_sr
    
    # Ensure float32 and [-1, 1] range
    audio = audio.astype(np.float32)
    if audio.max() > 1.0 or audio.min() < -1.0:
        # Normalize if outside range
        max_abs = np.abs(audio).max()
        if max_abs > 0:
            audio = audio / max_abs
    
    return audio.squeeze(), sr  # Return as 1D array for mono


def resample_audio(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int,
) -> np.ndarray:
    """
    Resample audio using librosa (high quality) or torch (fast).
    
    Args:
        audio: (channels, samples) or (samples,) array
        orig_sr: Original sample rate
        target_sr: Target sample rate
    
    Returns:
        Resampled audio with same channel structure
    """
    if orig_sr == target_sr:
        return audio
    
    # Ensure 2D: (channels, samples)
    if audio.ndim == 1:
        audio = audio[np.newaxis, :]
        squeeze = True
    else:
        squeeze = False
    
    if LIBROSA_AVAILABLE:
        # High-quality resampling with librosa
        resampled = np.stack([
            librosa.resample(ch, orig_sr=orig_sr, target_sr=target_sr, res_type='kaiser_best')
            for ch in audio
        ], axis=0)
    else:
        # Fallback: torch resample (good quality, GPU accelerated)
        tensor = torch.from_numpy(audio).float()
        resampled_tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=int(tensor.shape[1] * target_sr / orig_sr),
            mode='linear',
            align_corners=False
        ).squeeze(0)
        resampled = resampled_tensor.numpy()
    
    if squeeze:
        resampled = resampled.squeeze(0)
    
    return resampled


def match_duration(
    audio: np.ndarray,
    target_duration: float,
    sample_rate: int = TARGET_SAMPLE_RATE,
    mode: str = "pad_trim",
) -> np.ndarray:
    """
    Match audio duration to target by padding or trimming.
    
    Args:
        audio: 1D audio array (samples,)
        target_duration: Target duration in seconds
        sample_rate: Sample rate
        mode: "pad_trim" (pad with zeros or trim), "trim_only", "pad_only"
    
    Returns:
        Audio array with exact target duration
    """
    target_samples = int(target_duration * sample_rate)
    current_samples = len(audio)
    
    if current_samples == target_samples:
        return audio
    
    if current_samples < target_samples:
        # Audio shorter than target - pad with zeros
        if mode in ("pad_trim", "pad_only"):
            padding = target_samples - current_samples
            audio = np.pad(audio, (0, padding), mode='constant', constant_values=0)
        elif mode == "trim_only":
            # Can't trim shorter audio, just return as-is
            warnings.warn(f"Audio shorter than target ({current_samples} < {target_samples}) but trim_only mode selected")
    else:
        # Audio longer than target - trim
        if mode in ("pad_trim", "trim_only"):
            audio = audio[:target_samples]
        elif mode == "pad_only":
            warnings.warn(f"Audio longer than target ({current_samples} > {target_samples}) but pad_only mode selected")
    
    return audio


def prepare_audio_for_musetalk(
    audio_path: Union[str, Path],
    video_duration: float,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """
    Full preprocessing pipeline for MuseTalk inference.
    
    Args:
        audio_path: Path to audio file (dubbed track)
        video_duration: Duration of video in seconds (to match)
        target_sr: Target sample rate (default 16000)
    
    Returns:
        float32 array of shape (target_samples,) in [-1, 1]
    """
    # Load and convert
    audio, sr = load_audio(audio_path, target_sr=target_sr)
    
    # Match duration to video
    audio = match_duration(audio, video_duration, sample_rate=target_sr)
    
    # Final validation
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    
    # Clamp to [-1, 1] just in case
    audio = np.clip(audio, -1.0, 1.0)
    
    logger.debug("Prepared audio: duration=%.2fs, samples=%d, sr=%d", 
                 len(audio) / target_sr, len(audio), target_sr)
    
    return audio


def preprocess_audio(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int = TARGET_SAMPLE_RATE,
    target_duration: float | None = None,
    video_duration: float | None = None,
) -> np.ndarray:
    """
    Full preprocessing pipeline for raw audio array.
    
    Args:
        audio: Input audio array (1D mono or 2D stereo)
        orig_sr: Original sample rate
        target_sr: Target sample rate (default 16000)
        target_duration: Optional target duration to match
        video_duration: Alias for target_duration (for API compatibility)
    
    Returns:
        float32 mono array in [-1, 1]
    
    Raises:
        ValueError: If audio is empty or contains NaN/Inf
    """
    if audio.size == 0:
        raise AudioProcessingError("Audio is empty", error_code="empty_audio")
    
    if np.isnan(audio).any():
        raise AudioProcessingError("Audio contains NaN values", error_code="invalid_audio_values")
    
    if np.isinf(audio).any():
        raise AudioProcessingError("Audio contains Inf values", error_code="invalid_audio_values")
    
    # Use video_duration if provided, otherwise target_duration
    duration = video_duration if video_duration is not None else target_duration
    
    # Convert to mono if stereo
    audio = stereo_to_mono(audio)
    
    # Resample
    if orig_sr != target_sr:
        audio = resample_audio(audio, orig_sr, target_sr)
    
    # Match duration if specified
    if duration is not None:
        audio = match_duration(audio, duration, sample_rate=target_sr)
    
    # Ensure float32 and [-1, 1] range
    audio = audio.astype(np.float32)
    audio = np.clip(audio, -1.0, 1.0)
    
    return audio


def audio_to_whisper_features(
    audio: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    n_mels: int = 80,
    hop_length: int = 160,
    n_fft: int = 400,
) -> np.ndarray:
    """
    Convert audio to log-mel spectrogram features for Whisper encoder.
    
    This is a placeholder - real implementation would use whisper's feature extractor.
    
    Returns:
        Features of shape (n_frames, n_mels) or (1, n_frames, n_mels)
    """
    if LIBROSA_AVAILABLE:
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
            power=2.0,
        )
        log_mel = np.log(mel_spec + 1e-10)
        return log_mel.T  # (frames, mels)
    
    # Fallback: return dummy features for testing
    n_frames = int(len(audio) / hop_length)
    return np.random.randn(n_frames, n_mels).astype(np.float32)


def get_audio_duration(audio_path: Union[str, Path]) -> float:
    """Get duration of audio file in seconds."""
    if SOUNDFILE_AVAILABLE:
        info = sf.info(audio_path)
        return info.frames / info.samplerate
    elif LIBROSA_AVAILABLE:
        return librosa.get_duration(path=audio_path)
    else:
        raise ImportError("soundfile or librosa required")


def validate_audio_for_musetalk(
    audio_path: Union[str, Path],
    min_duration: float = 0.1,
    max_duration: float = 3600.0,
) -> Tuple[bool, str]:
    """
    Validate audio file is suitable for MuseTalk inference.
    
    Returns:
        (is_valid, error_message)
    """
    try:
        duration = get_audio_duration(audio_path)
    except Exception as e:
        return False, f"Could not read audio: {e}"
    
    if duration < min_duration:
        return False, f"Audio too short: {duration:.2f}s (minimum {min_duration}s)"
    
    if duration > max_duration:
        return False, f"Audio too long: {duration:.2f}s (maximum {max_duration}s)"
    
    # Try loading
    try:
        audio, sr = load_audio(audio_path)
        if len(audio) == 0:
            return False, "Audio is empty"
        if np.all(audio == 0):
            return False, "Audio is silent (all zeros)"
    except Exception as e:
        return False, f"Audio load failed: {e}"
    
    return True, ""


# Tensor conversion utilities for inference pipeline

def audio_to_tensor(audio: np.ndarray, device: str = "cpu") -> torch.Tensor:
    """Convert numpy audio to torch tensor for inference."""
    tensor = torch.from_numpy(audio).float()
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)  # (1, samples)
    return tensor.to(device)


def tensor_to_audio(tensor: torch.Tensor) -> np.ndarray:
    """Convert torch tensor back to numpy audio."""
    return tensor.detach().cpu().numpy().squeeze()


def frames_to_tensor(frames: list[np.ndarray], device: str = "cpu") -> torch.Tensor:
    """Convert list of frames to batch tensor."""
    # frames: list of (H, W, 3) or (3, H, W)
    batch = []
    for frame in frames:
        if frame.ndim == 3 and frame.shape[2] == 3:
            # HWC to CHW
            frame = frame.transpose(2, 0, 1)
        batch.append(frame)
    return torch.from_numpy(np.stack(batch)).float().to(device)


def tensor_to_frames(tensor: torch.Tensor) -> list[np.ndarray]:
    """Convert batch tensor to list of frames."""
    # tensor: (B, C, H, W) -> list of (H, W, C)
    batch = tensor.detach().cpu().numpy()
    frames = []
    for i in range(batch.shape[0]):
        frame = batch[i].transpose(1, 2, 0)  # CHW to HWC
        frames.append(frame)
    return frames