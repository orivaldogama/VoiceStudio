"""Generate synthetic test fixtures for MuseTalk lip-sync tests.

Creates:
- sample_video.mp4: synthetic video with a face-like pattern (16:9, 9:16, 4:3, 1:1)
- sample_audio.wav: 440Hz sine wave at 16kHz mono
- expected_frame.png: reference 256x256 aligned face
"""
import cv2
import numpy as np
import soundfile as sf
from pathlib import Path

OUT = Path(__file__).parent


def make_face_frame(w: int, h: int) -> np.ndarray:
    """Draw a simple face-like pattern on a frame."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    rx, ry = int(w * 0.12), int(h * 0.18)
    cv2.ellipse(frame, (cx, cy), (rx, ry), 0, 0, 360, (200, 180, 160), -1)
    cv2.circle(frame, (cx - rx // 2, cy - ry // 3), max(2, rx // 8), (50, 50, 50), -1)
    cv2.circle(frame, (cx + rx // 2, cy - ry // 3), max(2, rx // 8), (50, 50, 50), -1)
    cv2.ellipse(frame, (cx, cy + ry // 2), (rx // 3, ry // 5), 0, 0, 180, (100, 50, 50), -1)
    return frame


def generate_video(path: Path, w: int, h: int, fps: int = 25, seconds: float = 2.0):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    n = int(fps * seconds)
    for i in range(n):
        frame = make_face_frame(w, h)
        writer.write(frame)
    writer.release()
    print(f"Created {path} ({w}x{h}, {n} frames)")


def generate_audio(path: Path, sr: int = 16000, seconds: float = 2.0, freq: float = 440.0):
    t = np.linspace(0, seconds, int(sr * seconds))
    audio = 0.5 * np.sin(2 * np.pi * freq * t).astype(np.float32)
    sf.write(str(path), audio, sr)
    print(f"Created {path} ({sr}Hz, {seconds}s, {freq}Hz)")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    generate_video(OUT / "sample_16_9.mp4", 1920, 1080)
    generate_video(OUT / "sample_9_16.mp4", 1080, 1920)
    generate_video(OUT / "sample_4_3.mp4", 1440, 1080)
    generate_video(OUT / "sample_1_1.mp4", 1080, 1080)
    generate_audio(OUT / "sample_audio.wav")
    frame = make_face_frame(256, 256)
    cv2.imwrite(str(OUT / "expected_frame.png"), frame)
    print("Created expected_frame.png (256x256)")


if __name__ == "__main__":
    main()
