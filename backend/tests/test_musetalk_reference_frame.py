"""Unit tests for MuseTalk reference frame extraction and face detection.

Following TDD workflow: RED phase - tests written first, expected to fail
until implementation is added in services/musetalk/reference_frame.py
"""
import numpy as np
import pytest
from unittest.mock import patch, MagicMock, PropertyMock


class TestMuseTalkReferenceFrameExtraction:
    """Tests for reference frame extraction from various video aspect ratios."""

    def test_extract_frame_16_9(self, synthetic_video_frames, temp_cache_dir):
        """Extract frame from 1920x1080 video (16:9 landscape)."""
        from services.musetalk.reference_frame import extract_reference_frame
        
        # Create mock video with 16:9 frames
        frames_16_9 = [cv2.resize(f, (1920, 1080)) for f in synthetic_video_frames]
        
        with patch("cv2.VideoCapture") as mock_cap:
            mock_instance = mock_cap.return_value
            mock_instance.isOpened.return_value = True
            mock_instance.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FRAME_COUNT: len(frames_16_9),
                cv2.CAP_PROP_FRAME_WIDTH: 1920,
                cv2.CAP_PROP_FRAME_HEIGHT: 1080,
                cv2.CAP_PROP_FPS: 30,
            }.get(prop, 0)
            
            frame_iter = iter(frames_16_9)
            def mock_read():
                try:
                    return True, next(frame_iter)
                except StopIteration:
                    return False, None
            mock_instance.read.side_effect = mock_read
            
            frame, frame_index = extract_reference_frame("dummy.mp4", timestamp=1.0)
        
        assert frame is not None
        assert frame.shape == (256, 256, 3)  # Resized to model input size
        assert frame_index >= 0

    def test_extract_frame_9_16(self, synthetic_video_frames, temp_cache_dir):
        """Extract frame from 1080x1920 video (9:16 portrait)."""
        from services.musetalk.reference_frame import extract_reference_frame
        
        frames_9_16 = [cv2.resize(f, (1080, 1920)) for f in synthetic_video_frames]
        
        with patch("services.musetalk.reference_frame.FaceDetector") as mock_detector_class, \
             patch("cv2.VideoCapture") as mock_cap:
            mock_detector = mock_detector_class.return_value
            mock_detector.detect.return_value = [{"bbox": (240, 700, 840, 1300), "confidence": 0.9, "landmarks": None}]
            mock_instance = mock_cap.return_value
            mock_instance = mock_cap.return_value
            mock_instance.isOpened.return_value = True
            mock_instance.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FRAME_COUNT: len(frames_9_16),
                cv2.CAP_PROP_FRAME_WIDTH: 1080,
                cv2.CAP_PROP_FRAME_HEIGHT: 1920,
                cv2.CAP_PROP_FPS: 30,
            }.get(prop, 0)
            
            frame_iter = iter(frames_9_16)
            def mock_read():
                try:
                    return True, next(frame_iter)
                except StopIteration:
                    return False, None
            mock_instance.read.side_effect = mock_read
            
            frame, frame_index = extract_reference_frame("dummy.mp4", timestamp=0.5)
        
        assert frame is not None
        assert frame.shape == (256, 256, 3)
        assert frame_index >= 0

    def test_extract_frame_4_3(self, synthetic_video_frames, temp_cache_dir):
        """Extract frame from 1440x1080 video (4:3)."""
        from services.musetalk.reference_frame import extract_reference_frame
        
        frames_4_3 = [cv2.resize(f, (1440, 1080)) for f in synthetic_video_frames]
        
        with patch("cv2.VideoCapture") as mock_cap:
            mock_instance = mock_cap.return_value
            mock_instance.isOpened.return_value = True
            mock_instance.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FRAME_COUNT: len(frames_4_3),
                cv2.CAP_PROP_FRAME_WIDTH: 1440,
                cv2.CAP_PROP_FRAME_HEIGHT: 1080,
                cv2.CAP_PROP_FPS: 30,
            }.get(prop, 0)
            
            frame_iter = iter(frames_4_3)
            def mock_read():
                try:
                    return True, next(frame_iter)
                except StopIteration:
                    return False, None
            mock_instance.read.side_effect = mock_read
            
            frame, frame_index = extract_reference_frame("dummy.mp4", timestamp=0.0)
        
        assert frame is not None
        assert frame.shape == (256, 256, 3)

    def test_extract_frame_1_1(self, synthetic_video_frames, temp_cache_dir):
        """Extract frame from 1080x1080 video (1:1 square)."""
        from services.musetalk.reference_frame import extract_reference_frame
        
        frames_1_1 = [cv2.resize(f, (1080, 1080)) for f in synthetic_video_frames]
        
        with patch("cv2.VideoCapture") as mock_cap:
            mock_instance = mock_cap.return_value
            mock_instance.isOpened.return_value = True
            mock_instance.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FRAME_COUNT: len(frames_1_1),
                cv2.CAP_PROP_FRAME_WIDTH: 1080,
                cv2.CAP_PROP_FRAME_HEIGHT: 1080,
                cv2.CAP_PROP_FPS: 30,
            }.get(prop, 0)
            
            frame_iter = iter(frames_1_1)
            def mock_read():
                try:
                    return True, next(frame_iter)
                except StopIteration:
                    return False, None
            mock_instance.read.side_effect = mock_read
            
            frame, frame_index = extract_reference_frame("dummy.mp4", timestamp=2.0)
        
        assert frame is not None
        assert frame.shape == (256, 256, 3)


class TestMuseTalkFaceDetection:
    """Tests for face detection in reference frames."""

    def test_face_detection_front_face(self, synthetic_video_frames):
        """Single front-facing face detected with high confidence."""
        from services.musetalk.reference_frame import detect_face
        
        # Use a frame with clear front face
        frame = synthetic_video_frames[0]
        
        with patch("services.musetalk.reference_frame.FaceDetector") as mock_detector_class:
            mock_detector = mock_detector_class.return_value
            # Return a face detection with high confidence
            mock_detector.detect.return_value = [{
                "bbox": [240, 140, 400, 340],  # x1, y1, x2, y2
                "confidence": 0.95,
                "landmarks": None
            }]
            
            face_bbox, confidence = detect_face(frame)
        
        assert face_bbox is not None
        assert confidence > 0.9
        assert len(face_bbox) == 4

    def test_face_detection_side_profile(self, synthetic_video_frames):
        """Side profile detected with lower confidence."""
        from services.musetalk.reference_frame import detect_face
        
        # Create a side profile frame (asymmetric face)
        frame = synthetic_video_frames[0].copy()
        
        with patch("services.musetalk.reference_frame.FaceDetector") as mock_detector_class:
            mock_detector = mock_detector_class.return_value
            mock_detector.detect.return_value = [{
                "bbox": [280, 160, 380, 320],  # Narrower bbox for profile
                "confidence": 0.65,
                "landmarks": None
            }]
            
            face_bbox, confidence = detect_face(frame)
        
        assert face_bbox is not None
        assert 0.4 < confidence < 0.8  # Lower confidence for profile

    def test_face_detection_multiple_faces_picks_largest(self, synthetic_video_frames):
        """Multiple faces -> picks largest by bounding box area."""
        from services.musetalk.reference_frame import detect_face
        
        frame = synthetic_video_frames[0]
        
        with patch("services.musetalk.reference_frame.FaceDetector") as mock_detector_class:
            mock_detector = mock_detector_class.return_value
            # Two faces: one small, one large
            mock_detector.detect.return_value = [
                {"bbox": [100, 100, 150, 150], "confidence": 0.9, "landmarks": None},  # Small: 2500
                {"bbox": [200, 150, 450, 400], "confidence": 0.85, "landmarks": None},  # Large: 62500
            ]
            
            face_bbox, confidence = detect_face(frame)
        
        assert face_bbox is not None
        # Should pick the larger face
        assert face_bbox == (200, 150, 450, 400)
        assert confidence == 0.85

    def test_no_face_detected_returns_structured_error(self, synthetic_video_frames):
        """No face detected returns structured error with frame index."""
        from services.musetalk.reference_frame import detect_face, FaceDetectionError
        
        frame = np.zeros((480, 640, 3), dtype=np.uint8)  # Blank frame, no face
        
        with patch("services.musetalk.reference_frame.FaceDetector") as mock_detector_class:
            mock_detector = mock_detector_class.return_value
            mock_detector.detect.return_value = []  # No faces
            
            with pytest.raises(FaceDetectionError) as exc_info:
                detect_face(frame)
            
            error = exc_info.value
            assert error.error_code == "no_face_detected"
            assert "frame_index" in error.details

    def test_frame_index_returned_correctly(self, synthetic_video_frames):
        """Frame index matches requested timestamp."""
        from services.musetalk.reference_frame import extract_reference_frame
        
        frames = synthetic_video_frames
        fps = 30
        
        with patch("cv2.VideoCapture") as mock_cap:
            mock_instance = mock_cap.return_value
            mock_instance.isOpened.return_value = True
            mock_instance.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FRAME_COUNT: len(frames),
                cv2.CAP_PROP_FRAME_WIDTH: 640,
                cv2.CAP_PROP_FRAME_HEIGHT: 480,
                cv2.CAP_PROP_FPS: fps,
            }.get(prop, 0)
            
            frame_iter = iter(frames)
            def mock_read():
                try:
                    return True, next(frame_iter)
                except StopIteration:
                    return False, None
            mock_instance.read.side_effect = mock_read
            
            # Request frame at specific timestamps (10 frames at 30fps = 0.33s total)
            _, idx_0 = extract_reference_frame("dummy.mp4", timestamp=0.0)
            _, idx_1 = extract_reference_frame("dummy.mp4", timestamp=0.1)  # 3 frames in
            _, idx_2 = extract_reference_frame("dummy.mp4", timestamp=0.2)  # 6 frames in
        
        assert idx_0 == 0
        assert idx_1 == 3
        assert idx_2 == 6


class TestMuseTalkReferenceFrameEdgeCases:
    """Edge case tests for reference frame extraction."""

    def test_video_too_short_returns_first_frame(self, synthetic_video_frames):
        """Video shorter than requested timestamp returns first/last frame."""
        from services.musetalk.reference_frame import extract_reference_frame
        
        frames = synthetic_video_frames[:2]  # Only 2 frames
        
        with patch("cv2.VideoCapture") as mock_cap:
            mock_instance = mock_cap.return_value
            mock_instance.isOpened.return_value = True
            mock_instance.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FRAME_COUNT: len(frames),
                cv2.CAP_PROP_FRAME_WIDTH: 640,
                cv2.CAP_PROP_FRAME_HEIGHT: 480,
                cv2.CAP_PROP_FPS: 30,
            }.get(prop, 0)
            
            frame_iter = iter(frames)
            def mock_read():
                try:
                    return True, next(frame_iter)
                except StopIteration:
                    return False, None
            mock_instance.read.side_effect = mock_read
            
            # Request frame at 10 seconds (way beyond video length)
            frame, frame_index = extract_reference_frame("dummy.mp4", timestamp=10.0)
        
        assert frame is not None
        assert frame_index == len(frames) - 1  # Should return last frame

    def test_invalid_video_path_raises_error(self):
        """Invalid video path raises appropriate error."""
        from services.musetalk.reference_frame import extract_reference_frame, VideoLoadError
        
        with patch("cv2.VideoCapture") as mock_cap:
            mock_instance = mock_cap.return_value
            mock_instance.isOpened.return_value = False
            
            with pytest.raises(VideoLoadError) as exc_info:
                extract_reference_frame("nonexistent.mp4", timestamp=0.0)
            
            assert exc_info.value.error_code == "video_load_failed"

    def test_corrupted_frame_handled_gracefully(self, synthetic_video_frames):
        """Corrupted frame in video stream handled gracefully."""
        from services.musetalk.reference_frame import extract_reference_frame
        
        frames = synthetic_video_frames.copy()
        # Simulate corrupted frame (None will be returned by mock_read)
        corrupted_frames = list(frames)
        corrupted_frames[1] = None
        
        with patch("cv2.VideoCapture") as mock_cap:
            mock_instance = mock_cap.return_value
            mock_instance.isOpened.return_value = True
            mock_instance.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FRAME_COUNT: len(frames),
                cv2.CAP_PROP_FRAME_WIDTH: 640,
                cv2.CAP_PROP_FRAME_HEIGHT: 480,
                cv2.CAP_PROP_FPS: 30,
            }.get(prop, 0)
            
            frame_iter = iter(corrupted_frames)
            def mock_read():
                try:
                    f = next(frame_iter)
                    return f is not None, f
                except StopIteration:
                    return False, None
            mock_instance.read.side_effect = mock_read
            
            # Should skip corrupted frame and continue
            frame, frame_index = extract_reference_frame("dummy.mp4", timestamp=0.5)
        
        assert frame is not None


# Import cv2 at module level for tests that need it
try:
    import cv2
except ImportError:
    cv2 = None
    pytestmark = pytest.mark.skip(reason="OpenCV not available")