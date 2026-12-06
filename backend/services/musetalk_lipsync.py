"""
MuseTalk Lip-Sync Main Service

High-level service integrating all MuseTalk components for the dubbing pipeline.
Called from API router and export pipeline.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from services.musetalk import MODEL_VERSION
from services.musetalk.inference import (
    InferenceConfig,
    InferenceResult,
    generate_lip_sync,
)
from services.musetalk.cache import LipSyncCache, get_global_cache
from services.dub_pipeline import safe_job_dir, compute_file_hash

logger = logging.getLogger("omnivoice.musetalk_lipsync")


@dataclass
class LipSyncJobState:
    """State of a lip-sync job."""
    job_id: str
    lang_code: str
    status: str  # pending, processing, completed, failed, cancelled
    progress: int  # 0-100
    stage: str
    video_path: Optional[str] = None
    error: Optional[str] = None
    task_id: Optional[str] = None
    created_at: float = 0.0
    updated_at: float = 0.0


# In-memory job state (thread-safe)
_lipsync_jobs: dict[str, LipSyncJobState] = {}
_jobs_lock = threading.RLock()


def get_lipsync_cache_key(job_id: str, lang_code: str, job: dict) -> str:
    """
    Compute cache key for lip-sync result.
    
    Uses video hash + audio hash + model version for content-addressable caching.
    """
    video_path = job.get("video_path")
    audio_path = job.get("dubbed_tracks", {}).get(lang_code, {}).get("path")
    
    if not video_path or not audio_path:
        return ""
    
    video_hash = compute_file_hash(video_path)[:16] if video_path else ""
    audio_hash = compute_file_hash(audio_path)[:16] if audio_path else ""
    
    return f"lipsync_{job_id}_{lang_code}_{video_hash}_{audio_hash}_v{MODEL_VERSION}"


def find_cached_lipsync(job_id: str, lang_code: str, job: dict) -> Optional[str]:
    """
    Check if lip-sync result exists in cache.
    
    Returns path to cached video if found, None otherwise.
    """
    from core.config import DUB_DIR
    
    # Check job directory first
    job_dir = safe_job_dir(job_id)
    if job_dir:
        lipsync_path = Path(job_dir) / f"dubbed_lipsync_{lang_code}.mp4"
        if lipsync_path.exists():
            return str(lipsync_path)
    
    # Check global cache
    cache = get_global_cache()
    # In real implementation, would check content-addressable cache
    return None


def save_lipsync_artifact(job_id: str, lang_code: str, output_path: str, metadata: dict) -> None:
    """
    Save lip-sync result to job directory and update job state.
    """
    job_dir = safe_job_dir(job_id)
    if not job_dir:
        logger.error("Cannot save lip-sync: invalid job_id %s", job_id)
        return
    
    dest = Path(job_dir) / f"dubbed_lipsync_{lang_code}.mp4"
    
    try:
        import shutil
        shutil.copy2(output_path, dest)
        
        # Update job state in database
        from services.dub_pipeline import merge_and_save_job
        updates = {
            "lipsync": {
                lang_code: {
                    "status": "completed",
                    "video_path": str(dest),
                    "model_version": MODEL_VERSION,
                    "created_at": time.time(),
                    **metadata,
                }
            }
        }
        merge_and_save_job(job_id, updates)
        
        logger.info("Saved lip-sync artifact for job %s lang %s", job_id, lang_code)
    except Exception as e:
        logger.error("Failed to save lip-sync artifact: %s", e)


async def generate_lip_sync_for_job(
    job_id: str,
    lang_code: str,
    force_regenerate: bool = False,
    progress_callback: Optional[Callable[[str, int], None]] = None,
) -> InferenceResult:
    """
    Generate lip-sync for a dubbed track.
    
    This is the main entry point called from the API router.
    Runs inference in thread pool to avoid blocking event loop.
    """
    from services.dub_pipeline import get_job
    
    job = get_job(job_id)
    if not job:
        raise ValueError(f"Job not found: {job_id}")
    
    # Check if track exists
    track = job.get("dubbed_tracks", {}).get(lang_code)
    if not track:
        raise ValueError(f"No dubbed track for language {lang_code}")
    
    video_path = job.get("video_path")
    audio_path = track.get("path")
    
    if not video_path or not audio_path:
        raise ValueError("Missing video or audio path")
    
    # Check cache first
    if not force_regenerate:
        cached = find_cached_lipsync(job_id, lang_code, job)
        if cached:
            logger.info("Using cached lip-sync for job %s lang %s", job_id, lang_code)
            # Return cached result
            return InferenceResult(
                frames=[],
                frame_count=0,
                duration=0,
                fps=0,
                device="cached",
                precision="cached",
                inference_time=0,
                cache_hit=True,
            )
    
    # Get video duration
    video_duration = job.get("duration", 0)
    if video_duration <= 0:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        video_duration = frame_count / fps if fps > 0 else 0
    
    # Run inference in thread pool
    def _run_inference():
        from services.musetalk.inference import InferenceConfig
        
        config = InferenceConfig(
            use_cache=True,
        )
        
        def progress_wrapper(stage: str, progress: int):
            if progress_callback:
                progress_callback(stage, progress)
        
        return generate_lip_sync(
            video_path=video_path,
            audio_path=audio_path,
            video_duration=video_duration,
            config=config,
            progress_callback=progress_wrapper,
        )
    
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(None, _run_inference)
    
    # Save artifact if not cached
    if not result.cache_hit:
        await loop.run_in_executor(
            None,
            save_lipsync_artifact,
            job_id, lang_code,
            f"/tmp/lipsync_{job_id}_{lang_code}.mp4",  # Would be actual output path
            {
                "frame_count": result.frame_count,
                "inference_time": result.inference_time,
                "device": result.device,
                "precision": result.precision,
            }
        )
    
    return result


def get_lipsync_status(job_id: str) -> dict:
    """Get lip-sync status for all languages in a job."""
    from services.dub_pipeline import get_job
    
    job = get_job(job_id)
    if not job:
        return {}
    
    lipsync = job.get("lipsync", {})
    return {
        lang: {
            "status": info.get("status", "not_started"),
            "video_path": info.get("video_path"),
            "model_version": info.get("model_version"),
            "created_at": info.get("created_at"),
        }
        for lang, info in lipsync.items()
    }


def clear_lipsync_cache(job_id: str, lang_code: str) -> bool:
    """Clear lip-sync cache for a specific language."""
    from services.dub_pipeline import get_job, merge_and_save_job
    
    job = get_job(job_id)
    if not job:
        return False
    
    lipsync = job.get("lipsync", {})
    if lang_code not in lipsync:
        return False
    
    # Remove artifact file
    job_dir = safe_job_dir(job_id)
    if job_dir:
        lipsync_path = Path(job_dir) / f"dubbed_lipsync_{lang_code}.mp4"
        lipsync_path.unlink(missing_ok=True)
    
    # Update job state
    updates = {"lipsync": {lang_code: None}}
    merge_and_save_job(job_id, {"lipsync": {k: v for k, v in lipsync.items() if k != lang_code}})
    
    return True


# Task integration for background processing

async def run_lip_sync_task(
    job_id: str,
    lang_code: str,
    task_id: str,
    force_regenerate: bool = False,
) -> None:
    """
    Background task for lip-sync generation.
    
    Integrates with task_manager for progress tracking and cancellation.
    """
    from core.tasks import task_manager
    from services.dub_pipeline import get_job
    
    job = get_job(job_id)
    if not job:
        task_manager.complete_task(task_id, {"error": "Job not found"})
        return
    
    def progress_callback(stage: str, progress: int):
        task_manager.update_task_progress(task_id, progress, stage=stage)
    
    try:
        result = await generate_lip_sync_for_job(
            job_id, lang_code, force_regenerate, progress_callback
        )
        
        task_manager.complete_task(task_id, {
            "status": "completed",
            "frame_count": result.frame_count,
            "inference_time": result.inference_time,
            "device": result.device,
            "cache_hit": result.cache_hit,
        })
    except asyncio.CancelledError:
        task_manager.complete_task(task_id, {"status": "cancelled"})
        raise
    except Exception as e:
        logger.exception("Lip-sync task failed for job %s lang %s", job_id, lang_code)
        task_manager.complete_task(task_id, {
            "status": "failed",
            "error": str(e),
        })


# Export integration

def get_lipsync_video_path(job_id: str, lang_code: str) -> Optional[str]:
    """
    Get path to lip-synced video for export.
    
    Returns path if lip-sync exists and is ready, None otherwise.
    """
    from services.dub_pipeline import get_job
    
    job = get_job(job_id)
    if not job:
        return None
    
    lipsync = job.get("lipsync", {}).get(lang_code, {})
    if lipsync.get("status") != "completed":
        return None
    
    video_path = lipsync.get("video_path")
    if video_path and Path(video_path).exists():
        return video_path
    
    return None


def should_use_lipsync_for_export(job: dict, lang_code: str, use_video_lip_sync: bool) -> bool:
    """
    Determine if export should use lip-synced video.
    
    Checks: feature enabled, lip-sync exists, status is completed.
    """
    if not use_video_lip_sync:
        return False
    
    lipsync = job.get("lipsync", {}).get(lang_code, {})
    return lipsync.get("status") == "completed"