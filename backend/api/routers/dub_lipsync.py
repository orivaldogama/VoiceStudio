"""
MuseTalk Lip-Sync API Router

Endpoints for generating and managing video lip-sync for dubbed tracks.
"""
from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse

from api.dependencies import require_consumer_reads_admin_writes
from core.tasks import task_manager
from services.dub_pipeline import get_job, _dub_jobs_lock
from services.musetalk_lipsync import (
    generate_lip_sync_for_job,
    get_lipsync_status,
    clear_lipsync_cache,
    run_lip_sync_task,
    get_lipsync_video_path,
)

router = APIRouter(dependencies=[Depends(require_consumer_reads_admin_writes)])
logger = logging.getLogger("omnivoice.api")


@router.post("/dub/lipsync/{job_id}")
async def dub_lipsync_generate(
    job_id: str,
    lang_code: str = Query(..., description="Language code for the dubbed track"),
    force_regenerate: bool = Query(False, description="Force regeneration even if cached"),
):
    """
    Start lip-sync generation for a dubbed track.
    
    Returns a task_id for progress tracking via SSE.
    """
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Dub job not found")
    
    # Validate language code exists in dubbed tracks
    if lang_code not in job.get("dubbed_tracks", {}):
        raise HTTPException(
            status_code=400,
            detail=f"No dubbed track found for language '{lang_code}'"
        )
    
    # Create background task
    task_id = f"lipsync_{uuid.uuid4().hex[:12]}"
    
    task_manager.create_task(task_id, {
        "type": "lipsync",
        "job_id": job_id,
        "lang_code": lang_code,
        "force_regenerate": force_regenerate,
    })
    
    # Start async task
    asyncio.create_task(run_lip_sync_task(job_id, lang_code, task_id, force_regenerate))
    
    return {"task_id": task_id, "status": "queued"}


@router.get("/dub/lipsync-status/{job_id}")
async def dub_lipsync_status(job_id: str):
    """
    Get lip-sync status for all languages in a job.
    """
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Dub job not found")
    
    status = get_lipsync_status(job_id)
    return {"job_id": job_id, "tracks": status}


@router.get("/dub/lipsync/{job_id}/{lang_code}/progress")
async def dub_lipsync_progress(
    job_id: str,
    lang_code: str,
):
    """
    Stream lip-sync generation progress via Server-Sent Events.
    
    Uses the generic task stream endpoint internally.
    """
    # Find the task for this lip-sync job
    # In real implementation, would track task_id in job state
    # For now, use the task stream with a known pattern
    task_pattern = f"lipsync_"
    
    # This would need a task lookup by job_id + lang_code
    # Simplified: just return current status
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Dub job not found")
    
    lipsync = job.get("lipsync", {}).get(lang_code, {})
    
    # Return current status as SSE event
    async def status_stream():
        yield f"data: {lipsync}\n\n"
    
    return StreamingResponse(
        status_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.delete("/dub/lipsync/{job_id}/{lang_code}")
async def dub_lipsync_clear(
    job_id: str,
    lang_code: str,
):
    """
    Clear lip-sync cache for a specific language.
    """
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Dub job not found")
    
    success = clear_lipsync_cache(job_id, lang_code)
    if not success:
        raise HTTPException(status_code=404, detail="Lip-sync not found for this language")
    
    return {"cleared": True, "job_id": job_id, "lang_code": lang_code}


@router.get("/dub/lipsync-video/{job_id}/{lang_code}")
async def dub_lipsync_video(
    job_id: str,
    lang_code: str,
):
    """
    Serve the lip-synced video file directly.
    
    Used for preview or direct download.
    """
    video_path = get_lipsync_video_path(job_id, lang_code)
    if not video_path:
        raise HTTPException(status_code=404, detail="Lip-synced video not found")
    
    path = Path(video_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Lip-synced video file missing")
    
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=f"lipsync_{job_id}_{lang_code}.mp4",
    )


# Internal endpoint for export integration

@router.get("/dub/lipsync-export/{job_id}/{lang_code}")
async def dub_lipsync_export_path(job_id: str, lang_code: str):
    """
    Get the lip-synced video path for export pipeline.
    
    Returns path if available, 404 if not generated.
    """
    video_path = get_lipsync_video_path(job_id, lang_code)
    if not video_path:
        raise HTTPException(status_code=404, detail="Lip-synced video not available")
    
    return {"video_path": video_path}