"""
MuseTalk Content-Addressable Cache

Caches lip-sync results keyed by video_hash + audio_hash + model_version.
Follows VoiceStudio's content-hash cache pattern from dub_pipeline.py.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from services.musetalk import MODEL_VERSION, DEFAULT_CACHE_DIR

logger = logging.getLogger("omnivoice.musetalk.cache")

MAX_CACHE_GB = 10.0  # Default maximum cache size in GB


@dataclass
class CacheMetadata:
    """Metadata for a cache entry."""
    created_at: float
    video_hash: str
    audio_hash: str
    model_version: str
    file_size: int
    frame_count: int
    audio_duration: float
    video_path: str  # Original video path for reference


def compute_content_hash(data: np.ndarray) -> str:
    """Compute SHA256 hash of numpy array content."""
    h = hashlib.sha256()
    h.update(data.tobytes())
    return h.hexdigest()


def compute_file_hash(path: Path) -> str:
    """Compute SHA256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def compose_cache_key(
    video_frames: np.ndarray,
    audio: np.ndarray,
    model_version: str | None = None,
) -> str:
    """
    Compose cache key from video and audio content hashes.
    
    Format: {video_hash[:16]}_{audio_hash[:16]}_v{model_version}
    """
    if model_version is None:
        model_version = MODEL_VERSION
    video_hash = compute_content_hash(video_frames)
    audio_hash = compute_content_hash(audio)
    return f"{video_hash[:16]}_{audio_hash[:16]}_v{model_version}"


class LipSyncCache:
    """
    Thread-safe content-addressable cache for lip-sync results.
    
    Key features:
    - Content-addressable: same inputs always produce same key
    - Model version awareness: version bump invalidates all entries
    - LRU eviction: respects MAX_CACHE_GB limit
    - Persistent: survives process restarts
    - Metadata: stores creation time, sizes, durations for debugging
    """
    
    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        max_cache_gb: float = 10.0,
    ):
        if cache_dir is None:
            from core.config import DATA_DIR
            cache_dir = Path(DATA_DIR) / DEFAULT_CACHE_DIR
        
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_cache_bytes = int(max_cache_gb * 1024 * 1024 * 1024)
        self._lock = threading.RLock()
        
        # In-memory index: key -> metadata
        self._index: dict[str, CacheMetadata] = {}
        self._load_index()
        
        logger.info("LipSyncCache initialized at %s (max %.1f GB)", 
                    self.cache_dir, max_cache_gb)
    
    def _load_index(self) -> None:
        """Load cache index from metadata files."""
        for meta_file in self.cache_dir.glob("*.meta.json"):
            try:
                with open(meta_file) as f:
                    data = json.load(f)
                key = meta_file.stem.replace(".meta", "")
                self._index[key] = CacheMetadata(**data)
            except Exception as e:
                logger.warning("Failed to load cache metadata %s: %s", meta_file, e)
    
    def _save_metadata(self, key: str, metadata: CacheMetadata) -> None:
        """Save metadata to disk."""
        meta_file = self.cache_dir / f"{key}.meta.json"
        with open(meta_file, "w") as f:
            json.dump(asdict(metadata), f)
    
    def _get_cache_path(self, key: str) -> Path:
        """Get path for cached result file."""
        return self.cache_dir / f"{key}.pt"
    
    def _current_cache_size(self) -> int:
        """Calculate current cache size in bytes."""
        total = 0
        for key in self._index:
            cache_file = self._get_cache_path(key)
            if cache_file.exists():
                total += cache_file.stat().st_size
        return total
    
    def _evict_lru(self, needed_bytes: int) -> None:
        """Evict least recently used entries to free space."""
        if not self._index:
            return
        
        # Sort by creation time (oldest first)
        sorted_keys = sorted(self._index.keys(), key=lambda k: self._index[k].created_at)
        
        freed = 0
        for key in sorted_keys:
            if freed >= needed_bytes:
                break
            
            cache_file = self._get_cache_path(key)
            meta_file = self.cache_dir / f"{key}.meta.json"
            
            try:
                if cache_file.exists():
                    freed += cache_file.stat().st_size
                    cache_file.unlink()
                if meta_file.exists():
                    meta_file.unlink()
                del self._index[key]
                logger.debug("Evicted cache entry: %s", key)
            except Exception as e:
                logger.warning("Failed to evict cache entry %s: %s", key, e)
        
        logger.info("Evicted %d entries, freed %.2f MB", 
                    len(sorted_keys) - len(self._index), freed / 1024 / 1024)
    
    def get(self, video_frames: np.ndarray, audio: np.ndarray) -> Optional[Any]:
        """
        Get cached result without computing.
        
        Returns cached result or None if not found.
        """
        key = compose_cache_key(video_frames, audio)
        
        with self._lock:
            if key not in self._index:
                return None
            
            cache_file = self._get_cache_path(key)
            if not cache_file.exists():
                # Orphaned metadata - clean up
                del self._index[key]
                meta_file = self.cache_dir / f"{key}.meta.json"
                meta_file.unlink(missing_ok=True)
                return None
            
            # Load and return cached result
            try:
                import torch
                result = torch.load(cache_file, map_location="cpu")
                logger.debug("Cache hit: %s", key)
                return result
            except Exception as e:
                logger.warning("Failed to load cache %s: %s", key, e)
                return None
    
    def put(self, video_frames: np.ndarray, audio: np.ndarray, result: Any, 
            video_path: str = "", audio_duration: float = 0.0) -> str:
        """
        Store result in cache.
        
        Returns the cache key.
        """
        key = compose_cache_key(video_frames, audio)
        cache_file = self._get_cache_path(key)
        
        with self._lock:
            # Save result
            import torch
            torch.save(result, cache_file)
            
            # Create metadata
            metadata = CacheMetadata(
                created_at=time.time(),
                video_hash=compute_content_hash(video_frames)[:16],
                audio_hash=compute_content_hash(audio)[:16],
                model_version=MODEL_VERSION,
                file_size=cache_file.stat().st_size,
                frame_count=len(video_frames) if hasattr(video_frames, '__len__') else 0,
                audio_duration=audio_duration,
                video_path=video_path,
            )
            
            self._save_metadata(key, metadata)
            self._index[key] = metadata
            
            # Check cache size and evict if needed
            current_size = self._current_cache_size()
            if current_size > self.max_cache_bytes:
                self._evict_lru(current_size - self.max_cache_bytes + 1024 * 1024)  # Free 1MB extra
            
            logger.debug("Cached result: %s (%.2f MB)", key, metadata.file_size / 1024 / 1024)
            return key
    
    def get_or_compute(
        self,
        video_frames: np.ndarray,
        audio: np.ndarray,
        compute_fn: Callable[[np.ndarray, np.ndarray], Any],
        video_path: str = "",
        audio_duration: float = 0.0,
    ) -> Any:
        """
        Get cached result or compute and cache it.
        
        This is the main entry point for the inference pipeline.
        Thread-safe: only one computation happens for concurrent requests.
        """
        key = compose_cache_key(video_frames, audio)
        
        with self._lock:
            # Try cache first (inside lock to prevent race condition)
            cached = self.get(video_frames, audio)
            if cached is not None:
                return cached
            
            # Cache miss - compute (still inside lock)
            logger.debug("Cache miss, computing...")
            result = compute_fn(video_frames, audio)
            
            # Store in cache
            self.put(video_frames, audio, result, video_path, audio_duration)
            
            return result
    
    def clear(self) -> None:
        """Clear all cache entries."""
        with self._lock:
            for key in list(self._index.keys()):
                cache_file = self._get_cache_path(key)
                meta_file = self.cache_dir / f"{key}.meta.json"
                cache_file.unlink(missing_ok=True)
                meta_file.unlink(missing_ok=True)
            self._index.clear()
            logger.info("Cache cleared")
    
    def remove(self, video_frames: np.ndarray, audio: np.ndarray) -> bool:
        """Remove specific cache entry."""
        key = compose_cache_key(video_frames, audio)
        
        with self._lock:
            if key not in self._index:
                return False
            
            cache_file = self._get_cache_path(key)
            meta_file = self.cache_dir / f"{key}.meta.json"
            cache_file.unlink(missing_ok=True)
            meta_file.unlink(missing_ok=True)
            del self._index[key]
            logger.debug("Removed cache entry: %s", key)
            return True
    
    def get_stats(self) -> dict:
        """Get cache statistics."""
        with self._lock:
            total_size = self._current_cache_size()
            return {
                "entries": len(self._index),
                "total_size_mb": total_size / 1024 / 1024,
                "max_size_mb": self.max_cache_bytes / 1024 / 1024,
                "usage_percent": (total_size / self.max_cache_bytes) * 100 if self.max_cache_bytes > 0 else 0,
            }
    
    def list_entries(self) -> list[dict]:
        """List all cache entries with metadata."""
        with self._lock:
            return [
                {
                    "key": key,
                    **asdict(meta),
                }
                for key, meta in self._index.items()
            ]


# Global cache instance (lazy initialization)
_global_cache: Optional[LipSyncCache] = None
_cache_lock = threading.Lock()


def get_global_cache(cache_dir: Optional[Path] = None, max_cache_gb: float = 10.0) -> LipSyncCache:
    """Get or create global cache instance."""
    global _global_cache
    with _cache_lock:
        if _global_cache is None:
            _global_cache = LipSyncCache(cache_dir, max_cache_gb)
        return _global_cache


def clear_global_cache() -> None:
    """Clear global cache."""
    global _global_cache
    with _cache_lock:
        if _global_cache is not None:
            _global_cache.clear()
            _global_cache = None