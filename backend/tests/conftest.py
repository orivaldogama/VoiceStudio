"""Shared setup for backend/tests — import path + hermetic data dir.

Historically every module in this directory stubbed
``sys.modules["core.config"]`` with a bare 3-4 attribute ``ModuleType``
pointing at its own ``mkdtemp``. That stub leaked **process-wide at
collection time**: pytest imports test modules while collecting, so in any
mixed invocation (``pytest tests/... backend/tests/...``) every *later* lazy
import of ``core.config`` resolved the stub instead of the real module —
``tests/test_router_smoke.py``'s ``from main import app`` died with
ImportError (missing config attrs), and
``monkeypatch.setattr("core.config.X", ...)`` died with AttributeError
(``core`` never gets a ``config`` attribute when the name is satisfied
straight from ``sys.modules``). That was the root cause of the
order-pollution combos around test_longform_e2e (8 AttributeErrors) and
test_router_smoke (24 fixture ImportErrors).

The real ``core.config`` derives every path from ``OMNIVOICE_DATA_DIR`` at
import time, so pointing that env var at a throwaway dir *before* any test
module imports it gives the same hermeticity (issue #878: never touch the
developer's real app state) with zero ``sys.modules`` surgery. This mirrors
``tests/conftest.py``; in a mixed run whichever conftest loads first wins
(``setdefault`` semantics) and both point at a throwaway tmpdir.

Do NOT reintroduce module-level ``sys.modules`` stubs in this directory —
import the real module and rely on this conftest instead.
"""
import importlib.abc
import importlib.machinery
import os
import sys
import tempfile

# Backend runs with `--app-dir backend`, so tests must do the same.
_BACKEND = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

if not os.environ.get("OMNIVOICE_DATA_DIR"):
    os.environ["OMNIVOICE_DATA_DIR"] = tempfile.mkdtemp(prefix="omnivoice-test-data-")
if not os.environ.get("OMNIVOICE_ENV_FILE"):
    os.environ["OMNIVOICE_ENV_FILE"] = os.path.join(
        os.environ["OMNIVOICE_DATA_DIR"], "user-env"
    )
# TestClient's "http://testserver" host must pass the DNS-rebinding guard
# (core.browser_guard); mirrors tests/conftest.py.
os.environ.setdefault("OMNIVOICE_ALLOWED_HOSTS", "testserver")
# TTS checkpoint sentinel — mirrors tests/conftest.py (both assign the same
# value, so load order doesn't matter). Unconditional on purpose (#1175
# review): an ambient OMNIVOICE_MODEL from the dev's shell (set for running
# the real app) must not leak in — a `setdefault` preserved it, letting
# app-startup tests resolve a real checkpoint and `preload_model()` kick off
# a multi-GB background download on a networked machine. Tests that need a
# different value monkeypatch it explicitly.
os.environ["OMNIVOICE_MODEL"] = "test"

# These two mirror tests/conftest.py (issue #1175 follow-up): a backend test that
# boots the app lifespan can leave the deferred preload task pending, and 35s
# later it loads real models under whichever test is running; and the physical-GPU
# inventory reads the developer's registry/sysfs, so a routing test would resolve
# differently on their machine than on a runner. Unconditional, like the root
# suite: a stray shell export must not re-enable either.
os.environ["OMNIVOICE_PRELOAD_WATERMARK"] = "0"
os.environ["OMNIVOICE_DISABLE_GPU_INVENTORY"] = "1"


import functools
import shutil

import pytest


@functools.lru_cache(maxsize=1)
def supports_symlinks() -> bool:
    """True when this process may create symlinks. On Windows,
    ``os.symlink`` raises OSError without Developer Mode or admin rights, so
    symlink-dependent assertions must be skipped there rather than fail."""
    probe_dir = tempfile.mkdtemp(prefix="omnivoice-symlink-probe-")
    try:
        target = os.path.join(probe_dir, "target")
        with open(target, "w", encoding="utf-8"):
            pass
        try:
            os.symlink(target, os.path.join(probe_dir, "link"))
        except (OSError, NotImplementedError):
            return False
        return True
    finally:
        shutil.rmtree(probe_dir, ignore_errors=True)


_LICENCE_STUB: dict = {"active": False, "stubbed": []}


class _LicenceDefaultFinder(importlib.abc.MetaPathFinder):
    """Stub ``ensure_accepted`` on every copy of services.model_acceptance.

    Tests here re-import backend modules mid-test (``_reimported_backend_modules``),
    so the copy the app uses can be created after the fixture below ran. Mirrors
    tests/conftest.py, where the enforcement tests live.
    """

    def find_spec(self, name, path=None, target=None):
        if name != "services.model_acceptance":
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        loader, run = spec.loader, spec.loader.exec_module

        def exec_module(module):
            run(module)
            if _LICENCE_STUB["active"]:
                _stub_licence_module(module)

        loader.exec_module = exec_module
        return spec


def _stub_licence_module(module) -> None:
    _LICENCE_STUB["stubbed"].append((module, module.ensure_accepted))
    module.ensure_accepted = lambda repo_ids: None


sys.meta_path.insert(0, _LicenceDefaultFinder())


@pytest.fixture(autouse=True)
def _model_licences_accepted_by_default():
    """Gated model licences read as accepted; mirrors tests/conftest.py, where
    the enforcement tests live and opt back in with ``model_licence_gate``."""
    _LICENCE_STUB["active"] = True
    from services import model_acceptance as _ma

    if all(m is not _ma for m, _ in _LICENCE_STUB["stubbed"]):
        _stub_licence_module(_ma)
    try:
        yield
    finally:
        _LICENCE_STUB["active"] = False
        for module, original in reversed(_LICENCE_STUB["stubbed"]):
            module.ensure_accepted = original
        _LICENCE_STUB["stubbed"].clear()


@pytest.fixture(scope="session")
def symlinks_supported() -> bool:
    """Bool fixture over :func:`supports_symlinks` for guarding the
    symlink-only assertions of a test while its other assertions still run."""
    return supports_symlinks()


@pytest.fixture
def asr_model_installed(monkeypatch, request):
    """Neutralize the no-ASR-installed preflight (asr_model_missing_error →
    None) for tests that exercise ASR-consumer *mechanics* (batch/dub/
    dictation) and assume ASR weights are present — the hermetic test env has
    no HF model cache, so the consumers would otherwise answer the typed
    ``asr_model_missing`` 409 before the code under test even runs. The
    preflight has its own suite (tests/test_asr_model_missing.py). Opt in per
    module with ``pytestmark = pytest.mark.usefixtures("asr_model_installed")``.

    Patches BOTH the freshly imported module and any module-typed alias the
    test module itself holds (``import services.asr_backend as ab``): in a
    full-suite run an earlier test can purge ``services.*`` from sys.modules,
    leaving the alias pointing at a STALE pre-purge module object whose
    globals a single sys.modules-based setattr would miss.
    (Mirror of the fixture in tests/conftest.py — conftests don't cross the
    tests/ ↔ backend/tests/ directory boundary.)"""
    import types

    from services import asr_backend

    targets = {id(asr_backend): asr_backend}
    test_module = getattr(request, "module", None)
    if test_module is not None:
        for val in vars(test_module).values():
            if (isinstance(val, types.ModuleType)
                    and getattr(val, "__name__", "") == "services.asr_backend"):
                targets[id(val)] = val
    for mod in targets.values():
        monkeypatch.setattr(mod, "asr_model_missing_error", lambda **_kw: None)


@pytest.fixture(autouse=True)
def _clear_asr_installed_memo(request):
    """The ASR preflight memoizes installed-POSITIVE repos process-wide
    (services.asr_backend._INSTALLED_REPO_MEMO). Tests stub ``is_cached`` both
    ways, so a memoized positive must never leak between tests. Clears the
    canonical module AND any module-typed alias the test module holds — the
    same stale-alias class ``asr_model_installed`` above handles. Touches the
    memo only when the module is already imported. (Mirror of the guard in
    tests/conftest.py.)"""
    def _clear_all():
        import types
        mod = sys.modules.get("services.asr_backend")
        targets = {} if mod is None else {id(mod): mod}
        test_module = getattr(request, "module", None)
        if test_module is not None:
            for val in vars(test_module).values():
                if (isinstance(val, types.ModuleType)
                        and getattr(val, "__name__", "") == "services.asr_backend"):
                    targets[id(val)] = val
        for m in targets.values():
            getattr(m, "_INSTALLED_REPO_MEMO", set()).clear()

    _clear_all()
    yield
    _clear_all()


# The shutdown-state reset (#1269) lives in the repository-root conftest.py so
# that tests/ gets it as well: CI runs that whole directory in one process.


# ======================================================================
# MuseTalk Lip-Sync Test Fixtures
# ======================================================================
import hashlib
import numpy as np
import torch
from unittest.mock import MagicMock


class MockMuseTalkModel:
    """Deterministic mock for MuseTalk model."""
    
    def __init__(self, *, fail_on_call: int | None = None, oom_on_call: int | None = None):
        self.call_count = 0
        self.fail_on_call = fail_on_call
        self.oom_on_call = oom_on_call
        self.received_batches = []
        self.device = torch.device("cpu")
        self.training = False  # Default to eval mode

    def to(self, device):
        self.device = torch.device(device)
        return self

    def eval(self):
        self.training = False
        return self

    def train(self, mode=True):
        self.training = mode
        return self

    def __call__(self, audio_batch, frame_batch):
        self.call_count += 1
        self.received_batches.append((len(audio_batch), audio_batch.shape))
        
        if self.oom_on_call and self.call_count == self.oom_on_call:
            raise torch.cuda.OutOfMemoryError("Mock OOM")
        if self.fail_on_call and self.call_count == self.fail_on_call:
            raise RuntimeError("Mock inference failure")
        
        # Return deterministic fake output: [batch, 3, 256, 256]
        batch_size = len(audio_batch) if hasattr(audio_batch, '__len__') else 1
        return torch.randn(batch_size, 3, 256, 256, dtype=torch.float32)

    def parameters(self):
        return []

    def named_parameters(self):
        return []


@pytest.fixture
def mock_musetalk_model(monkeypatch):
    """Mock MuseTalk model loader to return a deterministic mock."""
    mock = MockMuseTalkModel()
    monkeypatch.setattr("services.musetalk.model_loading.load_model", lambda *a, **kw: mock)
    monkeypatch.setattr("services.musetalk.inference.load_model", lambda *a, **kw: mock)
    return mock


@pytest.fixture
def mock_hf_hub(monkeypatch, tmp_path):
    """Redirect HF downloads to local fixtures."""
    fixtures = tmp_path / "hf_fixtures"
    fixtures.mkdir()
    
    # Create fake model files with known hashes for all MuseTalk models
    # Use the actual filenames from MODEL_FILES
    model_content = b"fake_model_weights_for_testing"
    config_content = '{"version": "1.0", "architecture": "musetalk"}'
    
    model_files = {
        "musetalk": "musetalk.pth",
        "vae": "vae.pth",
        "dwpose": "dwpose.pth",
        "face_parse": "face-parse-bisenet.pth",
    }
    
    for model_name, filename in model_files.items():
        (fixtures / filename).write_bytes(model_content + model_name.encode())
    (fixtures / "config.json").write_text(config_content)
    
    def fake_download(repo_id, filename, **kwargs):
        return str(fixtures / filename)
    
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kwargs: str(fixtures))
    return fixtures


@pytest.fixture(params=["cuda", "mps", "cpu"])
def mock_torch_device(request, monkeypatch):
    """Parameterized fixture for CUDA/MPS/CPU device mocking."""
    device = request.param
    if device == "cuda":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    elif device == "mps":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    else:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    
    # Clear model singleton before each test to avoid device caching issues
    import services.musetalk.model_loading as ml
    ml._model_instance = None
    ml._model_device = None
    ml._model_precision = None
    
    return device


@pytest.fixture
def temp_cache_dir(tmp_path):
    """Isolated cache directory per test."""
    cache_dir = tmp_path / "musetalk_cache"
    cache_dir.mkdir()
    return cache_dir


@pytest.fixture
def synthetic_video_frames():
    """Generate synthetic video frames for testing."""
    # Create frames with a known face pattern (simple ellipse in center)
    frames = []
    for i in range(10):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Draw a simple face-like pattern
        cv2 = pytest.importorskip("cv2")
        cv2.ellipse(frame, (320, 240), (80, 100), 0, 0, 360, (200, 180, 160), -1)
        # Eyes
        cv2.circle(frame, (290, 210), 10, (50, 50, 50), -1)
        cv2.circle(frame, (350, 210), 10, (50, 50, 50), -1)
        # Mouth
        cv2.ellipse(frame, (320, 280), (30, 15), 0, 0, 180, (100, 50, 50), -1)
        frames.append(frame)
    return np.array(frames)


@pytest.fixture
def synthetic_audio():
    """Generate synthetic audio for testing."""
    import numpy as np
    # 2 seconds of 440Hz sine wave at 16kHz
    sample_rate = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    return audio, sample_rate


@pytest.fixture
def stereo_audio():
    """Generate stereo audio for testing."""
    import numpy as np
    sample_rate = 44100
    duration = 1.0
    t = np.linspace(0, duration, int(sample_rate * duration))
    left = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    right = 0.3 * np.sin(2 * np.pi * 880 * t).astype(np.float32)
    stereo = np.stack([left, right], axis=1)
    return stereo, sample_rate


@pytest.fixture(autouse=True)
def _no_leaked_tts_placement():
    """Fail a test that leaves a reference-ASR hold, exclusive placement or a
    TTS load/unload registered. Any of those makes every later TTS load in the
    session wait for a release that never comes (a leaked hold once stalled
    the Windows suite until its timeout). Resets the state so the next test
    starts clean. Runs after monkeypatch's undo, so it sees only real leaks.
    Touches model_manager only when a test already imported it."""
    yield
    mm = sys.modules.get("services.model_manager")
    if mm is None or not hasattr(mm, "_placement_cond"):
        return
    names = ("_unified_asr_holds", "_tts_loads_in_flight", "_tts_unloads_in_flight")
    with mm._placement_cond:
        leaked = {n: getattr(mm, n) for n in names if getattr(mm, n, 0)}
        if getattr(mm, "_placement_exclusive", False):
            leaked["_placement_exclusive"] = True
        for n in names:
            if hasattr(mm, n):
                setattr(mm, n, 0)
        if hasattr(mm, "_placement_exclusive"):
            mm._placement_exclusive = False
        mm._placement_cond.notify_all()
    assert not leaked, f"test left TTS placement state behind: {leaked}"
