"""Windows CUDA DLL bootstrap for pip-installed NVIDIA CUDA 12 / cuDNN 9 packages.

Import and call `configure_cuda_dlls()` BEFORE importing `sherpa_onnx` so
`onnxruntime_providers_cuda.dll` can locate `cudart64_12.dll`, `cublas64_12.dll`,
`cudnn64_9.dll`, etc. from the project's `.venv` without needing a system CUDA toolkit.
"""

from __future__ import annotations

import os
import site
import sys
import threading
from pathlib import Path

_LOCK = threading.Lock()
_CONFIGURED = False
_CONFIGURED_DIRS: list[Path] = []
_DLL_HANDLES: list[object] = []

CUDA_EP_OPTIONS: dict[str, str] = {
    "arena_extend_strategy": "kSameAsRequested",
    "cudnn_conv_algo_search": "HEURISTIC",
}


def cuda_ort_providers() -> list[str | tuple[str, dict[str, str]]]:
    """Return tuned ONNX Runtime CUDA + CPU fallback providers list."""
    return [
        ("CUDAExecutionProvider", dict(CUDA_EP_OPTIONS)),
        "CPUExecutionProvider",
    ]


def make_cuda_shrink_run_options(ort_mod: object) -> object | None:
    """Return ORT RunOptions configured to shrink idle `gpu:0` CUDA BFC arena blocks post-warmup."""
    try:
        ro = ort_mod.RunOptions()  # type: ignore[attr-defined]
        ro.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
        return ro
    except Exception:
        return None


def configure_cuda_dlls() -> list[Path]:
    """Thread-safely register `.venv/.../nvidia/*/bin` DLL directories exactly once."""
    global _CONFIGURED
    if sys.platform != "win32":
        return []
    with _LOCK:
        if _CONFIGURED:
            return list(_CONFIGURED_DIRS)

        search_roots: list[Path] = []
        for p in site.getsitepackages():
            search_roots.append(Path(p))
        venv_sp = Path(sys.prefix) / "Lib" / "site-packages"
        if venv_sp not in search_roots:
            search_roots.append(venv_sp)

        seen: set[Path] = set()
        candidate_dirs: list[Path] = []
        for root in search_roots:
            nvidia_dir = root / "nvidia"
            if nvidia_dir.is_dir():
                for pkg_dir in sorted(nvidia_dir.iterdir()):
                    bin_dir = pkg_dir / "bin"
                    if bin_dir.is_dir():
                        candidate_dirs.append(bin_dir)
                    lib_dir = pkg_dir / "lib"
                    if lib_dir.is_dir():
                        candidate_dirs.append(lib_dir)
            sherpa_lib = root / "sherpa_onnx" / "lib"
            if sherpa_lib.is_dir():
                candidate_dirs.append(sherpa_lib)

        path_entries = os.environ.get("PATH", "").split(os.pathsep)
        for d in candidate_dirs:
            resolved = d.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            _DLL_HANDLES.append(os.add_dll_directory(str(resolved)))
            if str(resolved) not in path_entries:
                path_entries.insert(0, str(resolved))
            _CONFIGURED_DIRS.append(resolved)

        os.environ["PATH"] = os.pathsep.join(path_entries)
        _CONFIGURED = True
        return list(_CONFIGURED_DIRS)
