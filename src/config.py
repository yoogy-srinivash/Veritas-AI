"""Portable configuration loader, cache directory setup, and runtime hardware detector."""

from __future__ import annotations

import ctypes
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml


def get_project_root() -> Path:
    """Resolve the repository root relative to this module."""
    return Path(__file__).resolve().parent.parent


def configure_local_caches(cfg: dict[str, Any] | None = None) -> dict[str, str]:
    """Direct Hugging Face and PyTorch caches to project storage on D: (avoiding C:)."""
    root = get_project_root()
    resolved = cfg.get("resolved_paths", {}) if cfg else {}
    hf_cache = Path(resolved.get("hf_cache", root / "data" / "cache" / "hf"))
    torch_cache = Path(resolved.get("torch_cache", root / "data" / "cache" / "torch"))
    hf_cache.mkdir(parents=True, exist_ok=True)
    torch_cache.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["HF_HUB_CACHE"] = str(hf_cache / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(hf_cache / "datasets")
    os.environ["TRANSFORMERS_CACHE"] = str(hf_cache / "hub")
    os.environ["TORCH_HOME"] = str(torch_cache)
    return {"hf_cache": str(hf_cache), "torch_cache": str(torch_cache)}


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and resolve project-relative paths."""
    root = get_project_root()
    cfg_file = Path(config_path) if config_path else root / "configs" / "default.yaml"
    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    resolved_paths: dict[str, str] = {}
    for key, rel in cfg.get("paths", {}).items():
        p = Path(rel)
        if not p.is_absolute():
            p = root / p
        resolved_paths[key] = str(p)
    cfg["resolved_paths"] = resolved_paths
    cfg["project_root"] = str(root)
    return cfg


@dataclass(frozen=True)
class RuntimeEnvironment:
    """Snapshot of detected runtime environment and hardware capabilities."""

    os_platform: str
    python_version: str
    is_colab: bool
    cpu_count: int
    system_ram_gb: float | None
    torch_version: str
    cuda_available: bool
    device: str
    gpu_name: str | None
    gpu_vram_gb: float | None


def _get_system_ram_gb() -> float | None:
    try:
        if platform.system() == "Windows":
            mem_kb = ctypes.c_ulonglong()
            if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(mem_kb)):
                return round(mem_kb.value / (1024 * 1024), 2)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((pages * page_size) / (1024**3), 2)
    except Exception:
        return None
    return None


def detect_runtime_environment() -> RuntimeEnvironment:
    """Inspect OS, Python, RAM, PyTorch, and CUDA GPU availability."""
    cuda_ok = torch.cuda.is_available()
    gpu_name: str | None = None
    gpu_vram_gb: float | None = None
    if cuda_ok:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)

    is_colab = "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ
    return RuntimeEnvironment(
        os_platform=platform.platform(),
        python_version=platform.python_version(),
        is_colab=is_colab,
        cpu_count=os.cpu_count() or 1,
        system_ram_gb=_get_system_ram_gb(),
        torch_version=torch.__version__,
        cuda_available=cuda_ok,
        device="cuda" if cuda_ok else "cpu",
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
    )
