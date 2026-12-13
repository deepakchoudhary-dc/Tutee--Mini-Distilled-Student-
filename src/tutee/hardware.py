"""Detect the machine Tutee is running on and suggest a workable student size.

Nothing here imports torch. The profile must work before the ML stack exists, and
it must never turn a missing GPU into a crash: CPU-only is a supported, slow path.
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import paths


@dataclass(frozen=True)
class Gpu:
    name: str = ""
    vram_gb: float = 0.0
    driver: str = ""
    backend: str = "cpu"


@dataclass(frozen=True)
class Profile:
    os_name: str
    machine: str
    python: str
    cpu_count: int
    ram_gb: float
    disk_free_gb: float
    gpu: Gpu

    @property
    def has_cuda(self) -> bool:
        return self.gpu.backend == "cuda" and self.gpu.vram_gb > 0

    def summary(self) -> str:
        parts = [
            f"{platform.system()} {platform.release()}",
            f"{self.cpu_count} CPU threads",
            f"{self.ram_gb:.1f} GB RAM",
        ]
        if self.gpu.name:
            parts.append(f"{self.gpu.name} ({self.gpu.vram_gb:.1f} GB VRAM)")
        else:
            parts.append("CPU-only")
        return "; ".join(parts)


def _ram_gb() -> float:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("avail_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("avail_virtual", ctypes.c_ulonglong),
                ("avail_extended", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.total_phys / (1024**3)
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            return int(out) / (1024**3)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / (1024**2)
    except (OSError, ValueError):
        pass
    return 0.0


def _disk_free_gb() -> float:
    target = paths.home()
    while not target.exists() and target != target.parent:
        target = target.parent
    try:
        return shutil.disk_usage(target).free / (1024**3)
    except OSError:
        return 0.0


def _nvidia() -> Gpu:
    if not shutil.which("nvidia-smi"):
        return Gpu()
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return Gpu()
    line = next((item for item in result.stdout.splitlines() if item.strip()), "")
    if not line:
        return Gpu()
    parts = [part.strip() for part in line.split(",")]
    name = parts[0] if parts else "NVIDIA GPU"
    try:
        vram = float(parts[1]) / 1024 if len(parts) > 1 else 0.0
    except ValueError:
        vram = 0.0
    driver = parts[2] if len(parts) > 2 else ""
    return Gpu(name=name, vram_gb=round(vram, 1), driver=driver, backend="cuda")


def _torch_gpu() -> Gpu:
    try:
        import torch
    except ImportError:
        return Gpu()
    try:
        if not torch.cuda.is_available():
            return Gpu()
        props = torch.cuda.get_device_properties(0)
        return Gpu(
            name=torch.cuda.get_device_name(0),
            vram_gb=round(props.total_memory / (1024**3), 1),
            backend="cuda",
        )
    except Exception:
        return Gpu()


def _apple_mps() -> Gpu:
    if sys.platform != "darwin" or platform.machine() not in {"arm64", "aarch64"}:
        return Gpu()
    return Gpu(name="Apple Silicon (MPS)", vram_gb=0.0, backend="mps")


@lru_cache(maxsize=1)
def detect() -> Profile:
    gpu = _nvidia()
    if gpu.backend != "cuda":
        gpu = _torch_gpu()
    if gpu.backend != "cuda":
        gpu = _apple_mps()
    return Profile(
        os_name=platform.system(),
        machine=platform.machine(),
        python=platform.python_version(),
        cpu_count=os.cpu_count() or 1,
        ram_gb=round(_ram_gb(), 1),
        disk_free_gb=round(_disk_free_gb(), 1),
        gpu=gpu,
    )


def refresh() -> Profile:
    detect.cache_clear()
    return detect()


def _filetime_value(value: ctypes.Structure) -> int:
    return (value.dwHighDateTime << 32) | value.dwLowDateTime


def cpu_percent(interval: float = 0.4) -> float | None:
    if os.name == "nt":
        class FileTime(ctypes.Structure):
            _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]

        def snapshot() -> tuple[int, int]:
            idle, kernel, user = FileTime(), FileTime(), FileTime()
            ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
            )
            return _filetime_value(idle), _filetime_value(kernel) + _filetime_value(user)

        first_idle, first_total = snapshot()
        time.sleep(interval)
        second_idle, second_total = snapshot()
        total = max(1, second_total - first_total)
        idle = max(0, second_idle - first_idle)
        return round(100 * (total - idle) / total, 1)
    if hasattr(os, "getloadavg"):
        try:
            load = os.getloadavg()[0]
            return round(min(100.0, 100.0 * load / max(1, os.cpu_count() or 1)), 1)
        except OSError:
            return None
    return None


def gpu_percent() -> float | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        value = result.stdout.strip().splitlines()[0].strip()
        return float(value)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def user_idle_seconds() -> float | None:
    if os.name != "nt":
        return None
    try:
        class LastInput(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

        info = LastInput()
        info.cbSize = ctypes.sizeof(info)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
            return None
        elapsed = (ctypes.windll.kernel32.GetTickCount() - info.dwTime) & 0xFFFFFFFF
        return elapsed / 1000
    except (AttributeError, OSError):
        return None


def gpu_name() -> str:
    profile = detect()
    if profile.gpu.name:
        return profile.gpu.name
    return "CPU"


def parse_nvidia_smi(text: str) -> Gpu:
    """Small parser kept separate for tests."""
    line = next((item for item in text.splitlines() if item.strip()), "")
    if not line:
        return Gpu()
    parts = [part.strip() for part in line.split(",")]
    match = re.search(r"([\d.]+)", parts[1]) if len(parts) > 1 else None
    return Gpu(
        name=parts[0],
        vram_gb=round(float(match.group(1)) / 1024, 1) if match else 0.0,
        driver=parts[2] if len(parts) > 2 else "",
        backend="cuda",
    )
