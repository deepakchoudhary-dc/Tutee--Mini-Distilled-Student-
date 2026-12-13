"""Student model catalog and hardware-aware selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import hardware

if TYPE_CHECKING:
    from .settings import Config


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    params: str
    download_gb: float
    vram_gb: float
    note: str


@dataclass(frozen=True)
class Resolved:
    spec: ModelSpec
    quant: str
    dtype: str
    max_seq: int
    batch: int
    rank: int
    reason: str

    @property
    def repo(self) -> str:
        return self.spec.repo

    @property
    def key(self) -> str:
        return self.spec.key


CATALOG: dict[str, ModelSpec] = {
    "coder-0.5b": ModelSpec(
        key="coder-0.5b",
        repo="Qwen/Qwen2.5-Coder-0.5B-Instruct",
        params="0.5B",
        download_gb=1.0,
        vram_gb=3.0,
        note="smallest; CPU fallback and 4 GB cards",
    ),
    "coder-1.5b": ModelSpec(
        key="coder-1.5b",
        repo="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        params="1.5B",
        download_gb=3.1,
        vram_gb=4.5,
        note="better quality; needs roughly 6 GB for comfort",
    ),
    "coder-3b": ModelSpec(
        key="coder-3b",
        repo="Qwen/Qwen2.5-Coder-3B-Instruct",
        params="3B",
        download_gb=6.2,
        vram_gb=7.5,
        note="good balance on 8 GB cards",
    ),
    "coder-7b": ModelSpec(
        key="coder-7b",
        repo="Qwen/Qwen2.5-Coder-7B-Instruct",
        params="7B",
        download_gb=15.2,
        vram_gb=12.0,
        note="needs roughly 12 GB for 4-bit QLoRA",
    ),
    "coder-14b": ModelSpec(
        key="coder-14b",
        repo="Qwen/Qwen2.5-Coder-14B-Instruct",
        params="14B",
        download_gb=30.0,
        vram_gb=20.0,
        note="needs roughly 20 GB for 4-bit QLoRA",
    ),
    "coder-32b": ModelSpec(
        key="coder-32b",
        repo="Qwen/Qwen2.5-Coder-32B-Instruct",
        params="32B",
        download_gb=65.0,
        vram_gb=28.0,
        note="requires a large GPU; not a laptop choice",
    ),
}


def get(key: str) -> ModelSpec:
    try:
        return CATALOG[key]
    except KeyError as exc:
        known = ", ".join(CATALOG)
        raise ValueError(f"unknown model '{key}'; choose auto or one of: {known}") from exc


def _largest_fitting(vram_gb: float, disk_gb: float) -> ModelSpec:
    candidates = [
        spec
        for spec in CATALOG.values()
        if spec.vram_gb <= vram_gb and (disk_gb <= 0 or spec.download_gb + 2 <= disk_gb)
    ]
    return max(candidates, key=lambda spec: spec.vram_gb) if candidates else CATALOG["coder-0.5b"]


def recommend(profile: hardware.Profile | None = None) -> Resolved:
    profile = profile or hardware.detect()
    if not profile.has_cuda:
        max_seq = 512 if profile.ram_gb >= 8 else 256
        return Resolved(
            spec=CATALOG["coder-0.5b"],
            quant="none",
            dtype="float32",
            max_seq=max_seq,
            batch=1,
            rank=8,
            reason="no CUDA GPU; the 0.5B model on CPU is slow but runnable",
        )
    spec = _largest_fitting(profile.gpu.vram_gb, profile.disk_free_gb)
    if profile.gpu.vram_gb < 5:
        max_seq, rank = 768, 8
    elif profile.gpu.vram_gb < 10:
        max_seq, rank = 1024, 16
    else:
        max_seq, rank = 2048, 32
    return Resolved(
        spec=spec,
        quant="nf4",
        dtype="float16",
        max_seq=max_seq,
        batch=1,
        rank=rank,
        reason=(
            f"{profile.gpu.vram_gb:.1f} GB VRAM and "
            f"{profile.disk_free_gb:.0f} GB free disk fit {spec.params}"
        ),
    )


def effective(cfg: Config) -> Resolved:
    """Resolve auto mode, a catalog key, or a custom Hugging Face repo."""
    if cfg.model.base.strip():
        spec = ModelSpec(
            key="custom",
            repo=cfg.model.base.strip(),
            params="custom",
            download_gb=0.0,
            vram_gb=0.0,
            note="user-supplied Hugging Face repo or local path",
        )
        if not hardware.detect().has_cuda:
            return Resolved(
                spec=spec,
                quant="none",
                dtype="float32",
                max_seq=min(cfg.model.max_seq, 512),
                batch=1,
                rank=min(cfg.fit.rank, 8),
                reason="custom base model on CPU",
            )
        return Resolved(
            spec=spec,
            quant=cfg.model.quant,
            dtype=cfg.model.dtype,
            max_seq=cfg.model.max_seq,
            batch=cfg.fit.batch,
            rank=cfg.fit.rank,
            reason="custom base model",
        )
    if cfg.model.key == "auto":
        return recommend()
    spec = get(cfg.model.key)
    return Resolved(
        spec=spec,
        quant=cfg.model.quant,
        dtype=cfg.model.dtype,
        max_seq=cfg.model.max_seq,
        batch=cfg.fit.batch,
        rank=cfg.fit.rank,
        reason=f"explicit model {spec.key}",
    )


def teacher_repo(cfg: Config) -> str:
    if cfg.teacher.repo.strip():
        return cfg.teacher.repo.strip()
    if cfg.teacher.key.strip():
        if cfg.teacher.key == "auto":
            return recommend().repo
        return get(cfg.teacher.key).repo
    return ""


def repo_for(key: str, override: str = "") -> str:
    if override.strip():
        return override.strip()
    if key == "auto":
        return recommend().repo
    return get(key).repo
