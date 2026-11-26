"""Compute environment rendering for hyperprior prompts.

Assembles a compact text block describing available hardware resources so that
LLM-based hyperprior advisors can ground failure-mode reasoning (OOM, TIMEOUT)
in actual system capabilities rather than guessing.
"""

from __future__ import annotations

import multiprocessing
import os
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ComputeEnvironment:
    """Snapshot of the compute resources visible to pipeline evaluation."""

    system_ram_bytes: int | None = None
    per_pipeline_memory_limit_bytes: int | None = None
    gpu_count: int = 0
    gpu_vram_bytes: int | None = None
    evaluation_timeout_s: float | None = None
    cpu_cores: int | None = None


def detect_compute_environment(
    *,
    evaluation_timeout_s: float | None = None,
    per_pipeline_memory_limit_bytes: int | None = None,
) -> ComputeEnvironment:
    """Build a ComputeEnvironment from system introspection and caller-supplied limits."""
    return ComputeEnvironment(
        system_ram_bytes=_detect_system_ram_bytes(),
        per_pipeline_memory_limit_bytes=per_pipeline_memory_limit_bytes,
        gpu_count=_detect_gpu_count(),
        gpu_vram_bytes=_detect_gpu_vram_bytes(),
        evaluation_timeout_s=evaluation_timeout_s,
        cpu_cores=_detect_cpu_cores(),
    )


def render_compute_environment_text(env: ComputeEnvironment) -> str:
    """Render a compact plain-text block for prompt injection."""
    lines: list[str] = []

    ram_part = (
        _format_bytes(env.system_ram_bytes) if env.system_ram_bytes else "unknown"
    )
    if env.per_pipeline_memory_limit_bytes is not None:
        ram_part += f" (per-pipeline limit: {_format_bytes(env.per_pipeline_memory_limit_bytes)})"
    lines.append(f"- System RAM: {ram_part}")

    if env.gpu_count > 0 and env.gpu_vram_bytes is not None:
        lines.append(
            f"- GPUs: {env.gpu_count}x {_format_bytes(env.gpu_vram_bytes)} VRAM"
        )
    elif env.gpu_count > 0:
        lines.append(f"- GPUs: {env.gpu_count}x (VRAM unknown)")
    else:
        lines.append("- GPUs: none")

    if env.evaluation_timeout_s is not None:
        lines.append(f"- Evaluation timeout: {env.evaluation_timeout_s:.0f}s")
    else:
        lines.append("- Evaluation timeout: not set")

    cores = env.cpu_cores if env.cpu_cores is not None else "unknown"
    lines.append(f"- CPU cores: {cores}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# System introspection helpers
# ---------------------------------------------------------------------------


def _detect_system_ram_bytes() -> int | None:
    """Return total physical RAM in bytes, or None if undetectable."""
    try:
        # Linux: /proc/meminfo is authoritative.
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    # MemTotal:       32768000 kB
                    parts = line.split()
                    return int(parts[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    # Fallback: os.sysconf (POSIX).
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return pages * page_size
    except (ValueError, OSError, AttributeError):
        pass
    return None


def _detect_cpu_cores() -> int | None:
    """Return the number of available CPU cores."""
    try:
        count = len(os.sched_getaffinity(0))
        if count > 0:
            return count
    except (AttributeError, OSError):
        pass
    try:
        count = multiprocessing.cpu_count()
        if count is not None and count > 0:
            return count
    except (NotImplementedError, OSError):
        pass
    return None


def _detect_gpu_count() -> int:
    """Return the number of visible CUDA GPUs, or 0."""
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible is not None:
        if cuda_visible.strip() == "" or cuda_visible.strip() == "-1":
            return 0
        return len([d for d in cuda_visible.split(",") if d.strip()])
    # Try nvidia-smi query without importing heavy GPU libraries.
    try:
        import subprocess

        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=count", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            lines = [
                line.strip()
                for line in result.stdout.strip().splitlines()
                if line.strip()
            ]
            return len(lines)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass
    return 0


def _detect_gpu_vram_bytes() -> int | None:
    """Return VRAM of the first visible GPU in bytes, or None."""
    try:
        import subprocess

        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            first_line = result.stdout.strip().splitlines()[0].strip()
            # nvidia-smi reports in MiB.
            return int(first_line) * 1024 * 1024
    except (
        FileNotFoundError,
        subprocess.TimeoutExpired,
        OSError,
        ValueError,
        IndexError,
    ):
        pass
    return None


def _format_bytes(n: int) -> str:
    """Format a byte count as a human-readable string (e.g. '16 GB')."""
    if n >= 1024**3:
        value = n / (1024**3)
        if value == int(value):
            return f"{int(value)} GB"
        return f"{value:.1f} GB"
    if n >= 1024**2:
        value = n / (1024**2)
        if value == int(value):
            return f"{int(value)} MB"
        return f"{value:.0f} MB"
    return f"{n} B"
