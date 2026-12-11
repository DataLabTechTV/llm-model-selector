"""Hardware detection module.

Detects CPU, GPU, RAM, and VRAM to inform model recommendations.
"""

import platform
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class HardwareProfile:
    """Collected hardware information."""

    # CPU
    cpu_model: str = "Unknown"
    cpu_cores: int = 0
    cpu_threads: int = 0
    cpu_arch: str = "unknown"

    # GPU
    gpu_model: str = "None"
    gpu_vram_mb: int = 0
    gpu_count: int = 0
    gpu_vendor: str = "None"
    gpu_compute_capability: str = "N/A"

    # RAM
    total_ram_mb: int = 0
    available_ram_mb: int = 0

    # OS
    os_name: str = "Unknown"
    os_version: str = ""

    # Derived
    recommended_max_params_b: float = 0.0
    recommended_max_context_len: int = 4096
    flags: list = field(default_factory=list)

    def summary(self) -> str:
        """Return a human-readable summary."""
        lines = [
            f"CPU:    {self.cpu_model} ({self.cpu_cores}C/{self.cpu_threads}T)",
            f"GPU:    {self.gpu_model} ({self.gpu_vram_mb} MB VRAM)"
            if self.gpu_count > 0
            else "GPU:    None",
            f"RAM:    {self.total_ram_mb:,} MB total, {self.available_ram_mb:,} MB available",
            f"OS:     {self.os_name} {self.os_version}",
            f"Rec:    ≤{self.recommended_max_params_b:.1f}B params, context ≤{self.recommended_max_context_len}",
        ]
        if self.flags:
            lines.append(f"Flags:  {', '.join(self.flags)}")
        return "\n".join(lines)


def _safe_int(val: str, default: int = 0) -> int:
    """Parse int from string, returning default on failure."""
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


def _get_cpu_info() -> tuple[str, int, int, str]:
    """Return (model, cores, threads, arch)."""
    cpu_model = "Unknown"
    cores = 0
    threads = 0
    arch = platform.machine()

    if sys.platform == "darwin":
        try:
            cpu_model = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
            ).decode().strip()
            cores = _safe_int(subprocess.check_output(
                ["sysctl", "-n", "hw.physicalcore"],
                stderr=subprocess.DEVNULL,
            ).decode().strip())
            threads = _safe_int(subprocess.check_output(
                ["sysctl", "-n", "hw.logicalcpu"],
                stderr=subprocess.DEVNULL,
            ).decode().strip())
        except Exception:
            pass
    elif sys.platform == "linux":
        try:
            with open("/proc/cpuinfo", "r") as f:
                cpuinfo = f.read()
            for line in cpuinfo.splitlines():
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
            cores = _safe_int(subprocess.check_output(
                ["nproc", "--all"],
                stderr=subprocess.DEVNULL,
            ).decode().strip())
            threads = cores  # fallback
            # Try to get actual thread count
            try:
                threads = _safe_int(subprocess.check_output(
                    ["nproc"],
                    stderr=subprocess.DEVNULL,
                ).decode().strip())
            except Exception:
                pass
        except Exception:
            pass
    else:
        cpu_model = platform.processor() or "Unknown"
        threads = _safe_int(platform.cpu_count())
        cores = threads

    return cpu_model, cores, threads, arch


def _get_gpu_info() -> tuple[str, int, int, str, str]:
    """Return (model, vram_mb, count, vendor, compute_cap)."""
    gpu_model = "None"
    vram_mb = 0
    count = 0
    vendor = "None"
    compute_cap = "N/A"

    if sys.platform == "linux":
        # Try nvidia-smi
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                lines = result.stdout.strip().splitlines()
                count = len(lines)
                vendor = "NVIDIA"
                gpu_model = lines[0].split(",")[0].strip()
                vram_mb = _safe_int(lines[0].split(",")[1].strip())
                # Get compute capability
                try:
                    cap = subprocess.run(
                        ["nvidia-smi", "--query-gpu=compute.cap",
                         "--format=csv,noheader"],
                        capture_output=True, text=True, timeout=5,
                    )
                    if cap.returncode == 0:
                        compute_cap = cap.stdout.strip().split("\n")[0].strip()
                except Exception:
                    pass
        except FileNotFoundError:
            pass
        except Exception:
            pass

        # Try ROCm for AMD
        if count == 0:
            try:
                result = subprocess.run(
                    ["rocm-smi", "--showmeminfo", "vram"],
                    capture_output=True, text=True, timeout=5,
                )
                if result.returncode == 0:
                    vendor = "AMD"
                    gpu_model = "AMD GPU (ROCm)"
                    for line in result.stdout.splitlines():
                        if "Total" in line:
                            val = "".join(c for c in line if c.isdigit())
                            vram_mb = _safe_int(val)
                            count = 1
                            break
            except Exception:
                pass

    elif sys.platform == "darwin":
        # macOS Metal GPUs
        try:
            result = subprocess.run(
                ["system_profiler", "SPDisplaysDataType"],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0:
                vendor = "Apple"
                gpu_model = "Apple Silicon GPU"
                # M-series chips have unified memory, VRAM = RAM
                gpu_model = result.stdout.split("\n")[0].strip() if result.stdout.strip() else "Apple Silicon GPU"
                vram_mb = 0  # Unified memory, handled in RAM section
        except Exception:
            pass

    return gpu_model, vram_mb, count, vendor, compute_cap


def _get_ram_info() -> tuple[int, int]:
    """Return (total_mb, available_mb)."""
    import psutil
    mem = psutil.virtual_memory()
    return mem.total // (1024 * 1024), mem.available // (1024 * 1024)


def detect_hardware() -> HardwareProfile:
    """Detect all hardware and return a populated HardwareProfile."""
    profile = HardwareProfile()

    # CPU
    profile.cpu_model, profile.cpu_cores, profile.cpu_threads, profile.cpu_arch = _get_cpu_info()

    # GPU
    profile.gpu_model, profile.gpu_vram_mb, profile.gpu_count, profile.gpu_vendor, profile.gpu_compute_capability = _get_gpu_info()

    # RAM
    profile.total_ram_mb, profile.available_ram_mb = _get_ram_info()

    # OS
    profile.os_name = platform.system()
    profile.os_version = platform.release()

    # Compute recommendations
    _compute_recommendations(profile)

    return profile


def _compute_recommendations(profile: HardwareProfile):
    """Set recommended_max_params_b and flags based on hardware."""
    total_mem_mb = profile.total_ram_mb + profile.gpu_vram_mb
    available_mem_mb = profile.available_ram_mb + profile.gpu_vram_mb

    # Estimate params that can fit (rough: 2 bytes per param for FP16)
    # Add 50% headroom for KV cache, activations, etc.
    max_params_bytes = available_mem_mb * 1024 * 1024 * 0.6  # 60% of available
    max_params_b = max_params_bytes / (2 * 1024**3)  # Convert to billions, FP16

    profile.recommended_max_params_b = max(max_params_b, 0.5)  # At least 0.5B

    # Context length based on VRAM
    if profile.gpu_vram_mb > 24000:
        profile.recommended_max_context_len = 8192
    elif profile.gpu_vram_mb > 8000:
        profile.recommended_max_context_len = 4096
    else:
        profile.recommended_max_context_len = 2048

    # Flags
    if profile.gpu_count > 0:
        profile.flags.append("GPU available")
    if profile.gpu_vram_mb >= 24000:
        profile.flags.append("High VRAM (≥24GB)")
    elif profile.gpu_vram_mb >= 8000:
        profile.flags.append("Medium VRAM (8-24GB)")
    elif profile.gpu_vram_mb > 0:
        profile.flags.append("Low VRAM (<8GB)")
    if profile.cpu_cores >= 16:
        profile.flags.append("Multi-core CPU")
    if profile.total_ram_mb >= 64000:
        profile.flags.append("Large RAM (≥64GB)")
    if profile.os_name == "Darwin":
        profile.flags.append("Apple Silicon (Metal)")
    if profile.recommended_max_params_b > 70:
        profile.flags.append("Can run 70B+ models")
    elif profile.recommended_max_params_b > 13:
        profile.flags.append("Can run 13-70B models")
    elif profile.recommended_max_params_b > 3:
        profile.flags.append("Can run 3-13B models")
    else:
        profile.flags.append("Best for <3B models")
