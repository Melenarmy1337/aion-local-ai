from __future__ import annotations

import platform
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from aion.config import DeviceChoice
from aion.distributed import ddp_readiness_summary
from aion.runtime import format_python_environment_summary


@dataclass(slots=True)
class HardwareInfo:
    torch_version: str
    cuda_available: bool
    xpu_available: bool
    cuda_version: str | None
    device_name: str
    selected_device: str


@dataclass(slots=True)
class DevicePlacement:
    primary_device: torch.device
    cpu_offload_enabled: bool
    cpu_offloaded_blocks: int
    description: str


@dataclass(slots=True)
class TensorProbeResult:
    ok: bool
    device: str
    detail: str


@dataclass(slots=True)
class CudaMemoryInfo:
    allocated_gb: float
    reserved_gb: float
    max_allocated_gb: float
    max_reserved_gb: float
    total_gb: float | None


@dataclass(slots=True)
class RuntimeDeviceOption:
    choice: str
    label: str
    detail: str


@dataclass(slots=True)
class ResolvedHardwareSelection:
    device_choice: str
    selected_choices: tuple[str, ...]
    ignored_choices: tuple[str, ...]
    note: str | None


_BYTES_PER_GB = 1024**3


def xpu_available() -> bool:
    xpu = getattr(torch, "xpu", None)
    return bool(xpu and xpu.is_available())


def torch_hip_version() -> str | None:
    return getattr(torch.version, "hip", None)


def pytorch_python_supported(version_info: Sequence[int] | None = None) -> bool:
    """Match the PyTorch binary range documented for current local installs."""

    current_version = sys.version_info if version_info is None else version_info
    return (3, 10) <= (current_version[0], current_version[1]) <= (3, 14)


def recommended_pytorch_pip_command(choice: str = "auto") -> str:
    """Return a pip command for the active Python, split by compute backend."""

    accelerator = accelerator_choice(choice)
    python_cmd = "python -m pip"
    package_set = "torch torchvision torchaudio"
    if accelerator.startswith("cuda"):
        if torch_hip_version():
            return (
                "ROCm/HIP-PyTorch ist aktiv. Nutze fuer AMD-GPU-Updates die "
                "aktuelle AMD/ROCm-PyTorch-Anleitung passend zu deinem Radeon/Ryzen-Modell."
            )
        return (
            f"{python_cmd} install --upgrade --force-reinstall {package_set} "
            "--index-url https://download.pytorch.org/whl/cu130"
        )
    if accelerator.startswith("xpu"):
        return (
            f"{python_cmd} install --upgrade --force-reinstall {package_set} "
            "--index-url https://download.pytorch.org/whl/xpu"
        )
    if accelerator == "cpu":
        return f"{python_cmd} install --upgrade --force-reinstall {package_set}"
    if accelerator != "auto":
        raise ValueError(f"Unbekanntes Backend fuer PyTorch-Installation: {choice}")
    if torch.cuda.is_available():
        return "CUDA-PyTorch ist aktiv; fuer Neuinstallation: " + recommended_pytorch_pip_command(
            "cuda"
        )
    if xpu_available():
        return "XPU-PyTorch ist aktiv; fuer Neuinstallation: " + recommended_pytorch_pip_command(
            "xpu"
        )
    return recommended_pytorch_pip_command("cpu")


def torch_tensor_probe(device: torch.device | None = None) -> TensorProbeResult:
    """Run the small tensor allocation that PyTorch recommends for verification."""

    probe_device = device or torch.device("cpu")
    try:
        tensor = torch.rand(5, 3, device=probe_device)
        total = float(tensor.sum().detach().cpu().item())
    except Exception as exc:
        return TensorProbeResult(
            ok=False,
            device=str(probe_device),
            detail=f"fehlgeschlagen: {exc}",
        )
    return TensorProbeResult(
        ok=True,
        device=str(probe_device),
        detail=f"ok: torch.rand(5, 3), sum={total:.4f}",
    )


def synchronize_if_cuda(device: torch.device) -> None:
    """Make CUDA timing/logging points honest without touching CPU/XPU paths."""

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def cuda_memory_info(device: torch.device | None = None) -> CudaMemoryInfo | None:
    """Read PyTorch CUDA caching-allocator memory counters for one device."""

    if not torch.cuda.is_available():
        return None
    target = device or torch.device("cuda")
    if target.type != "cuda":
        return None
    try:
        properties = torch.cuda.get_device_properties(target)
        total_gb = properties.total_memory / _BYTES_PER_GB
    except Exception:
        total_gb = None
    return CudaMemoryInfo(
        allocated_gb=torch.cuda.memory_allocated(target) / _BYTES_PER_GB,
        reserved_gb=torch.cuda.memory_reserved(target) / _BYTES_PER_GB,
        max_allocated_gb=torch.cuda.max_memory_allocated(target) / _BYTES_PER_GB,
        max_reserved_gb=torch.cuda.max_memory_reserved(target) / _BYTES_PER_GB,
        total_gb=total_gb,
    )


def format_cuda_memory_summary(device: torch.device | None = None) -> str:
    """Format allocated, reserved and peak CUDA memory without calling nvidia-smi."""

    info = cuda_memory_info(device)
    if info is None:
        return "cuda_mem=unavailable"
    total = f" total={info.total_gb:.2f}GB" if info.total_gb is not None else ""
    return (
        f"cuda_mem alloc={info.allocated_gb:.2f}GB"
        f" reserved={info.reserved_gb:.2f}GB"
        f" peak_alloc={info.max_allocated_gb:.2f}GB"
        f" peak_reserved={info.max_reserved_gb:.2f}GB"
        f"{total}"
    )


def is_hybrid_device_choice(choice: str) -> bool:
    return choice.endswith("+cpu")


def accelerator_choice(choice: str) -> str:
    return choice[:-4] if is_hybrid_device_choice(choice) else choice


def accelerator_backend(choice: str) -> str:
    accelerator = accelerator_choice(choice)
    return accelerator.split(":", maxsplit=1)[0]


def is_accelerator_choice(choice: str) -> bool:
    backend = accelerator_backend(choice)
    return backend in {"cuda", "xpu"}


def is_npu_choice(choice: str) -> bool:
    return accelerator_backend(choice) == "npu"


def resolve_hardware_selection(choices: Sequence[str]) -> ResolvedHardwareSelection:
    """Translate GUI checkbox choices into the current CLI device contract.

    The current training loop supports one primary PyTorch device plus optional
    CPU offload. This resolver keeps the GUI honest while allowing the user to
    tick hardware in a natural way.
    """

    normalized: list[str] = []
    for raw_choice in choices:
        choice = raw_choice.strip()
        if not choice or choice in normalized:
            continue
        if choice in {"cuda", "xpu"}:
            choice = f"{choice}:0"
        normalized.append(choice)

    if not normalized:
        return ResolvedHardwareSelection(
            device_choice="cpu",
            selected_choices=("cpu",),
            ignored_choices=(),
            note="Keine Hardware angekreuzt; Aion nutzt CPU.",
        )

    cpu_selected = "cpu" in normalized
    npu_choices = tuple(choice for choice in normalized if is_npu_choice(choice))
    accelerators = tuple(choice for choice in normalized if is_accelerator_choice(choice))

    if not accelerators:
        note = None
        ignored_choices: tuple[str, ...] = ()
        if npu_choices:
            ignored_choices = npu_choices
            note = "NPU ist noch nicht als PyTorch-Trainingsbackend implementiert; Aion nutzt CPU."
        return ResolvedHardwareSelection(
            device_choice="cpu",
            selected_choices=tuple(normalized),
            ignored_choices=ignored_choices,
            note=note,
        )

    primary = accelerators[0]
    ignored = tuple(accelerators[1:] + npu_choices)
    device_choice = f"{primary}+cpu" if cpu_selected else primary
    note = None
    notes: list[str] = []
    if len(accelerators) > 1:
        notes.append(
            "Mehrere Accelerator gleichzeitig sind in diesem Trainingspfad noch "
            f"kein echter Multi-Device-Parallelismus; Aion nutzt {primary} als "
            "primaeres Device."
        )
    if npu_choices:
        notes.append(
            "NPU wurde angekreuzt, ist aber noch nicht als Backend implementiert "
            "und wird fuer diesen Start ignoriert."
        )
    if notes:
        note = " ".join(notes)
    return ResolvedHardwareSelection(
        device_choice=device_choice,
        selected_choices=tuple(normalized),
        ignored_choices=ignored,
        note=note,
    )


def device_index(choice: str, default: int = 0) -> int:
    accelerator = accelerator_choice(choice)
    if ":" not in accelerator:
        return default
    _backend, raw_index = accelerator.split(":", maxsplit=1)
    try:
        index = int(raw_index)
    except ValueError as exc:
        raise RuntimeError(f"Ungueltiger Device-Index in {choice!r}.") from exc
    if index < 0:
        raise RuntimeError(f"Device-Index darf nicht negativ sein: {choice!r}.")
    return index


def select_device(choice: DeviceChoice = "auto") -> torch.device:
    backend = accelerator_backend(choice)
    if backend == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA wurde angefordert, ist aber nicht verfuegbar.")
        index = device_index(choice)
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA-Device {index} wurde angefordert, aber nur "
                f"{torch.cuda.device_count()} CUDA-Device(s) sind verfuegbar."
            )
        return torch.device(f"cuda:{index}")
    if backend == "xpu":
        if not xpu_available():
            raise RuntimeError("XPU wurde angefordert, ist aber nicht verfuegbar.")
        index = device_index(choice)
        xpu = torch.xpu
        if index >= xpu.device_count():
            raise RuntimeError(
                f"XPU-Device {index} wurde angefordert, aber nur "
                f"{xpu.device_count()} XPU-Device(s) sind verfuegbar."
            )
        return torch.device(f"xpu:{index}")
    if backend == "cpu":
        return torch.device("cpu")
    if backend != "auto":
        raise RuntimeError(f"Unbekanntes Device: {choice}")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if xpu_available():
        return torch.device("xpu:0")
    return torch.device("cpu")


def runtime_device_options(include_hybrid: bool = True) -> list[RuntimeDeviceOption]:
    options = [
        RuntimeDeviceOption(
            "auto",
            "Automatisch: beste verfuegbare PyTorch-Hardware",
            "Aion waehlt CUDA/ROCm, dann Intel XPU, sonst CPU.",
        ),
        RuntimeDeviceOption("cpu", "CPU", "Trainiert nur auf dem Prozessor."),
    ]

    if torch.cuda.is_available():
        hip = torch_hip_version()
        backend_name = "AMD ROCm/HIP" if hip else "NVIDIA CUDA"
        for index in range(torch.cuda.device_count()):
            try:
                name = torch.cuda.get_device_name(index)
            except Exception:
                name = f"{backend_name} GPU {index}"
            choice = f"cuda:{index}"
            options.append(
                RuntimeDeviceOption(
                    choice,
                    f"{name} ({backend_name}, {choice})",
                    "PyTorch nutzt diesen Accelerator ueber torch.cuda.",
                )
            )
            if include_hybrid:
                options.append(
                    RuntimeDeviceOption(
                        f"{choice}+cpu",
                        f"{name} + CPU-Offload ({choice}+cpu)",
                        "Hauptmodell auf Accelerator, ausgewaehlte Layer auf CPU/RAM.",
                    )
                )

    if xpu_available():
        for index in range(torch.xpu.device_count()):
            try:
                name = torch.xpu.get_device_name(index)
            except Exception:
                name = f"Intel XPU {index}"
            choice = f"xpu:{index}"
            options.append(
                RuntimeDeviceOption(
                    choice,
                    f"{name} (Intel XPU, {choice})",
                    "PyTorch nutzt diesen Intel-Accelerator ueber torch.xpu.",
                )
            )
            if include_hybrid:
                options.append(
                    RuntimeDeviceOption(
                        f"{choice}+cpu",
                        f"{name} + CPU-Offload ({choice}+cpu)",
                        "Hauptmodell auf Intel XPU, ausgewaehlte Layer auf CPU/RAM.",
                    )
                )

    if include_hybrid:
        options.extend(
            [
                RuntimeDeviceOption(
                    "auto+cpu",
                    "Automatisch + CPU-Offload",
                    "Accelerator automatisch waehlen und ausgewaehlte Layer auf CPU/RAM legen.",
                ),
                RuntimeDeviceOption(
                    "cuda+cpu",
                    "Erste CUDA/ROCm-GPU + CPU-Offload",
                    "Kompatibilitaetsauswahl fuer die erste torch.cuda-GPU.",
                ),
                RuntimeDeviceOption(
                    "xpu+cpu",
                    "Erste Intel-XPU + CPU-Offload",
                    "Kompatibilitaetsauswahl fuer die erste torch.xpu-GPU.",
                ),
            ]
        )
    return options


def amd_rocm_runtime_note() -> str:
    hip = torch_hip_version()
    if hip and torch.cuda.is_available():
        return f"AMD ROCm/HIP-PyTorch aktiv: HIP {hip}, Devices ueber torch.cuda."
    return (
        "AMD ROCm/HIP-PyTorch ist in dieser Python-Runtime nicht aktiv. AMD "
        "Radeon/iGPU im Windows-Hardwarestatus bedeutet deshalb nicht automatisch "
        "PyTorch-Training auf dieser GPU; Unterstuetzung haengt vom konkreten "
        "Radeon/Ryzen-AI-Modell und dem installierten ROCm/PyTorch-Build ab."
    )


def _module_count(module: nn.Module, attribute: str) -> int:
    value = getattr(module, attribute, None)
    try:
        return len(value) if value is not None else 0
    except TypeError:
        return 0


def place_model_on_devices(
    model: nn.Module,
    *,
    device_choice: str,
    primary_device: torch.device,
    cpu_offload_layers: int,
) -> DevicePlacement:
    """Move a model to one device or split selected parts onto CPU.

    Hybrid modes keep the main transformer body on the selected accelerator and
    move embeddings, the output head and optional final transformer blocks to
    CPU. This is slower than one-device execution, but it makes CPU+GPU a real
    memory/offload mode instead of a cosmetic GUI switch.
    """

    model.to(primary_device)
    if not is_hybrid_device_choice(device_choice) or primary_device.type == "cpu":
        return DevicePlacement(
            primary_device=primary_device,
            cpu_offload_enabled=False,
            cpu_offloaded_blocks=0,
            description=f"single:{primary_device}",
        )

    cpu = torch.device("cpu")
    requested_blocks = max(0, cpu_offload_layers)
    available_blocks = _module_count(model, "blocks")
    offloaded_blocks = min(requested_blocks, available_blocks)

    for attribute in ("token_embedding", "position_embedding", "norm", "lm_head"):
        module = getattr(model, attribute, None)
        if isinstance(module, nn.Module):
            module.to(cpu)

    blocks = getattr(model, "blocks", None)
    if blocks is not None and offloaded_blocks > 0:
        for block in list(blocks)[-offloaded_blocks:]:
            if isinstance(block, nn.Module):
                block.to(cpu)

    return DevicePlacement(
        primary_device=primary_device,
        cpu_offload_enabled=True,
        cpu_offloaded_blocks=offloaded_blocks,
        description=f"hybrid:{primary_device}+cpu offload_blocks={offloaded_blocks}",
    )


def get_hardware_info(choice: DeviceChoice = "auto") -> HardwareInfo:
    device = select_device(choice)
    if device.type == "cuda" and torch.cuda.is_available():
        name = torch.cuda.get_device_name(device.index or 0)
    elif device.type == "xpu" and xpu_available():
        name = torch.xpu.get_device_name(device.index or 0)
    else:
        name = "CPU"
    return HardwareInfo(
        torch_version=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        xpu_available=xpu_available(),
        cuda_version=torch.version.cuda,
        device_name=name,
        selected_device=(
            f"{device}+cpu"
            if is_hybrid_device_choice(choice) and device.type != "cpu"
            else str(device)
        ),
    )


def pytorch_runtime_summary(choice: DeviceChoice = "auto") -> str:
    """Summarize the PyTorch install with real tensor and backend probes."""

    python_version = platform.python_version()
    python_status = "ok" if pytorch_python_supported() else "nicht empfohlen"
    lines = [
        "PyTorch Runtime Probe",
        f"Python: {python_version} (PyTorch 3.10-3.14: {python_status})",
        *format_python_environment_summary().splitlines(),
        f"Torch: {torch.__version__}",
        f"CUDA Build: {torch.version.cuda or 'kein CUDA Build'}",
        f"HIP Build: {torch_hip_version() or 'kein ROCm/HIP Build'}",
        f"CUDA verfuegbar: {torch.cuda.is_available()}",
        f"XPU verfuegbar: {xpu_available()}",
        amd_rocm_runtime_note(),
    ]
    try:
        lines.extend(ddp_readiness_summary().splitlines())
    except ValueError as exc:
        lines.append(f"Distributed: ungueltig: {exc}")

    try:
        selected = select_device(choice)
    except Exception as exc:
        selected = torch.device("cpu")
        lines.append(f"Device-Auswahl {choice}: {exc}")

    selected_probe = torch_tensor_probe(selected)
    lines.append(f"Tensor-Probe {selected_probe.device}: {selected_probe.detail}")
    if selected.type != "cpu":
        cpu_probe = torch_tensor_probe(torch.device("cpu"))
        lines.append(f"Tensor-Probe {cpu_probe.device}: {cpu_probe.detail}")
    if selected.type == "cuda":
        lines.append(f"CUDA Speicher: {format_cuda_memory_summary(selected)}")

    lines.append(f"Install-Hinweis: {recommended_pytorch_pip_command(choice)}")
    return "\n".join(lines)


def nvidia_smi_summary() -> str:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception as exc:
        return f"nvidia-smi nicht verfuegbar: {exc}"
    return result.stdout.strip() or "nvidia-smi hat keine GPU gemeldet."


def windows_hardware_summary() -> str:
    command = (
        "$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1; "
        "Write-Output ('CPU: ' + $cpu.Name + ' | Kerne: ' + $cpu.NumberOfCores + "
        "' | Threads: ' + $cpu.NumberOfLogicalProcessors); "
        "Get-CimInstance Win32_VideoController | ForEach-Object { "
        "Write-Output ('GPU: ' + $_.Name + ' | Hersteller: ' + $_.AdapterCompatibility + "
        "' | Treiber: ' + $_.DriverVersion + ' | Status: ' + $_.Status) }"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception as exc:
        return f"Windows-Hardwareabfrage nicht verfuegbar: {exc}"
    return result.stdout.strip() or "Windows-Hardwareabfrage hat keine Daten gemeldet."


def system_hardware_summary() -> str:
    """Return a useful hardware summary on Windows, Linux and macOS."""

    system = platform.system()
    if system == "Windows":
        return windows_hardware_summary()

    lines = [
        f"System: {system or 'unbekannt'} {platform.release()}",
        f"Maschine: {platform.machine()}",
    ]
    processor = platform.processor()
    if processor:
        lines.append(f"CPU: {processor}")

    gpu_command: list[str] | None = None
    if system == "Linux":
        gpu_command = [
            "sh",
            "-c",
            "command -v lspci >/dev/null 2>&1 && lspci | grep -Ei 'vga|3d|display'",
        ]
    elif system == "Darwin":
        gpu_command = ["system_profiler", "SPDisplaysDataType"]

    if gpu_command is not None:
        try:
            result = subprocess.run(
                gpu_command,
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except Exception as exc:
            lines.append(f"GPU-Abfrage nicht verfuegbar: {exc}")
        else:
            gpu_text = result.stdout.strip()
            if gpu_text:
                lines.append(gpu_text)
            else:
                lines.append("GPU-Abfrage hat keine Daten gemeldet.")

    return "\n".join(lines)
