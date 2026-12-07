"""Consolidated utilities & CLI for the Cats vs Dogs Data Pipeline Parallelism Benchmark."""

from __future__ import annotations

import os
import warnings

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

warnings.filterwarnings("ignore", category=UserWarning, module="PIL")


# ============================================================================
# Section: config.py
# ============================================================================

"""Central configuration for the Cats vs Dogs Data Pipeline Parallelism Benchmark."""


from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MANIFEST_DIR = DATA_DIR / "manifests"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


@dataclass
class ExperimentConfig:
    run_id: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d-%H%M%S"))
    mode: str = "quick"  # "smoke", "quick", "full"
    seed: int = 42
    image_size: int = 128
    batch_size: int = 64
    eval_batch_size: int = 128
    learning_rate: float = 0.001
    weight_decay: float = 0.0005
    model_width: int = 32
    train_samples: int = 8000
    test_samples: int = 2000
    epochs: int = 2
    thread_counts: list[int] = field(default_factory=lambda: [2, 4])
    process_counts: list[int] = field(default_factory=lambda: [2, 4])
    num_repeats: int = 3
    train_num_repeats: int = 3
    workloads: list[str] = field(default_factory=lambda: ["LIGHT", "HEAVY"])
    train_workloads: list[str] = field(default_factory=lambda: ["LIGHT", "HEAVY"])
    force_cpu: bool = False
    device: str = "auto"

    # Loader settings
    prefetch_factor: int = 2
    persistent_workers: bool = True
    pin_memory_pipeline: bool = False
    pin_memory_train: bool = True
    timeout_sec: int = 180
    drop_last: bool = False

    # Threading & measurement controls
    pipeline_torch_threads: int = 1
    train_intraop_threads: int = 1
    loader_warmup_batches: int = 8
    monitor_interval_sec: float = 0.25
    randomize_run_order: bool = True
    cooldown_sec: float = 1.0
    cudnn_benchmark: bool = True
    deterministic: bool = False

    # Micro-experiment controls
    run_micro_experiments: bool = True
    run_pipeline_benchmark: bool = True
    run_training_benchmark: bool = True
    gil_control_workers: list[int] = field(default_factory=lambda: [1, 2, 4])
    gil_control_tasks: int = 80
    heavy_profile_samples: int = 200

    # Analysis thresholds (aligned with reference assignment)
    analysis_thresholds: dict[str, float] = field(
        default_factory=lambda: {
            "low_gpu_util_percent": 50.0,
            "high_gpu_util_percent": 70.0,
            "high_data_wait_fraction": 0.30,
            "high_cpu_percent": 85.0,
            "saturated_core_fraction": 0.85,
            "main_process_busy_cores": 0.85,
            "startup_jump_sec": 0.50,
            "memory_growth_factor": 1.20,
            "ram_pressure_fraction": 0.90,
            "ctx_switch_growth_factor": 1.20,
            "diminishing_gain": 0.10,
            "slowdown_tolerance": 0.05,
            "dominant_wait_fraction": 0.50,
            "cold_start_share": 0.20,
            "gil_busy_core_fraction": 0.60,
            "gil_control_pure_max": 1.20,
            "gil_control_released_min": 1.50,
            "gil_control_released_ratio": 1.30,
            "poor_efficiency": 0.50,
            "near_optimal_tolerance": 0.05,
            "stable_cv_percent": 5.0,
            "significance_alpha": 0.05,
        }
    )

    @classmethod
    def from_mode(cls, mode: str, **overrides: Any) -> "ExperimentConfig":
        mode_lower = mode.lower()
        if mode_lower == "smoke":
            cfg = cls(
                mode="smoke",
                image_size=128,
                batch_size=32,
                eval_batch_size=64,
                train_samples=256,
                test_samples=64,
                epochs=2,
                thread_counts=[2],
                process_counts=[2],
                num_repeats=2,
                train_num_repeats=2,
                loader_warmup_batches=2,
                cooldown_sec=0.2,
                gil_control_workers=[1, 2],
                gil_control_tasks=24,
                heavy_profile_samples=32,
            )
        elif mode_lower == "full":
            cfg = cls(
                mode="full",
                image_size=128,
                batch_size=64,
                eval_batch_size=128,
                train_samples=20000,
                test_samples=5000,
                epochs=5,
                thread_counts=[2, 4, 8],
                process_counts=[2, 4, 8],
                num_repeats=3,
                train_num_repeats=3,
                loader_warmup_batches=10,
                cooldown_sec=1.0,
                gil_control_workers=[1, 2, 4, 8],
                gil_control_tasks=120,
                heavy_profile_samples=250,
            )
        else:  # quick
            cfg = cls(
                mode="quick",
                image_size=128,
                batch_size=64,
                eval_batch_size=128,
                train_samples=8000,
                test_samples=2000,
                epochs=2,
                thread_counts=[2, 4],
                process_counts=[2, 4],
                num_repeats=3,
                train_num_repeats=3,
                loader_warmup_batches=8,
                cooldown_sec=1.0,
                gil_control_workers=[1, 2, 4],
                gil_control_tasks=80,
                heavy_profile_samples=200,
            )

        for key, value in overrides.items():
            if value is not None and hasattr(cfg, key):
                setattr(cfg, key, value)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

# ============================================================================
# Section: src/env_monitor.py
# ============================================================================

"""Environment capture, Windows power policy helper, and resource monitoring."""


import ctypes
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import psutil
import torch
import torchvision

try:
    import pynvml  # type: ignore

    _HAS_PYNVML = True
except Exception:
    pynvml = None
    _HAS_PYNVML = False


def _get_cpu_model_name() -> str:
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            return str(name).strip()
        except Exception:
            pass
    return platform.processor() or "Unknown CPU"


def _get_windows_power_plan() -> str:
    if platform.system() != "Windows":
        return "N/A (non-Windows)"
    try:
        out = subprocess.check_output(
            ["powercfg", "/getactivescheme"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return "Unknown"


def configure_windows_power_policy() -> dict[str, Any]:
    """Attempt to disable Windows EcoQoS throttling for the current process."""
    info: dict[str, Any] = {
        "os": platform.system(),
        "ecoqos_disabled": False,
        "priority_class": "default",
        "power_plan": _get_windows_power_plan(),
        "note": "Non-Windows or unchanged",
    }
    if platform.system() != "Windows":
        return info

    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetCurrentProcess()
        # ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
        if kernel32.SetPriorityClass(handle, 0x00008000):
            info["priority_class"] = "ABOVE_NORMAL"

        # Disable ProcessPowerThrottling (EcoQoS)
        class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
            _fields_ = [
                ("Version", ctypes.c_ulong),
                ("ControlMask", ctypes.c_ulong),
                ("StateMask", ctypes.c_ulong),
            ]

        state = PROCESS_POWER_THROTTLING_STATE(
            Version=1,
            ControlMask=0x1,  # PROCESS_POWER_THROTTLING_EXECUTION_SPEED
            StateMask=0x0,    # 0 = disable throttling / EcoQoS
        )
        # ProcessPowerThrottling = 4
        ok = kernel32.SetProcessInformation(
            handle,
            4,
            ctypes.byref(state),
            ctypes.sizeof(state),
        )
        info["ecoqos_disabled"] = bool(ok)
        info["note"] = "EcoQoS off, priority ABOVE_NORMAL" if ok else "Priority set; EcoQoS call returned 0"
    except Exception as exc:
        info["note"] = f"Fallback: {exc}"
    return info


def collect_environment_info() -> dict[str, Any]:
    """Capture hardware, OS, Python, PyTorch, and CUDA details."""
    vm = psutil.virtual_memory()
    battery = None
    try:
        battery = psutil.sensors_battery()
    except Exception:
        battery = None

    gil_enabled = True
    if hasattr(sys, "_is_gil_enabled"):
        try:
            gil_enabled = bool(sys._is_gil_enabled())
        except Exception:
            gil_enabled = True

    cuda_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "None"
    gpu_vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_avail
        else 0.0
    )

    nvidia_smi_avail = False
    try:
        subprocess.check_output(["nvidia-smi", "-L"], stderr=subprocess.DEVNULL, timeout=5)
        nvidia_smi_avail = True
    except Exception:
        nvidia_smi_avail = False

    return {
        "os": f"{platform.system()} {platform.release()}",
        "os_version": platform.version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _get_cpu_model_name(),
        "cpu_logical_cores": psutil.cpu_count(logical=True) or os.cpu_count() or 1,
        "cpu_physical_cores": psutil.cpu_count(logical=False) or 1,
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "gil_enabled": gil_enabled,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "numpy_version": np.__version__,
        "torch_intraop_threads": torch.get_num_threads(),
        "multiprocessing_start_method": mp.get_start_method(allow_none=True) or "spawn",
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda if cuda_avail else None,
        "cudnn_version": torch.backends.cudnn.version() if cuda_avail else None,
        "gpu_count": torch.cuda.device_count() if cuda_avail else 0,
        "gpu_name": gpu_name,
        "gpu_total_vram_gb": gpu_vram_gb,
        "nvidia_smi_available": nvidia_smi_avail,
        "gpu_monitor_backend": "nvml" if (_HAS_PYNVML and cuda_avail) else ("nvidia-smi" if nvidia_smi_avail else "none"),
        "power_plugged": bool(battery.power_plugged) if battery is not None else True,
        "battery_percent": int(round(battery.percent)) if battery is not None else 100,
        "windows_power_plan": _get_windows_power_plan(),
    }


class ResourceMonitor:
    """Samples system CPU, per-core busy cores, process-tree RAM/ctx switches, and GPU/VRAM."""

    def __init__(self, interval_sec: float = 0.25, enable_gpu: bool = True) -> None:
        self.interval_sec = max(0.1, float(interval_sec))
        self.enable_gpu = enable_gpu and torch.cuda.is_available()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []
        self._nvml_handle = None
        self._start_time = 0.0
        self._proc = psutil.Process(os.getpid())
        self._ctx_start = 0

    def _init_gpu(self) -> None:
        if not self.enable_gpu or not _HAS_PYNVML:
            return
        try:
            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._nvml_handle = None

    def _shutdown_gpu(self) -> None:
        if self._nvml_handle is not None and _HAS_PYNVML:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_handle = None

    def _read_gpu(self) -> tuple[float, float]:
        if not self.enable_gpu:
            return 0.0, 0.0
        if self._nvml_handle is not None and _HAS_PYNVML:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                return float(util.gpu), float(mem.used) / (1024**2)
            except Exception:
                return 0.0, 0.0
        return 0.0, 0.0

    def _read_process_tree(self) -> tuple[float, int, int]:
        """Returns (total_rss_mb, num_children, total_ctx_switches)."""
        total_rss = 0
        total_ctx = 0
        children = []
        try:
            children = self._proc.children(recursive=True)
        except Exception:
            children = []
        procs = [self._proc] + children
        for p in procs:
            try:
                total_rss += p.memory_info().rss
                cs = p.num_ctx_switches()
                total_ctx += int(cs.voluntary) + int(cs.involuntary)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total_rss / (1024**2), len(children), total_ctx

    def _loop(self) -> None:
        # Prime cpu_percent
        psutil.cpu_percent(interval=None, percpu=True)
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            per_cpu = psutil.cpu_percent(interval=None, percpu=True)
            cpu_pct = float(np.mean(per_cpu)) if per_cpu else 0.0
            busy_cores = float(np.sum(per_cpu) / 100.0) if per_cpu else 0.0
            rss_mb, n_children, ctx_total = self._read_process_tree()
            gpu_util, vram_mb = self._read_gpu()
            vm = psutil.virtual_memory()

            self.samples.append(
                {
                    "elapsed_sec": round(time.perf_counter() - self._start_time, 3),
                    "cpu_percent": round(cpu_pct, 2),
                    "busy_cores": round(busy_cores, 3),
                    "rss_mb": round(rss_mb, 2),
                    "system_ram_percent": round(float(vm.percent), 2),
                    "child_processes": n_children,
                    "ctx_switches": ctx_total,
                    "gpu_util_percent": round(gpu_util, 2),
                    "vram_mb": round(vram_mb, 2),
                }
            )
            elapsed = time.perf_counter() - t0
            wait_time = max(0.02, self.interval_sec - elapsed)
            self._stop_event.wait(wait_time)

    def start(self) -> None:
        self.samples = []
        self._stop_event.clear()
        self._init_gpu()
        _, _, self._ctx_start = self._read_process_tree()
        self._start_time = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._shutdown_gpu()

        if not self.samples:
            rss_mb, n_children, ctx_total = self._read_process_tree()
            return {
                "cpu_percent_mean": 0.0,
                "cpu_percent_peak": 0.0,
                "busy_cores_mean": 0.0,
                "busy_cores_peak": 0.0,
                "rss_mb_mean": round(rss_mb, 2),
                "rss_mb_peak": round(rss_mb, 2),
                "system_ram_percent_peak": round(float(psutil.virtual_memory().percent), 2),
                "max_child_processes": n_children,
                "ctx_switches_delta": max(0, ctx_total - self._ctx_start),
                "gpu_util_mean": 0.0,
                "gpu_util_peak": 0.0,
                "vram_mb_peak": 0.0,
                "num_samples": 0,
            }

        cpu_vals = [s["cpu_percent"] for s in self.samples]
        busy_vals = [s["busy_cores"] for s in self.samples]
        rss_vals = [s["rss_mb"] for s in self.samples]
        ram_vals = [s["system_ram_percent"] for s in self.samples]
        child_vals = [s["child_processes"] for s in self.samples]
        gpu_vals = [s["gpu_util_percent"] for s in self.samples]
        vram_vals = [s["vram_mb"] for s in self.samples]
        ctx_delta = max(0, self.samples[-1]["ctx_switches"] - self._ctx_start)

        return {
            "cpu_percent_mean": round(float(np.mean(cpu_vals)), 2),
            "cpu_percent_peak": round(float(np.max(cpu_vals)), 2),
            "busy_cores_mean": round(float(np.mean(busy_vals)), 3),
            "busy_cores_peak": round(float(np.max(busy_vals)), 3),
            "rss_mb_mean": round(float(np.mean(rss_vals)), 2),
            "rss_mb_peak": round(float(np.max(rss_vals)), 2),
            "system_ram_percent_peak": round(float(np.max(ram_vals)), 2),
            "max_child_processes": int(np.max(child_vals)),
            "ctx_switches_delta": int(ctx_delta),
            "gpu_util_mean": round(float(np.mean(gpu_vals)), 2),
            "gpu_util_peak": round(float(np.max(gpu_vals)), 2),
            "vram_mb_peak": round(float(np.max(vram_vals)), 2),
            "num_samples": len(self.samples),
        }

# ============================================================================
# Section: src/dataset_loaders.py
# ============================================================================

"""Disk-based Cats vs Dogs Dataset, LIGHT/HEAVY transforms, and 3 Loader modes.

All classes and worker initializers are defined at top-level so Windows `spawn`
multiprocessing can pickle them cleanly.
"""


from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(workload: str, image_size: int = 128) -> transforms.Compose:
    """Build LIGHT or HEAVY preprocessing pipeline for variable-resolution JPEGs."""
    w = workload.upper()
    if w == "LIGHT":
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    if w == "HEAVY":
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.08),
                transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    raise ValueError(f"Unknown workload: {workload}. Expected 'LIGHT' or 'HEAVY'.")


class CatsDogsDiskDataset(Dataset):
    """Reads JPEG images directly from disk to exercise disk I/O + decode + transform."""

    def __init__(self, filepaths: list[str], labels: list[int], transform=None) -> None:
        self.filepaths = filepaths
        self.labels = labels
        self.transform = transform

    @classmethod
    def from_manifest(
        cls,
        manifest_csv: Path,
        workload: str,
        image_size: int = 128,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> "CatsDogsDiskDataset":
        df = pd.read_csv(manifest_csv)
        if max_samples is not None and max_samples < len(df):
            # Stratified deterministic subsample so class balance stays 50/50
            rng = np.random.default_rng(seed)
            selected_idx: list[int] = []
            classes = sorted(df["label"].unique())
            per_cls = max_samples // len(classes)
            remainder = max_samples - per_cls * len(classes)
            for i, c in enumerate(classes):
                cls_indices = df.index[df["label"] == c].to_numpy()
                take = min(len(cls_indices), per_cls + (1 if i < remainder else 0))
                chosen = rng.choice(cls_indices, size=take, replace=False)
                selected_idx.extend(chosen.tolist())
            rng.shuffle(selected_idx)
            df = df.loc[selected_idx].reset_index(drop=True)

        return cls(
            filepaths=df["filepath"].astype(str).tolist(),
            labels=df["label"].astype(int).tolist(),
            transform=build_transform(workload, image_size=image_size),
        )

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path = self.filepaths[index]
        label = self.labels[index]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb)
        else:
            tensor = transforms.ToTensor()(rgb)
        return tensor, label


class WorkerInitFn:
    """Picklable worker initializer for Windows `spawn` DataLoader."""

    def __init__(self, base_seed: int = 42, worker_torch_threads: int = 1) -> None:
        self.base_seed = int(base_seed)
        self.worker_torch_threads = int(worker_torch_threads)

    def __call__(self, worker_id: int) -> None:
        torch.set_num_threads(self.worker_torch_threads)
        worker_seed = self.base_seed + worker_id
        np.random.seed(worker_seed % (2**32 - 1))
        torch.manual_seed(worker_seed)


def _collate_samples(samples: list[tuple[torch.Tensor, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    xs = torch.stack([s[0] for s in samples], dim=0)
    ys = torch.tensor([s[1] for s in samples], dtype=torch.long)
    return xs, ys


class SequentialBatchLoader:
    """Pure single-threaded sequential loader (baseline, 0 workers)."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 64,
        shuffle: bool = False,
        seed: int = 42,
        pin_memory: bool = False,
        drop_last: bool = False,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.pin_memory = bool(pin_memory) and torch.cuda.is_available()
        self.drop_last = bool(drop_last)
        self._epoch = 0

    def __len__(self) -> int:
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        n = len(self.dataset)
        indices = list(range(n))
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self._epoch)
            rng.shuffle(indices)
        self._epoch += 1

        for start in range(0, n, self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            if self.drop_last and len(batch_idx) < self.batch_size:
                break
            samples = [self.dataset[i] for i in batch_idx]
            x, y = _collate_samples(samples)
            if self.pin_memory:
                x = x.pin_memory()
                y = y.pin_memory()
            yield x, y


class ThreadedBatchLoader:
    """Multithreaded loader using ThreadPoolExecutor with bounded prefetching."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 64,
        num_workers: int = 2,
        shuffle: bool = False,
        seed: int = 42,
        pin_memory: bool = False,
        drop_last: bool = False,
        prefetch_factor: int = 2,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_workers = max(1, int(num_workers))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.pin_memory = bool(pin_memory) and torch.cuda.is_available()
        self.drop_last = bool(drop_last)
        self.prefetch_factor = max(1, int(prefetch_factor))
        self._epoch = 0

    def __len__(self) -> int:
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def _load_batch(self, batch_idx: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        samples = [self.dataset[i] for i in batch_idx]
        x, y = _collate_samples(samples)
        if self.pin_memory:
            x = x.pin_memory()
            y = y.pin_memory()
        return x, y

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        n = len(self.dataset)
        indices = list(range(n))
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self._epoch)
            rng.shuffle(indices)
        self._epoch += 1

        batches = [
            indices[start : start + self.batch_size]
            for start in range(0, n, self.batch_size)
            if not (self.drop_last and len(indices[start : start + self.batch_size]) < self.batch_size)
        ]

        max_inflight = self.num_workers * self.prefetch_factor
        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            futures = []
            next_submit = 0
            while next_submit < len(batches) and len(futures) < max_inflight:
                futures.append(pool.submit(self._load_batch, batches[next_submit]))
                next_submit += 1

            while futures:
                fut = futures.pop(0)
                if next_submit < len(batches):
                    futures.append(pool.submit(self._load_batch, batches[next_submit]))
                    next_submit += 1
                yield fut.result()


def build_loader(
    dataset: Dataset,
    method: str,
    num_workers: int,
    batch_size: int = 64,
    shuffle: bool = False,
    seed: int = 42,
    pin_memory: bool = False,
    persistent_workers: bool = True,
    prefetch_factor: int = 2,
    drop_last: bool = False,
    timeout_sec: int = 180,
    worker_torch_threads: int = 1,
):
    """Unified factory for Sequential, Threading, and Multiprocessing loaders."""
    m = method.lower()
    if m == "sequential":
        return SequentialBatchLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed,
            pin_memory=pin_memory,
            drop_last=drop_last,
        )
    if m == "threading":
        return ThreadedBatchLoader(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            seed=seed,
            pin_memory=pin_memory,
            drop_last=drop_last,
            prefetch_factor=prefetch_factor,
        )
    if m == "multiprocessing":
        gen = torch.Generator()
        gen.manual_seed(seed)
        return DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory and torch.cuda.is_available(),
            persistent_workers=bool(persistent_workers) and num_workers > 0,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
            drop_last=drop_last,
            timeout=timeout_sec if num_workers > 0 else 0,
            worker_init_fn=WorkerInitFn(base_seed=seed, worker_torch_threads=worker_torch_threads),
            generator=gen,
        )
    raise ValueError(f"Unknown loader method: {method}")


def verify_batch_equivalence(manifest_csv: Path, image_size: int = 128, batch_size: int = 16) -> dict:
    """Verify that Sequential, Threading(2), and Multiprocessing(2) return identical batches."""
    ds = CatsDogsDiskDataset.from_manifest(
        manifest_csv, workload="LIGHT", image_size=image_size, max_samples=batch_size * 2, seed=42
    )
    seq_loader = build_loader(ds, "sequential", 0, batch_size=batch_size, shuffle=False, pin_memory=False)
    thr_loader = build_loader(ds, "threading", 2, batch_size=batch_size, shuffle=False, pin_memory=False)
    mp_loader = build_loader(
        ds, "multiprocessing", 2, batch_size=batch_size, shuffle=False, pin_memory=False, persistent_workers=False
    )

    seq_x, seq_y = next(iter(seq_loader))
    thr_x, thr_y = next(iter(thr_loader))
    mp_x, mp_y = next(iter(mp_loader))

    thr_diff = float((seq_x - thr_x).abs().max().item())
    mp_diff = float((seq_x - mp_x).abs().max().item())
    labels_match = bool(torch.equal(seq_y, thr_y) and torch.equal(seq_y, mp_y))
    passed = labels_match and thr_diff < 1e-6 and mp_diff < 1e-6

    return {
        "passed": passed,
        "batch_shape": list(seq_x.shape),
        "labels_match": labels_match,
        "threading_max_abs_diff": thr_diff,
        "multiprocessing_max_abs_diff": mp_diff,
    }

# ============================================================================
# Section: src/model.py
# ============================================================================

"""Simple CNN architecture for binary Cats vs Dogs classification."""


import torch
import torch.nn as nn


class SmallBinaryCNN(nn.Module):
    """Lightweight 3-block CNN designed to keep compute modest so data pipeline bottlenecks show clearly."""

    def __init__(self, width: int = 32, num_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.2),
            nn.Linear(width * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

# ============================================================================
# Section: src/benchmarks.py
# ============================================================================

"""Micro-experiments, Experiment A (Data Pipeline), and Experiment B (End-to-End Training)."""


import gc
import random
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms



# ---------------------------------------------------------------------------
# Top-level picklable kernels for GIL control experiment (Windows spawn safe)
# ---------------------------------------------------------------------------

def _pure_python_cpu_task(n: int = 90_000) -> int:
    """Pure Python integer arithmetic loop that holds the GIL."""
    acc = 0
    for i in range(1, n + 1):
        acc += (i * 31) ^ (i >> 2)
    return acc


def _gil_released_numpy_task(size: int = 160) -> float:
    """NumPy matrix multiplication in C/BLAS that releases the GIL."""
    rng = np.random.default_rng(size)
    a = rng.standard_normal((size, size), dtype=np.float32)
    b = rng.standard_normal((size, size), dtype=np.float32)
    return float(np.sum(a @ b))


def _resolve_device(cfg: ExperimentConfig) -> torch.device:
    if cfg.force_cpu:
        return torch.device("cpu")
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg.device)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _build_configs(cfg: ExperimentConfig) -> list[tuple[str, int]]:
    configs: list[tuple[str, int]] = [("Sequential", 0)]
    for w in cfg.thread_counts:
        configs.append(("Threading", int(w)))
    for w in cfg.process_counts:
        configs.append(("Multiprocessing", int(w)))
    return configs


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Micro-experiments
# ---------------------------------------------------------------------------

def run_heavy_step_profile(manifest_csv: Path, cfg: ExperimentConfig) -> pd.DataFrame:
    """Measure per-step latency (ms/image) inside the HEAVY preprocessing pipeline."""
    df = pd.read_csv(manifest_csv)
    sample_paths = df["filepath"].astype(str).tolist()[: min(cfg.heavy_profile_samples, len(df))]

    t_crop = transforms.RandomResizedCrop(cfg.image_size, scale=(0.75, 1.0))
    t_flip = transforms.RandomHorizontalFlip(p=1.0)
    t_jitter = transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.08)
    t_blur = transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))
    t_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    step_times: dict[str, list[float]] = {
        "Disk Read + JPEG Decode": [],
        "RandomResizedCrop": [],
        "RandomHorizontalFlip": [],
        "ColorJitter": [],
        "GaussianBlur": [],
        "ToTensor + Normalize": [],
    }

    for path in sample_paths:
        t0 = time.perf_counter()
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        t1 = time.perf_counter()
        im1 = t_crop(rgb)
        t2 = time.perf_counter()
        im2 = t_flip(im1)
        t3 = time.perf_counter()
        im3 = t_jitter(im2)
        t4 = time.perf_counter()
        im4 = t_blur(im3)
        t5 = time.perf_counter()
        _ = t_tensor(im4)
        t6 = time.perf_counter()

        step_times["Disk Read + JPEG Decode"].append((t1 - t0) * 1000.0)
        step_times["RandomResizedCrop"].append((t2 - t1) * 1000.0)
        step_times["RandomHorizontalFlip"].append((t3 - t2) * 1000.0)
        step_times["ColorJitter"].append((t4 - t3) * 1000.0)
        step_times["GaussianBlur"].append((t5 - t4) * 1000.0)
        step_times["ToTensor + Normalize"].append((t6 - t5) * 1000.0)

    rows = []
    total_mean_ms = sum(float(np.mean(v)) for v in step_times.values())
    for step, vals in step_times.items():
        mean_ms = float(np.mean(vals))
        rows.append(
            {
                "step": step,
                "mean_ms": round(mean_ms, 4),
                "sd_ms": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                "share_percent": round(100.0 * mean_ms / max(total_mean_ms, 1e-9), 2),
                "n_samples": len(vals),
            }
        )
    return pd.DataFrame(rows)


def run_preprocessing_cost(manifest_csv: Path, cfg: ExperimentConfig) -> pd.DataFrame:
    """Compare single-sample preprocessing cost for LIGHT vs HEAVY."""
    df = pd.read_csv(manifest_csv)
    sample_paths = df["filepath"].astype(str).tolist()[: min(cfg.heavy_profile_samples, len(df))]
    rows = []
    for workload in ["LIGHT", "HEAVY"]:
        tf = build_transform(workload, image_size=cfg.image_size)
        times_ms = []
        for path in sample_paths:
            t0 = time.perf_counter()
            with Image.open(path) as img:
                rgb = img.convert("RGB")
            _ = tf(rgb)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = float(np.mean(times_ms))
        rows.append(
            {
                "workload": workload,
                "mean_ms_per_sample": round(mean_ms, 4),
                "sd_ms_per_sample": round(float(np.std(times_ms, ddof=1)) if len(times_ms) > 1 else 0.0, 4),
                "est_single_thread_samples_per_sec": round(1000.0 / max(mean_ms, 1e-9), 2),
                "n_samples": len(times_ms),
            }
        )
    out = pd.DataFrame(rows)
    light_ms = float(out.loc[out["workload"] == "LIGHT", "mean_ms_per_sample"].iloc[0])
    out["relative_to_light"] = (out["mean_ms_per_sample"] / max(light_ms, 1e-9)).round(2)
    return out


def run_gil_control_experiment(cfg: ExperimentConfig) -> pd.DataFrame:
    """Demonstrate GIL impact: pure Python loop vs GIL-releasing NumPy ops."""
    rows = []
    tasks = cfg.gil_control_tasks
    workers_list = [w for w in cfg.gil_control_workers if w > 1]

    for task_type, fn, arg in [
        ("pure_python_gil_bound", _pure_python_cpu_task, 90_000),
        ("numpy_gil_released", _gil_released_numpy_task, 160),
    ]:
        # Sequential baseline
        t0 = time.perf_counter()
        _ = [fn(arg) for _ in range(tasks)]
        seq_time = time.perf_counter() - t0
        rows.append(
            {
                "task_type": task_type,
                "method": "Sequential",
                "workers": 1,
                "time_sec": round(seq_time, 4),
                "speedup": 1.0,
            }
        )

        for w in workers_list:
            # Threading
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=w) as ex:
                list(ex.map(fn, [arg] * tasks))
            thr_time = time.perf_counter() - t0
            rows.append(
                {
                    "task_type": task_type,
                    "method": "Threading",
                    "workers": w,
                    "time_sec": round(thr_time, 4),
                    "speedup": round(seq_time / max(thr_time, 1e-9), 3),
                }
            )

            # Multiprocessing
            t0 = time.perf_counter()
            with ProcessPoolExecutor(max_workers=w) as ex:
                list(ex.map(fn, [arg] * tasks))
            mp_time = time.perf_counter() - t0
            rows.append(
                {
                    "task_type": task_type,
                    "method": "Multiprocessing",
                    "workers": w,
                    "time_sec": round(mp_time, 4),
                    "speedup": round(seq_time / max(mp_time, 1e-9), 3),
                }
            )
    return pd.DataFrame(rows)


def run_persistent_workers_ablation(train_manifest: Path, cfg: ExperimentConfig) -> pd.DataFrame:
    """Compare persistent_workers=False vs True across 2 epochs on Windows spawn."""
    ds = CatsDogsDiskDataset.from_manifest(
        train_manifest,
        workload="LIGHT",
        image_size=cfg.image_size,
        max_samples=min(cfg.train_samples, 1024),
        seed=cfg.seed,
    )
    w = max(cfg.process_counts) if cfg.process_counts else 2
    rows = []
    for persistent in [False, True]:
        loader = build_loader(
            ds,
            method="multiprocessing",
            num_workers=w,
            batch_size=cfg.batch_size,
            shuffle=False,
            seed=cfg.seed,
            pin_memory=False,
            persistent_workers=persistent,
            prefetch_factor=cfg.prefetch_factor,
            timeout_sec=cfg.timeout_sec,
            worker_torch_threads=cfg.pipeline_torch_threads,
        )
        epoch_times = []
        first_batch_times = []
        for _ in range(2):
            t0 = time.perf_counter()
            it = iter(loader)
            _ = next(it)
            first_batch_times.append(time.perf_counter() - t0)
            for _batch in it:
                pass
            epoch_times.append(time.perf_counter() - t0)
        del loader
        gc.collect()
        rows.append(
            {
                "workers": w,
                "persistent_workers": persistent,
                "epoch1_first_batch_sec": round(first_batch_times[0], 4),
                "epoch2_first_batch_sec": round(first_batch_times[1], 4),
                "epoch1_total_sec": round(epoch_times[0], 4),
                "epoch2_total_sec": round(epoch_times[1], 4),
                "total_2epochs_sec": round(sum(epoch_times), 4),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Experiment A: Data Pipeline Benchmark (No Training)
# ---------------------------------------------------------------------------

def run_data_pipeline_benchmark(
    train_manifest: Path,
    cfg: ExperimentConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Experiment A across LIGHT/HEAVY and Sequential/Threading/Multiprocessing."""
    torch.set_num_threads(cfg.pipeline_torch_threads)
    configs = _build_configs(cfg)
    results_rows: list[dict[str, Any]] = []
    ts_rows: list[dict[str, Any]] = []

    datasets = {
        wl: CatsDogsDiskDataset.from_manifest(
            train_manifest,
            workload=wl,
            image_size=cfg.image_size,
            max_samples=cfg.train_samples,
            seed=cfg.seed,
        )
        for wl in cfg.workloads
    }

    rng = random.Random(cfg.seed + 101)
    total_runs = cfg.num_repeats * len(cfg.workloads) * len(configs)
    run_counter = 0

    for repeat in range(1, cfg.num_repeats + 1):
        block = [(wl, m, w) for wl in cfg.workloads for (m, w) in configs]
        if cfg.randomize_run_order:
            rng.shuffle(block)

        for wl, method, workers in block:
            run_counter += 1
            ds = datasets[wl]
            n_samples = len(ds)
            print(
                f"[Exp A {run_counter}/{total_runs}] repeat={repeat} | "
                f"workload={wl} | {method} (workers={workers})"
            )

            loader = build_loader(
                dataset=ds,
                method=method,
                num_workers=workers,
                batch_size=cfg.batch_size,
                shuffle=False,
                seed=cfg.seed + repeat,
                pin_memory=cfg.pin_memory_pipeline,
                persistent_workers=cfg.persistent_workers,
                prefetch_factor=cfg.prefetch_factor,
                drop_last=cfg.drop_last,
                timeout_sec=cfg.timeout_sec,
                worker_torch_threads=cfg.pipeline_torch_threads,
            )

            # 1) Cold start & warm-up pass (measure first-batch startup + warm OS/worker pool)
            t_cold0 = time.perf_counter()
            it_warm = iter(loader)
            first_batch_sec = 0.0
            for b_idx, _batch in enumerate(it_warm):
                if b_idx == 0:
                    first_batch_sec = time.perf_counter() - t_cold0
                if b_idx + 1 >= cfg.loader_warmup_batches:
                    break
            # Drain iterator cleanly if persistent_workers=True
            if method == "Multiprocessing" and cfg.persistent_workers:
                for _ in it_warm:
                    pass
            warmup_total_sec = time.perf_counter() - t_cold0

            # 2) Steady-state full pass measurement
            monitor = ResourceMonitor(interval_sec=cfg.monitor_interval_sec, enable_gpu=True)
            monitor.start()
            t0 = time.perf_counter()
            batches_seen = 0
            samples_seen = 0
            for x, _y in loader:
                batches_seen += 1
                samples_seen += int(x.shape[0])
            steady_sec = time.perf_counter() - t0
            res = monitor.stop()

            throughput = samples_seen / max(steady_sec, 1e-9)
            results_rows.append(
                {
                    "experiment": "A_pipeline",
                    "repeat": repeat,
                    "workload": wl,
                    "method": method,
                    "workers": workers,
                    "config_label": f"{method} ({workers})",
                    "samples": samples_seen,
                    "batches": batches_seen,
                    "cold_start_sec": round(first_batch_sec, 4),
                    "warmup_sec": round(warmup_total_sec, 4),
                    "time_sec": round(steady_sec, 4),
                    "samples_per_sec": round(throughput, 2),
                    **res,
                }
            )

            for s in monitor.samples:
                ts_rows.append(
                    {
                        "experiment": "A_pipeline",
                        "repeat": repeat,
                        "workload": wl,
                        "method": method,
                        "workers": workers,
                        "config_label": f"{method} ({workers})",
                        **s,
                    }
                )

            del loader
            gc.collect()
            if cfg.cooldown_sec > 0:
                time.sleep(cfg.cooldown_sec)

    return pd.DataFrame(results_rows), pd.DataFrame(ts_rows)


# ---------------------------------------------------------------------------
# Experiment B: End-to-End Training Benchmark
# ---------------------------------------------------------------------------

def _evaluate_model(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=(device.type == "cuda"))
            y = y.to(device, non_blocking=(device.type == "cuda"))
            logits = model(x)
            preds = logits.argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += int(y.size(0))
    return round(100.0 * correct / max(total, 1), 2)


def run_training_benchmark(
    train_manifest: Path,
    test_manifest: Path,
    cfg: ExperimentConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Experiment B (end-to-end CNN training) reporting per-epoch and per-run metrics."""
    device = _resolve_device(cfg)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
        torch.set_num_threads(cfg.train_intraop_threads)

    configs = _build_configs(cfg)
    epoch_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    ts_rows: list[dict[str, Any]] = []

    train_datasets = {
        wl: CatsDogsDiskDataset.from_manifest(
            train_manifest,
            workload=wl,
            image_size=cfg.image_size,
            max_samples=cfg.train_samples,
            seed=cfg.seed,
        )
        for wl in cfg.train_workloads
    }
    test_dataset = CatsDogsDiskDataset.from_manifest(
        test_manifest,
        workload="LIGHT",
        image_size=cfg.image_size,
        max_samples=cfg.test_samples,
        seed=cfg.seed,
    )
    eval_loader = build_loader(
        test_dataset,
        method="sequential",
        num_workers=0,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )

    rng = random.Random(cfg.seed + 202)
    total_runs = cfg.train_num_repeats * len(cfg.train_workloads) * len(configs)
    run_counter = 0

    for repeat in range(1, cfg.train_num_repeats + 1):
        block = [(wl, m, w) for wl in cfg.train_workloads for (m, w) in configs]
        if cfg.randomize_run_order:
            rng.shuffle(block)

        for wl, method, workers in block:
            run_counter += 1
            ds = train_datasets[wl]
            print(
                f"[Exp B {run_counter}/{total_runs}] repeat={repeat} | "
                f"workload={wl} | {method} (workers={workers}) | device={device.type}"
            )

            _set_seed(cfg.seed + repeat)
            model = SmallBinaryCNN(width=cfg.model_width, num_classes=2).to(device)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )

            loader = build_loader(
                dataset=ds,
                method=method,
                num_workers=workers,
                batch_size=cfg.batch_size,
                shuffle=True,
                seed=cfg.seed + repeat,
                pin_memory=cfg.pin_memory_train and (device.type == "cuda"),
                persistent_workers=cfg.persistent_workers,
                prefetch_factor=cfg.prefetch_factor,
                drop_last=cfg.drop_last,
                timeout_sec=cfg.timeout_sec,
                worker_torch_threads=cfg.train_intraop_threads,
            )

            run_monitor = ResourceMonitor(interval_sec=cfg.monitor_interval_sec, enable_gpu=True)
            run_monitor.start()
            run_t0 = time.perf_counter()

            startup_time_sec = 0.0
            per_epoch_records: list[dict[str, Any]] = []

            for epoch in range(1, cfg.epochs + 1):
                model.train()
                ep_monitor = ResourceMonitor(interval_sec=cfg.monitor_interval_sec, enable_gpu=True)
                ep_monitor.start()
                ep_t0 = time.perf_counter()

                data_wait_sec = 0.0
                compute_sec = 0.0
                total_loss = 0.0
                correct = 0
                samples_seen = 0

                t_iter0 = time.perf_counter()
                it = iter(loader)
                iter_init_dt = time.perf_counter() - t_iter0
                data_wait_sec += iter_init_dt
                batch_idx = 0
                while True:
                    t_wait0 = time.perf_counter()
                    try:
                        x, y = next(it)
                    except StopIteration:
                        break
                    t_wait1 = time.perf_counter()
                    wait_dt = t_wait1 - t_wait0
                    if epoch == 1 and batch_idx == 0:
                        startup_time_sec = iter_init_dt + wait_dt
                    data_wait_sec += wait_dt

                    t_comp0 = time.perf_counter()
                    x = x.to(device, non_blocking=(device.type == "cuda"))
                    y = y.to(device, non_blocking=(device.type == "cuda"))
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x)
                    loss = criterion(logits, y)
                    loss.backward()
                    optimizer.step()
                    _sync_device(device)
                    compute_sec += time.perf_counter() - t_comp0

                    bs = int(y.size(0))
                    total_loss += float(loss.item()) * bs
                    correct += int((logits.argmax(dim=1) == y).sum().item())
                    samples_seen += bs
                    batch_idx += 1

                ep_time = time.perf_counter() - ep_t0
                ep_res = ep_monitor.stop()
                wait_frac = data_wait_sec / max(data_wait_sec + compute_sec, 1e-9)

                ep_record = {
                    "experiment": "B_training",
                    "repeat": repeat,
                    "workload": wl,
                    "method": method,
                    "workers": workers,
                    "config_label": f"{method} ({workers})",
                    "device": device.type,
                    "epoch": epoch,
                    "is_steady_state": epoch > 1,
                    "samples": samples_seen,
                    "startup_time_sec": round(startup_time_sec if epoch == 1 else 0.0, 4),
                    "epoch_time_sec": round(ep_time, 4),
                    "data_wait_sec": round(data_wait_sec, 4),
                    "compute_time_sec": round(compute_sec, 4),
                    "data_wait_fraction": round(wait_frac, 4),
                    "samples_per_sec": round(samples_seen / max(ep_time, 1e-9), 2),
                    "train_loss": round(total_loss / max(samples_seen, 1), 4),
                    "train_acc": round(100.0 * correct / max(samples_seen, 1), 2),
                    **ep_res,
                }
                epoch_rows.append(ep_record)
                per_epoch_records.append(ep_record)

            total_train_sec = time.perf_counter() - run_t0
            run_res = run_monitor.stop()
            test_acc = _evaluate_model(model, eval_loader, device)

            steady_epochs = [r for r in per_epoch_records if r["epoch"] > 1] or per_epoch_records
            epoch1_rec = per_epoch_records[0]
            total_samples = sum(r["samples"] for r in per_epoch_records)

            run_rows.append(
                {
                    "experiment": "B_training",
                    "repeat": repeat,
                    "workload": wl,
                    "method": method,
                    "workers": workers,
                    "config_label": f"{method} ({workers})",
                    "device": device.type,
                    "epochs": cfg.epochs,
                    "total_samples": total_samples,
                    "startup_time_sec": round(startup_time_sec, 4),
                    "epoch1_time_sec": round(epoch1_rec["epoch_time_sec"], 4),
                    "steady_epoch_time_sec": round(
                        float(np.mean([r["epoch_time_sec"] for r in steady_epochs])), 4
                    ),
                    "steady_wait_fraction": round(
                        float(np.mean([r["data_wait_fraction"] for r in steady_epochs])), 4
                    ),
                    "steady_gpu_util_mean": round(
                        float(np.mean([r["gpu_util_mean"] for r in steady_epochs])), 2
                    ),
                    "total_time_sec": round(total_train_sec, 4),
                    "samples_per_sec": round(total_samples / max(total_train_sec, 1e-9), 2),
                    "final_train_loss": per_epoch_records[-1]["train_loss"],
                    "final_train_acc": per_epoch_records[-1]["train_acc"],
                    "test_acc": test_acc,
                    **run_res,
                }
            )

            for s in run_monitor.samples:
                ts_rows.append(
                    {
                        "experiment": "B_training",
                        "repeat": repeat,
                        "workload": wl,
                        "method": method,
                        "workers": workers,
                        "config_label": f"{method} ({workers})",
                        **s,
                    }
                )

            del loader, model, optimizer
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            if cfg.cooldown_sec > 0:
                time.sleep(cfg.cooldown_sec)

    return pd.DataFrame(epoch_rows), pd.DataFrame(run_rows), pd.DataFrame(ts_rows)

# ============================================================================
# Section: src/analysis.py
# ============================================================================

"""Statistical analysis, aggregations, break-even epoch calculation, and best configs."""


import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _safe_sd(series: pd.Series) -> float:
    return float(series.std(ddof=1)) if len(series) > 1 else 0.0


def _ci95_half_width(series: pd.Series) -> float:
    n = len(series)
    if n < 2:
        return 0.0
    sd = float(series.std(ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return t_crit * sd / math.sqrt(n)


def summarize_pipeline(df_a: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Experiment A runs and compute speedup & parallel efficiency."""
    rows: list[dict[str, Any]] = []
    method_order = {"Sequential": 0, "Threading": 1, "Multiprocessing": 2}

    for (wl, method, workers), grp in df_a.groupby(["workload", "method", "workers"], sort=False):
        mean_t = float(grp["time_sec"].mean())
        sd_t = _safe_sd(grp["time_sec"])
        rows.append(
            {
                "workload": wl,
                "method": method,
                "workers": int(workers),
                "config_label": f"{method} ({int(workers)})",
                "n": len(grp),
                "time_mean_sec": round(mean_t, 4),
                "time_sd_sec": round(sd_t, 4),
                "time_cv_percent": round(100.0 * sd_t / max(mean_t, 1e-9), 2),
                "cold_start_mean_sec": round(float(grp["cold_start_sec"].mean()), 4),
                "samples_per_sec_mean": round(float(grp["samples_per_sec"].mean()), 2),
                "cpu_percent_mean": round(float(grp["cpu_percent_mean"].mean()), 2),
                "busy_cores_mean": round(float(grp["busy_cores_mean"].mean()), 3),
                "rss_mb_peak_mean": round(float(grp["rss_mb_peak"].mean()), 2),
                "ctx_switches_mean": round(float(grp["ctx_switches_delta"].mean()), 1),
                "gpu_util_mean": round(float(grp["gpu_util_mean"].mean()), 2),
                "_method_ord": method_order.get(method, 99),
            }
        )

    workload_order = {"LIGHT": 0, "HEAVY": 1}
    out = pd.DataFrame(rows)
    out["_wl_ord"] = out["workload"].map(lambda w: workload_order.get(w, 99))
    out = out.sort_values(["_wl_ord", "_method_ord", "workers"]).drop(columns=["_wl_ord", "_method_ord"]).reset_index(drop=True)

    # Compute speedup and efficiency against Sequential per workload
    speedups = []
    efficiencies = []
    for _, row in out.iterrows():
        base = out[(out["workload"] == row["workload"]) & (out["method"] == "Sequential")]
        base_t = float(base["time_mean_sec"].iloc[0]) if not base.empty else float(row["time_mean_sec"])
        sp = base_t / max(float(row["time_mean_sec"]), 1e-9)
        eff = sp / max(1, int(row["workers"]))
        speedups.append(round(sp, 4))
        efficiencies.append(round(eff, 4))
    out["speedup"] = speedups
    out["efficiency"] = efficiencies
    return out


def summarize_training(df_runs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Experiment B runs including cold-start vs steady-state and break-even epochs."""
    rows: list[dict[str, Any]] = []
    method_order = {"Sequential": 0, "Threading": 1, "Multiprocessing": 2}

    for (wl, method, workers), grp in df_runs.groupby(["workload", "method", "workers"], sort=False):
        mean_tot = float(grp["total_time_sec"].mean())
        sd_tot = _safe_sd(grp["total_time_sec"])
        mean_steady = float(grp["steady_epoch_time_sec"].mean())
        sd_steady = _safe_sd(grp["steady_epoch_time_sec"])
        rows.append(
            {
                "workload": wl,
                "method": method,
                "workers": int(workers),
                "config_label": f"{method} ({int(workers)})",
                "n": len(grp),
                "epochs": int(grp["epochs"].iloc[0]),
                "total_time_mean_sec": round(mean_tot, 4),
                "total_time_sd_sec": round(sd_tot, 4),
                "total_cv_percent": round(100.0 * sd_tot / max(mean_tot, 1e-9), 2),
                "startup_mean_sec": round(float(grp["startup_time_sec"].mean()), 4),
                "epoch1_mean_sec": round(float(grp["epoch1_time_sec"].mean()), 4),
                "steady_epoch_mean_sec": round(mean_steady, 4),
                "steady_epoch_sd_sec": round(sd_steady, 4),
                "samples_per_sec_mean": round(float(grp["samples_per_sec"].mean()), 2),
                "steady_wait_percent": round(100.0 * float(grp["steady_wait_fraction"].mean()), 2),
                "cpu_percent_mean": round(float(grp["cpu_percent_mean"].mean()), 2),
                "busy_cores_mean": round(float(grp["busy_cores_mean"].mean()), 3),
                "rss_mb_peak_mean": round(float(grp["rss_mb_peak"].mean()), 2),
                "gpu_util_mean": round(float(grp["gpu_util_mean"].mean()), 2),
                "steady_gpu_util_mean": round(float(grp["steady_gpu_util_mean"].mean()), 2),
                "vram_mb_peak_mean": round(float(grp["vram_mb_peak"].mean()), 2),
                "final_train_acc_mean": round(float(grp["final_train_acc"].mean()), 2),
                "test_acc_mean": round(float(grp["test_acc"].mean()), 2),
                "_method_ord": method_order.get(method, 99),
            }
        )

    workload_order = {"LIGHT": 0, "HEAVY": 1}
    out = pd.DataFrame(rows)
    out["_wl_ord"] = out["workload"].map(lambda w: workload_order.get(w, 99))
    out = out.sort_values(["_wl_ord", "_method_ord", "workers"]).drop(columns=["_wl_ord", "_method_ord"]).reset_index(drop=True)

    tot_speedups, steady_speedups, tot_effs, steady_effs, break_evens, faster_notes = [], [], [], [], [], []
    for _, row in out.iterrows():
        base = out[(out["workload"] == row["workload"]) & (out["method"] == "Sequential")]
        base_tot = float(base["total_time_mean_sec"].iloc[0])
        base_ep1 = float(base["epoch1_mean_sec"].iloc[0])
        base_st = float(base["steady_epoch_mean_sec"].iloc[0])

        sp_tot = base_tot / max(float(row["total_time_mean_sec"]), 1e-9)
        sp_st = base_st / max(float(row["steady_epoch_mean_sec"]), 1e-9)
        w = max(1, int(row["workers"]))

        tot_speedups.append(round(sp_tot, 4))
        steady_speedups.append(round(sp_st, 4))
        tot_effs.append(round(sp_tot / w, 4))
        steady_effs.append(round(sp_st / w, 4))

        if row["method"] == "Sequential":
            break_evens.append(np.nan)
            faster_notes.append("— (baseline)")
        else:
            # Total time for E epochs ~= epoch1 + (E - 1) * steady
            # Faster when: ep1 + (E-1)*st < base_ep1 + (E-1)*base_st
            # => (E-1) * (base_st - st) > (ep1 - base_ep1)
            gain_per_ep = base_st - float(row["steady_epoch_mean_sec"])
            extra_ep1 = float(row["epoch1_mean_sec"]) - base_ep1
            if gain_per_ep <= 0:
                if extra_ep1 < 0:
                    break_evens.append(0.0)
                    faster_notes.append("hanya epoch 1")
                else:
                    break_evens.append(float("inf"))
                    faster_notes.append("tidak pernah")
            else:
                if extra_ep1 <= 0:
                    break_evens.append(0.0)
                    faster_notes.append("selalu lebih cepat")
                else:
                    be = 1.0 + extra_ep1 / gain_per_ep
                    break_evens.append(round(be, 2))
                    faster_notes.append(f"setelah > {be:.1f} epoch")

    out["total_speedup"] = tot_speedups
    out["steady_speedup"] = steady_speedups
    out["total_efficiency"] = tot_effs
    out["steady_efficiency"] = steady_effs
    out["break_even_epochs"] = break_evens
    out["faster_than_seq_note"] = faster_notes
    return out


def compute_best_configurations(sum_a: pd.DataFrame, sum_b: pd.DataFrame) -> pd.DataFrame:
    """Identify the fastest configuration for each scenario and workload."""
    rows = []
    for wl in sum_a["workload"].unique():
        sub = sum_a[sum_a["workload"] == wl].sort_values("time_mean_sec")
        best = sub.iloc[0]
        rows.append(
            {
                "scenario": "A — pipeline steady state",
                "workload": wl,
                "best_config": f"{best['method']}, {int(best['workers'])} worker" if int(best["workers"]) > 0 else "Sequential",
                "time_sec": best["time_mean_sec"],
                "speedup": best["speedup"],
            }
        )
    for wl in sum_b["workload"].unique():
        sub_tot = sum_b[sum_b["workload"] == wl].sort_values("total_time_mean_sec")
        best_tot = sub_tot.iloc[0]
        epochs = int(best_tot["epochs"])
        rows.append(
            {
                "scenario": f"B — total {epochs} epoch",
                "workload": wl,
                "best_config": f"{best_tot['method']}, {int(best_tot['workers'])} worker" if int(best_tot["workers"]) > 0 else "Sequential",
                "time_sec": best_tot["total_time_mean_sec"],
                "speedup": best_tot["total_speedup"],
            }
        )
        sub_st = sum_b[sum_b["workload"] == wl].sort_values("steady_epoch_mean_sec")
        best_st = sub_st.iloc[0]
        rows.append(
            {
                "scenario": "B — per epoch steady state",
                "workload": wl,
                "best_config": f"{best_st['method']}, {int(best_st['workers'])} worker" if int(best_st["workers"]) > 0 else "Sequential",
                "time_sec": best_st["steady_epoch_mean_sec"],
                "speedup": best_st["steady_speedup"],
            }
        )
    return pd.DataFrame(rows)


def compute_statistics(
    df_a: pd.DataFrame,
    df_runs: pd.DataFrame,
    alpha: float = 0.05,
) -> dict[str, pd.DataFrame]:
    """Compute 95% CIs, Welch t-tests vs Sequential, omnibus tests, and paired speedups."""
    ci_rows = []
    welch_rows = []
    omnibus_rows = []
    paired_rows = []

    datasets = [
        ("A_pipeline", df_a, "time_sec"),
        ("B_training_total", df_runs, "total_time_sec"),
        ("B_training_steady", df_runs, "steady_epoch_time_sec"),
    ]

    for scenario, df, metric_col in datasets:
        for wl, wl_df in df.groupby("workload", sort=False):
            # 1) 95% CI per config
            for (method, workers), grp in wl_df.groupby(["method", "workers"], sort=False):
                vals = grp[metric_col]
                mean_v = float(vals.mean())
                hw = _ci95_half_width(vals)
                ci_rows.append(
                    {
                        "scenario": scenario,
                        "workload": wl,
                        "method": method,
                        "workers": int(workers),
                        "n": len(vals),
                        "mean": round(mean_v, 4),
                        "sd": round(_safe_sd(vals), 4),
                        "ci95_low": round(mean_v - hw, 4),
                        "ci95_high": round(mean_v + hw, 4),
                    }
                )

            # 2) Omnibus tests across all configs in this workload
            groups = [g[metric_col].to_numpy() for _, g in wl_df.groupby(["method", "workers"]) if len(g) >= 2]
            if len(groups) >= 2:
                try:
                    f_stat, p_anova = stats.f_oneway(*groups)
                except Exception:
                    f_stat, p_anova = np.nan, np.nan
                try:
                    h_stat, p_kw = stats.kruskal(*groups)
                except Exception:
                    h_stat, p_kw = np.nan, np.nan
                omnibus_rows.append(
                    {
                        "scenario": scenario,
                        "workload": wl,
                        "num_groups": len(groups),
                        "anova_f": round(float(f_stat), 4) if np.isfinite(f_stat) else np.nan,
                        "anova_p": float(p_anova) if np.isfinite(p_anova) else np.nan,
                        "kruskal_h": round(float(h_stat), 4) if np.isfinite(h_stat) else np.nan,
                        "kruskal_p": float(p_kw) if np.isfinite(p_kw) else np.nan,
                        "significant_alpha": bool(np.isfinite(p_anova) and p_anova < alpha),
                    }
                )

            # 3) Welch's t-test & Paired speedup vs Sequential
            seq_df = wl_df[wl_df["method"] == "Sequential"]
            seq_vals = seq_df[metric_col].to_numpy()
            seq_by_rep = seq_df.set_index("repeat")[metric_col].to_dict()

            for (method, workers), grp in wl_df.groupby(["method", "workers"], sort=False):
                if method == "Sequential":
                    continue
                vals = grp[metric_col].to_numpy()
                if len(vals) >= 2 and len(seq_vals) >= 2:
                    t_stat, p_val = stats.ttest_ind(seq_vals, vals, equal_var=False)
                    pooled_sd = math.sqrt((np.var(seq_vals, ddof=1) + np.var(vals, ddof=1)) / 2.0)
                    cohen_d = (float(np.mean(seq_vals)) - float(np.mean(vals))) / max(pooled_sd, 1e-9)
                else:
                    t_stat, p_val, cohen_d = np.nan, np.nan, np.nan

                welch_rows.append(
                    {
                        "scenario": scenario,
                        "workload": wl,
                        "method": method,
                        "workers": int(workers),
                        "seq_mean": round(float(np.mean(seq_vals)), 4),
                        "cfg_mean": round(float(np.mean(vals)), 4),
                        "speedup": round(float(np.mean(seq_vals)) / max(float(np.mean(vals)), 1e-9), 4),
                        "t_stat": round(float(t_stat), 4) if np.isfinite(t_stat) else np.nan,
                        "p_value": float(p_val) if np.isfinite(p_val) else np.nan,
                        "cohen_d": round(float(cohen_d), 3) if np.isfinite(cohen_d) else np.nan,
                        "significant": bool(np.isfinite(p_val) and p_val < alpha),
                    }
                )

                # Paired per-repeat speedup
                rep_speedups = []
                for _, r in grp.iterrows():
                    rep = r["repeat"]
                    if rep in seq_by_rep:
                        rep_speedups.append(float(seq_by_rep[rep]) / max(float(r[metric_col]), 1e-9))
                if rep_speedups:
                    s_arr = pd.Series(rep_speedups)
                    paired_rows.append(
                        {
                            "scenario": scenario,
                            "workload": wl,
                            "method": method,
                            "workers": int(workers),
                            "n_pairs": len(rep_speedups),
                            "paired_speedup_mean": round(float(s_arr.mean()), 4),
                            "paired_speedup_sd": round(_safe_sd(s_arr), 4),
                            "ci95_low": round(float(s_arr.mean()) - _ci95_half_width(s_arr), 4),
                            "ci95_high": round(float(s_arr.mean()) + _ci95_half_width(s_arr), 4),
                        }
                    )

    return {
        "statistics_ci95": pd.DataFrame(ci_rows),
        "statistics_welch_vs_sequential": pd.DataFrame(welch_rows),
        "statistics_omnibus_tests": pd.DataFrame(omnibus_rows),
        "statistics_paired_speedup": pd.DataFrame(paired_rows),
    }

# ============================================================================
# Section: src/plots.py
# ============================================================================

"""Generate all publication-quality PNG charts matching the reference assignment."""


from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


COLORS = {
    "Sequential": "#475569",
    "Threading": "#f59e0b",
    "Multiprocessing": "#2563eb",
}
MARKERS = {
    "Sequential": "s",
    "Threading": "o",
    "Multiprocessing": "^",
}


def _style_ax(ax) -> None:
    ax.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_examples(train_manifest: Path, out_path: Path) -> None:
    df = pd.read_csv(train_manifest)
    cats = df[df["label"] == 0].head(5)
    dogs = df[df["label"] == 1].head(5)
    sample_df = pd.concat([cats, dogs], ignore_index=True)

    fig, axes = plt.subplots(2, 5, figsize=(13, 5.5))
    fig.suptitle("Contoh Gambar Dataset Microsoft Cats vs Dogs (Resolusi Asli Bervariasi)", fontsize=13, fontweight="bold")
    for ax, (_, row) in zip(axes.flat, sample_df.iterrows()):
        with Image.open(row["filepath"]) as img:
            rgb = img.convert("RGB")
            ax.imshow(rgb)
        ax.set_title(f"{row['class_name']} ({int(row['width'])}×{int(row['height'])})", fontsize=9)
        ax.axis("off")
    _save(fig, out_path)


def plot_heavy_augmentation_examples(train_manifest: Path, image_size: int, out_path: Path) -> None:
    df = pd.read_csv(train_manifest)
    samples = [df[df["label"] == 0].iloc[0], df[df["label"] == 1].iloc[0]]
    heavy_tf = build_transform("HEAVY", image_size=image_size)
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD).reshape(3, 1, 1)

    fig, axes = plt.subplots(2, 5, figsize=(13, 5.5))
    fig.suptitle("Perbandingan Gambar Asli vs 4 Variasi Augmentasi HEAVY", fontsize=13, fontweight="bold")
    for r_idx, row in enumerate(samples):
        with Image.open(row["filepath"]) as img:
            rgb = img.convert("RGB")
            axes[r_idx, 0].imshow(rgb)
            axes[r_idx, 0].set_title(f"Asli ({row['class_name']})", fontsize=9, fontweight="bold")
            axes[r_idx, 0].axis("off")
            for c_idx in range(1, 5):
                tensor = heavy_tf(rgb).numpy()
                vis = np.clip((tensor * std + mean).transpose(1, 2, 0), 0.0, 1.0)
                axes[r_idx, c_idx].imshow(vis)
                axes[r_idx, c_idx].set_title(f"HEAVY #{c_idx}", fontsize=9)
                axes[r_idx, c_idx].axis("off")
    _save(fig, out_path)


def plot_heavy_step_profile(df_step: pd.DataFrame, out_path: Path) -> None:
    df_s = df_step.sort_values("mean_ms", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bars = ax.barh(df_s["step"], df_s["mean_ms"], xerr=df_s["sd_ms"], color="#2563eb", alpha=0.88, capsize=3)
    for bar, (_, row) in zip(bars, df_s.iterrows()):
        ax.text(
            bar.get_width() + 0.05,
            bar.get_y() + bar.get_height() / 2,
            f"{row['mean_ms']:.2f} ms ({row['share_percent']:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlabel("Waktu rata-rata per gambar (ms)")
    ax.set_title("Profil Latensi per Tahapan Pipeline HEAVY (Disk Decode + Augmentasi)", fontweight="bold")
    _style_ax(ax)
    _save(fig, out_path)


def plot_gil_control(df_gil: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    titles = {
        "pure_python_gil_bound": "Pure Python Loop (Terikat GIL)",
        "numpy_gil_released": "NumPy MatMul C/BLAS (Melepas GIL)",
    }
    for ax, task_type in zip(axes, ["pure_python_gil_bound", "numpy_gil_released"]):
        sub = df_gil[df_gil["task_type"] == task_type]
        for method in ["Threading", "Multiprocessing"]:
            m_df = sub[sub["method"] == method].sort_values("workers")
            if not m_df.empty:
                ax.plot(
                    m_df["workers"],
                    m_df["speedup"],
                    marker=MARKERS[method],
                    color=COLORS[method],
                    linewidth=2.2,
                    label=method,
                )
        ax.axhline(1.0, linestyle="--", color=COLORS["Sequential"], linewidth=1.3, label="Sequential (1.0×)")
        ax.set_title(titles[task_type], fontweight="bold")
        ax.set_xlabel("Jumlah Worker")
        ax.set_ylabel("Speedup (×)")
        ax.legend()
        _style_ax(ax)
    fig.suptitle("Eksperimen Kontrol GIL: Threading vs Multiprocessing", fontsize=12.5, fontweight="bold")
    _save(fig, out_path)


def _plot_two_panel_metric(
    df_sum: pd.DataFrame,
    metric_col: str,
    ylabel: str,
    title: str,
    out_path: Path,
    err_col: str | None = None,
    ref_line: float | None = None,
) -> None:
    workloads = list(df_sum["workload"].unique())
    fig, axes = plt.subplots(1, len(workloads), figsize=(5.8 * len(workloads), 4.6), sharey=False)
    if len(workloads) == 1:
        axes = [axes]

    for ax, wl in zip(axes, workloads):
        sub = df_sum[df_sum["workload"] == wl]
        labels = sub["config_label"].tolist()
        vals = sub[metric_col].to_numpy()
        errs = sub[err_col].to_numpy() if (err_col and err_col in sub.columns) else None
        bar_colors = [COLORS.get(m, "#64748b") for m in sub["method"]]

        x = np.arange(len(labels))
        bars = ax.bar(x, vals, yerr=errs, color=bar_colors, alpha=0.9, capsize=4, width=0.62)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.02 * max(vals) if max(vals) > 0 else 0.05),
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        if ref_line is not None:
            ax.axhline(ref_line, linestyle="--", color="#dc2626", linewidth=1.2, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Workload: {wl}", fontweight="bold")
        _style_ax(ax)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    _save(fig, out_path)


def plot_timeline(df_ts: pd.DataFrame, title: str, out_path: Path) -> None:
    if df_ts.empty:
        return
    # Plot repeat 1 for HEAVY (or first available workload)
    wl = "HEAVY" if "HEAVY" in df_ts["workload"].unique() else df_ts["workload"].iloc[0]
    sub = df_ts[(df_ts["workload"] == wl) & (df_ts["repeat"] == df_ts["repeat"].min())]
    configs = sub["config_label"].unique().tolist()

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=False)
    for cfg_label in configs:
        c_df = sub[sub["config_label"] == cfg_label]
        method = c_df["method"].iloc[0]
        axes[0].plot(c_df["elapsed_sec"], c_df["cpu_percent"], label=cfg_label, linewidth=1.6, alpha=0.88)
        axes[1].plot(c_df["elapsed_sec"], c_df["rss_mb"], label=cfg_label, linewidth=1.6, alpha=0.88)

    axes[0].set_ylabel("CPU Utilization (%)")
    axes[0].set_title(f"{title} — Profil CPU & RAM ({wl}, Repeat 1)", fontweight="bold")
    axes[0].legend(ncol=3, fontsize=8)
    _style_ax(axes[0])

    axes[1].set_xlabel("Waktu Berjalan (detik)")
    axes[1].set_ylabel("Process-Tree RAM RSS (MB)")
    axes[1].legend(ncol=3, fontsize=8)
    _style_ax(axes[1])
    _save(fig, out_path)


def generate_all_charts(
    train_manifest: Path,
    image_size: int,
    figures_dir: Path,
    sum_a: pd.DataFrame,
    sum_b: pd.DataFrame,
    ts_a: pd.DataFrame,
    ts_b: pd.DataFrame,
    df_heavy_step: pd.DataFrame | None = None,
    df_gil: pd.DataFrame | None = None,
) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    def _add(p: Path) -> Path:
        generated.append(p)
        return p

    plot_dataset_examples(train_manifest, _add(figures_dir / "00_catsdogs_examples.png"))
    plot_heavy_augmentation_examples(train_manifest, image_size, _add(figures_dir / "01_heavy_augmentation_examples.png"))

    if df_heavy_step is not None and not df_heavy_step.empty:
        plot_heavy_step_profile(df_heavy_step, _add(figures_dir / "02_heavy_step_profile.png"))
    if df_gil is not None and not df_gil.empty:
        plot_gil_control(df_gil, _add(figures_dir / "03_gil_control_experiment.png"))

    if not ts_a.empty:
        plot_timeline(ts_a, "Eksperimen A (Pipeline Data)", _add(figures_dir / "04_timeline_experiment_a.png"))
    if not ts_b.empty:
        plot_timeline(ts_b, "Eksperimen B (Training CNN)", _add(figures_dir / "05_timeline_experiment_b.png"))

    # Experiment A charts
    _plot_two_panel_metric(
        sum_a, "time_mean_sec", "Waktu Steady-State (s)",
        "Eksperimen A: Waktu Eksekusi Pipeline Data (Steady State)",
        _add(figures_dir / "chart1a_time_vs_workers_pipeline.png"), err_col="time_sd_sec",
    )
    _plot_two_panel_metric(
        sum_a, "samples_per_sec_mean", "Throughput (gambar/detik)",
        "Eksperimen A: Throughput Pipeline Data",
        _add(figures_dir / "chart2a_throughput_pipeline.png"),
    )
    _plot_two_panel_metric(
        sum_a, "speedup", "Speedup vs Sequential (×)",
        "Eksperimen A: Speedup Pipeline Data",
        _add(figures_dir / "chart3a_speedup_pipeline.png"), ref_line=1.0,
    )
    _plot_two_panel_metric(
        sum_a, "cpu_percent_mean", "Rata-rata CPU Utilization (%)",
        "Eksperimen A: Pemanfaatan CPU Pipeline Data",
        _add(figures_dir / "chart4a_cpu_pipeline.png"),
    )
    _plot_two_panel_metric(
        sum_a, "efficiency", "Parallel Efficiency (Speedup / Worker)",
        "Eksperimen A: Efisiensi Paralel Pipeline Data",
        _add(figures_dir / "chart7a_efficiency_pipeline.png"), ref_line=1.0,
    )
    _plot_two_panel_metric(
        sum_a, "cold_start_mean_sec", "Waktu Cold Start / Batch Pertama (s)",
        "Eksperimen A: Overhead Cold Start (Windows Spawn)",
        _add(figures_dir / "chart8_cold_start_pipeline.png"),
    )
    _plot_two_panel_metric(
        sum_a, "rss_mb_peak_mean", "Peak Process-Tree RAM RSS (MB)",
        "Eksperimen A: Konsumsi Memori RAM (Main + Workers)",
        _add(figures_dir / "chart9_memory_pipeline.png"),
    )

    # Experiment B charts
    _plot_two_panel_metric(
        sum_b, "total_time_mean_sec", "Waktu Training Total (s)",
        "Eksperimen B: Total Waktu Training (Termasuk Cold Start)",
        _add(figures_dir / "chart1b_time_vs_workers_training.png"), err_col="total_time_sd_sec",
    )
    _plot_two_panel_metric(
        sum_b, "steady_epoch_mean_sec", "Waktu per Epoch Steady State (s)",
        "Eksperimen B: Waktu per Epoch Setelah Worker Siap (Steady State)",
        _add(figures_dir / "chart1c_steady_epoch_time_training.png"), err_col="steady_epoch_sd_sec",
    )
    _plot_two_panel_metric(
        sum_b, "samples_per_sec_mean", "Throughput Training (gambar/detik)",
        "Eksperimen B: Throughput Training End-to-End",
        _add(figures_dir / "chart2b_throughput_training.png"),
    )
    _plot_two_panel_metric(
        sum_b, "total_speedup", "Speedup Total vs Sequential (×)",
        "Eksperimen B: Speedup Total Training (Termasuk Cold Start)",
        _add(figures_dir / "chart3b_speedup_training.png"), ref_line=1.0,
    )
    _plot_two_panel_metric(
        sum_b, "steady_speedup", "Speedup Steady State vs Sequential (×)",
        "Eksperimen B: Speedup per Epoch Steady State",
        _add(figures_dir / "chart3c_steady_speedup_training.png"), ref_line=1.0,
    )
    _plot_two_panel_metric(
        sum_b, "cpu_percent_mean", "Rata-rata CPU Utilization (%)",
        "Eksperimen B: Pemanfaatan CPU Selama Training",
        _add(figures_dir / "chart4b_cpu_training.png"),
    )
    _plot_two_panel_metric(
        sum_b, "steady_gpu_util_mean", "Rata-rata GPU Utilization Steady State (%)",
        "Eksperimen B: Pemanfaatan GPU Selama Training",
        _add(figures_dir / "chart5_gpu_training.png"),
    )
    _plot_two_panel_metric(
        sum_b, "steady_wait_percent", "Fraksi Waktu Tunggu Data (%)",
        "Eksperimen B: Proporsi Waktu Tunggu Data (Data Wait Fraction)",
        _add(figures_dir / "chart6_data_wait_training.png"),
    )
    _plot_two_panel_metric(
        sum_b, "total_efficiency", "Parallel Efficiency Total (Speedup / Worker)",
        "Eksperimen B: Efisiensi Paralel Training",
        _add(figures_dir / "chart7b_efficiency_training.png"), ref_line=1.0,
    )
    _plot_two_panel_metric(
        sum_b, "test_acc_mean", "Test Accuracy (%)",
        "Eksperimen B: Akurasi Uji Model (Sanity Check Konvergensi)",
        _add(figures_dir / "chart10_accuracy_training.png"),
    )

    return generated

# ============================================================================
# Section: src/report.py
# ============================================================================

"""Generate summary_tables.md, auto_report.md, and project README.md from benchmark outputs."""


import math
from pathlib import Path
from typing import Any

import pandas as pd



def _fmt(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if isinstance(v, float) and math.isinf(v):
        return "inf"
    if isinstance(v, (int, float)):
        return f"{v:,.{digits}f}"
    return str(v)


def generate_summary_tables_md(sum_a: pd.DataFrame, sum_b: pd.DataFrame) -> str:
    lines: list[str] = []

    for wl in sum_a["workload"].unique():
        lines.append(f"### Eksperimen A — pipeline data saja (steady-state pass) — {wl}\n")
        lines.append("| Method | Workers | Time (s) | ± SD | Samples/s | CPU % | Busy cores | RAM Peak (MB) | Speedup | n |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        sub = sum_a[sum_a["workload"] == wl]
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['method']} | {int(r['workers'])} | {_fmt(r['time_mean_sec'])} | {_fmt(r['time_sd_sec'])} | "
                f"{_fmt(r['samples_per_sec_mean'])} | {_fmt(r['cpu_percent_mean'])} | {_fmt(r['busy_cores_mean'])} | "
                f"{_fmt(r['rss_mb_peak_mean'], 1)} | {_fmt(r['speedup'])} | {int(r['n'])} |"
            )
        lines.append("")

    epochs = int(sum_b["epochs"].iloc[0]) if not sum_b.empty else 2
    for wl in sum_b["workload"].unique():
        lines.append(f"### Eksperimen B — training end-to-end (total {epochs} epoch, termasuk cold start) — {wl}\n")
        lines.append("| Method | Workers | Time (s) | ± SD | Samples/s | CPU % | Busy cores | GPU % | Test Acc % | Speedup | n |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        sub = sum_b[sum_b["workload"] == wl]
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['method']} | {int(r['workers'])} | {_fmt(r['total_time_mean_sec'])} | {_fmt(r['total_time_sd_sec'])} | "
                f"{_fmt(r['samples_per_sec_mean'])} | {_fmt(r['cpu_percent_mean'])} | {_fmt(r['busy_cores_mean'])} | "
                f"{_fmt(r['gpu_util_mean'])} | {_fmt(r['test_acc_mean'])} | {_fmt(r['total_speedup'])} | {int(r['n'])} |"
            )
        lines.append("")

    lines.append("### Eksperimen B — cold start vs steady state\n")
    lines.append("| Workload | Config | Start-up (s) | Epoch 1 (s) | Steady epoch (s) | Steady speedup | Steady wait % | Steady GPU % | Lebih cepat dari sequential (total) | break_even_epochs |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
    for _, r in sum_b.iterrows():
        be_str = "n/a" if pd.isna(r["break_even_epochs"]) else ("inf" if math.isinf(float(r["break_even_epochs"])) else f"{float(r['break_even_epochs']):.2f}")
        lines.append(
            f"| {r['workload']} | {r['config_label']} | {_fmt(r['startup_mean_sec'])} | {_fmt(r['epoch1_mean_sec'])} | "
            f"{_fmt(r['steady_epoch_mean_sec'])} | {_fmt(r['steady_speedup'])} | {_fmt(r['steady_wait_percent'])} | "
            f"{_fmt(r['steady_gpu_util_mean'])} | {r['faster_than_seq_note']} | {be_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def generate_auto_report_md(
    cfg: ExperimentConfig,
    env_info: dict[str, Any],
    dataset_stats: dict[str, Any],
    batch_equiv: dict[str, Any],
    sum_a: pd.DataFrame,
    sum_b: pd.DataFrame,
    best_cfg: pd.DataFrame,
    stats_tables: dict[str, pd.DataFrame],
    df_heavy_step: pd.DataFrame | None = None,
    df_gil: pd.DataFrame | None = None,
    df_persist: pd.DataFrame | None = None,
) -> str:
    lines: list[str] = []
    lines.append("# Laporan Analisis Otomatis — Benchmark Paralelisme Pipeline Data Deep Learning")
    lines.append(f"\n**Run ID:** `{cfg.run_id}` · **Mode:** `{cfg.mode.upper()}` · **Dataset:** Microsoft Cats vs Dogs (JPEG Disk-Based)\n")

    # 1. Ringkasan Eksekutif
    lines.append("## 1. Ringkasan Eksekutif\n")
    lines.append("| Skenario | Workload | Konfigurasi Tercepat | Waktu (s) | Speedup |")
    lines.append("| --- | --- | --- | ---: | ---: |")
    for _, r in best_cfg.iterrows():
        lines.append(
            f"| {r['scenario']} | {r['workload']} | {r['best_config']} | {_fmt(r['time_sec'])} | {_fmt(r['speedup'])}× |"
        )
    lines.append("")

    # 2. Lingkungan & Dataset
    lines.append("## 2. Lingkungan Perangkat & Validasi Dataset\n")
    lines.append(f"- **OS:** {env_info['os']} (`multiprocessing` start method: `{env_info['multiprocessing_start_method']}`)")
    lines.append(f"- **CPU:** {env_info['cpu_model']} ({env_info['cpu_physical_cores']} core fisik / {env_info['cpu_logical_cores']} logical)")
    lines.append(f"- **RAM:** {env_info['ram_total_gb']} GB (tersedia saat mulai: {env_info['ram_available_gb']} GB)")
    lines.append(f"- **GPU:** {env_info['gpu_name']} ({env_info['gpu_total_vram_gb']} GB VRAM, CUDA `{env_info['cuda_version']}`)")
    lines.append(f"- **Python / PyTorch:** Python {env_info['python_version']} (GIL aktif: `{env_info['gil_enabled']}`) · PyTorch `{env_info['torch_version']}`")
    lines.append(f"- **Power Plan:** `{env_info['windows_power_plan']}` (plugged: `{env_info['power_plugged']}`)")
    if dataset_stats:
        lines.append(
            f"- **Validasi Dataset:** Ditemukan {dataset_stats.get('total_discovered', 0):,} file, "
            f"**{dataset_stats.get('total_valid', 0):,} valid**, **{dataset_stats.get('total_invalid', 0):,} korup dibuang** "
            f"(resolusi lebar {dataset_stats.get('width_min')}–{dataset_stats.get('width_max')} px, "
            f"median {dataset_stats.get('width_median')}×{dataset_stats.get('height_median')} px)."
        )
    lines.append(
        f"- **Subset Benchmark:** {cfg.train_samples:,} gambar latih, {cfg.test_samples:,} gambar uji, "
        f"resolusi target `{cfg.image_size}×{cfg.image_size}`, batch size `{cfg.batch_size}`, `{cfg.epochs}` epoch, `{cfg.num_repeats}` pengulangan."
    )
    lines.append(
        f"- **Verifikasi Kesetaraan Batch:** `passed={batch_equiv.get('passed')}` "
        f"(Threading max abs diff: `{batch_equiv.get('threading_max_abs_diff', 0):.2e}`, "
        f"Multiprocessing max abs diff: `{batch_equiv.get('multiprocessing_max_abs_diff', 0):.2e}`).\n"
    )

    # 3. Ringkasan Tabel Hasil
    lines.append("## 3. Ringkasan Tabel Pengukuran\n")
    lines.append(generate_summary_tables_md(sum_a, sum_b))

    # 4. Analisis Bottleneck & Konsep Sistem Operasi
    lines.append("## 4. Analisis Bottleneck & Konsep Sistem Operasi\n")
    lines.append(
        "1. **Disk I/O, JPEG Decode, dan Augmentasi CPU:** Berbeda dari dataset kecil yang sepenuhnya berada di RAM, "
        "Microsoft Cats vs Dogs membaca file JPEG beresolusi variatif langsung dari storage, melakukan decode warna ke RGB, "
        "lalu melakukan transformasi (`LIGHT` vs `HEAVY`)."
    )
    lines.append(
        "2. **Pengaruh Python GIL pada Multithreading:** Pada CPython dengan GIL aktif, thread berbagi ruang memori yang sama "
        "dan berbiaya pembuatan rendah, tetapi operasi Python/transformasi tertentu tertahan oleh perebutan GIL sehingga scaling "
        "multithreading sering tertinggal dibanding multiprocessing saat beban CPU tinggi."
    )
    lines.append(
        "3. **Overhead `spawn` pada Windows Multiprocessing:** Di Windows, setiap worker process dibuat melalui `spawn` "
        "(memulai ulang interpreter Python dan mengimpor modul PyTorch). Hal ini terlihat jelas dari lonjakan `cold_start_sec` "
        "dan `startup_mean_sec` pada Epoch 1. Karena itu, pada training singkat (sedikit epoch) dengan beban `LIGHT`, "
        "multiprocessing bisa lebih lambat secara total meski jauh lebih cepat pada epoch *steady state*."
    )
    lines.append(
        "4. **Trade-off Memori RAM:** Setiap worker process memiliki salinan ruang alamat sendiri, sehingga puncak RSS RAM "
        "process-tree meningkat signifikan seiring bertambahnya jumlah worker proses dibanding Sequential maupun Threading."
    )
    lines.append(
        "5. **Data Wait vs Komputasi Model (GPU Starvation):** Metrik `steady_wait_percent` menunjukkan berapa persen waktu "
        "epoch yang habis hanya untuk menunggu batch berikutnya dari CPU/disk. Menurunkan waktu tunggu data memungkinkan GPU "
        "bekerja lebih optimal.\n"
    )

    # 5. Micro-experiments
    if df_heavy_step is not None and not df_heavy_step.empty:
        lines.append("## 5. Hasil Micro-Experiments\n")
        lines.append("### 5.1 Profil Langkah Transformasi HEAVY\n")
        lines.append("| Tahapan | Rata-rata (ms) | ± SD (ms) | Kontribusi (%) |")
        lines.append("| --- | ---: | ---: | ---: |")
        for _, r in df_heavy_step.iterrows():
            lines.append(f"| {r['step']} | {r['mean_ms']:.3f} | {r['sd_ms']:.3f} | {r['share_percent']:.1f}% |")
        lines.append("")

    if df_gil is not None and not df_gil.empty:
        lines.append("### 5.2 Eksperimen Kontrol GIL\n")
        lines.append("| Tipe Tugas | Metode | Workers | Waktu (s) | Speedup |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for _, r in df_gil.iterrows():
            lines.append(f"| {r['task_type']} | {r['method']} | {int(r['workers'])} | {r['time_sec']:.3f} | {r['speedup']:.2f}× |")
        lines.append("")

    if df_persist is not None and not df_persist.empty:
        lines.append("### 5.3 Ablasi `persistent_workers` pada Windows `spawn`\n")
        lines.append("| Workers | `persistent_workers` | Epoch 1 First Batch (s) | Epoch 2 First Batch (s) | Total 2 Epoch (s) |")
        lines.append("| ---: | --- | ---: | ---: | ---: |")
        for _, r in df_persist.iterrows():
            lines.append(
                f"| {int(r['workers'])} | `{r['persistent_workers']}` | {r['epoch1_first_batch_sec']:.3f} | "
                f"{r['epoch2_first_batch_sec']:.3f} | {r['total_2epochs_sec']:.3f} |"
            )
        lines.append("")

    # 6. Uji Statistik
    welch_df = stats_tables.get("statistics_welch_vs_sequential")
    if welch_df is not None and not welch_df.empty:
        lines.append("## 6. Ringkasan Uji Statistik (Welch t-test vs Sequential)\n")
        lines.append("| Skenario | Workload | Metode | Workers | Speedup | p-value | Signifikan (α=0.05) |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | --- |")
        for _, r in welch_df.iterrows():
            p_str = f"{r['p_value']:.4g}" if pd.notna(r["p_value"]) else "n/a"
            lines.append(
                f"| {r['scenario']} | {r['workload']} | {r['method']} | {int(r['workers'])} | "
                f"{r['speedup']:.2f}× | {p_str} | {'Ya' if r['significant'] else 'Tidak'} |"
            )
        lines.append("")

    lines.append("## 7. Kesimpulan Praktis\n")
    lines.append(
        "- Penambahan worker (thread maupun process) **tidak selalu otomatis mempercepat waktu total**.\n"
        "- Pada beban preprocessing berat (`HEAVY`) dan training multi-epoch, **Multiprocessing** dengan `persistent_workers=True` "
        "memberikan percepatan tertinggi karena mampu melewati batas GIL untuk decode & augmentasi CPU.\n"
        "- Pada beban ringan (`LIGHT`) dengan durasi sangat singkat, overhead `spawn` Windows membuat `Sequential` atau jumlah "
        "worker kecil lebih efisien secara waktu total hingga melewati titik *break-even epoch*."
    )
    return "\n".join(lines) + "\n"


def generate_readme_md(
    cfg: ExperimentConfig,
    env_info: dict[str, Any],
    dataset_stats: dict[str, Any],
    best_cfg: pd.DataFrame,
    sum_b: pd.DataFrame,
) -> str:
    best_a_heavy = best_cfg[(best_cfg["scenario"].str.startswith("A")) & (best_cfg["workload"] == "HEAVY")]
    headline_sp = f"{float(best_a_heavy['speedup'].iloc[0]):.2f}×" if not best_a_heavy.empty else "signifikan"
    headline_cfg = str(best_a_heavy["best_config"].iloc[0]) if not best_a_heavy.empty else "Multiprocessing"

    lines = [
        "# Benchmark Paralelisme pada Pipeline Data Deep Learning",
        "",
        "### Studi Kasus Dataset Microsoft Cats vs Dogs (JPEG Disk-Based)",
        "",
        "**Sequential · Multithreading · Multiprocessing**",
        "",
        "Microsoft Cats vs Dogs / PyTorch / Standalone `.py` + Jupyter Notebook / Studi Kasus Windows",
        "",
        "[Buka notebook](deep_learning_parallelism_benchmark.ipynb) · [Laporan analisis](results/auto_report.md) · [Tabel hasil](results/summary_tables.md) · [Semua grafik](results/figures)",
        "",
        "Apakah menambah thread atau proses selalu membuat training lebih cepat? Proyek tugas Sistem Operasi ini menguji "
        "pertanyaan tersebut melalui pengukuran pipeline data (disk I/O, JPEG decode, resize, augmentasi) dan pelatihan CNN "
        "pada dataset **Microsoft Cats vs Dogs**. Fokusnya adalah hubungan antara paralelisme, overhead proses (`spawn` Windows), "
        "GIL, pemakaian RAM, dan waktu tunggu GPU.",
        "",
        f"> **Temuan utama (Run `{cfg.run_id}`, mode `{cfg.mode.upper()}`):** konfigurasi tercepat pada pipeline `HEAVY` "
        f"adalah **{headline_cfg}** dengan speedup **{headline_sp}** terhadap Sequential. Jumlah worker terbaik sangat "
        "bergantung pada profil beban kerja (`LIGHT` vs `HEAVY`) serta durasi epoch training.",
        "",
        "![Perbandingan waktu pipeline LIGHT dan HEAVY untuk sequential, threading, dan multiprocessing](results/figures/chart1a_time_vs_workers_pipeline.png)",
        "",
        "## Navigasi",
        "",
        "- [Desain eksperimen](#desain-eksperimen)",
        "- [Dataset dan preprocessing](#dataset-dan-preprocessing)",
        "- [Hasil utama](#hasil-utama)",
        "- [Cara menjalankan](#cara-menjalankan)",
        "- [Struktur repositori](#struktur-repositori)",
        "- [Lingkungan dan batas interpretasi](#lingkungan-dan-batas-interpretasi)",
        "",
        "## Desain eksperimen",
        "",
        "| Komponen | Rancangan |",
        "| --- | --- |",
        "| Eksperimen A | Pipeline data tanpa model; mengukur *cold start* dan **steady state** setelah warm-up |",
        "| Eksperimen B | Training `SmallBinaryCNN` end-to-end; melaporkan total training dan epoch steady state secara terpisah |",
        "| Sequential | Baseline tanpa worker tambahan (`SequentialBatchLoader`) |",
        "| Multithreading | `ThreadPoolExecutor` melalui `ThreadedBatchLoader` |",
        "| Multiprocessing | PyTorch `DataLoader` dengan worker proses (`spawn` + `persistent_workers=True`) |",
        "| Profil beban | **LIGHT** dan **HEAVY** |",
        "| Metrik | Waktu, throughput, speedup, efisiensi, CPU %, busy cores, RAM RSS, GPU %, VRAM, dan waktu tunggu data |",
        "| Kontrol | Manifest dataset tetap, batch size, model, optimizer, seed, `OPENBLAS_NUM_THREADS=1`, dan pengacakan urutan per blok |",
        "",
        "## Dataset dan preprocessing",
        "",
        f"Dataset **Microsoft Cats vs Dogs** berisi gambar JPEG beresolusi variatif untuk klasifikasi biner (Cat vs Dog). "
        f"Dari pemindaian awal ditemukan **{dataset_stats.get('total_valid', 0):,} gambar valid** "
        f"({dataset_stats.get('total_invalid', 0):,} file korup dibuang). Run ini menggunakan **{cfg.train_samples:,} gambar latih** "
        f"dan **{cfg.test_samples:,} gambar uji**, resolusi target **{cfg.image_size} × {cfg.image_size}**, batch size **{cfg.batch_size}**.",
        "",
        "![Contoh gambar dataset Microsoft Cats vs Dogs](results/figures/00_catsdogs_examples.png)",
        "",
        "| Profil | Tahapan preprocessing |",
        "| --- | --- |",
        f"| LIGHT | `Disk Read + JPEG Decode` → `Resize({cfg.image_size}×{cfg.image_size})` → `ToTensor` → `Normalize` |",
        f"| HEAVY | `Disk Read + JPEG Decode` → `RandomResizedCrop({cfg.image_size})` → `RandomHorizontalFlip` → `ColorJitter` → `GaussianBlur` → `ToTensor` → `Normalize` |",
        "",
        "<details>",
        "<summary>Lihat contoh augmentasi HEAVY</summary>",
        "",
        "![Contoh gambar setelah augmentasi HEAVY](results/figures/01_heavy_augmentation_examples.png)",
        "",
        "</details>",
        "",
        "## Hasil utama",
        "",
        "| Skenario | Profil | Konfigurasi tercepat | Waktu (s) | Speedup |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for _, r in best_cfg.iterrows():
        lines.append(f"| {r['scenario']} | {r['workload']} | {r['best_config']} | {_fmt(r['time_sec'])} | {_fmt(r['speedup'])}× |")

    lines.extend(
        [
            "",
            "### Waktu training total",
            "",
            "![Waktu training total termasuk cold start](results/figures/chart1b_time_vs_workers_training.png)",
            "",
            "### Performa setelah worker siap (steady state)",
            "",
            "![Waktu per epoch training setelah cold start terlewati](results/figures/chart1c_steady_epoch_time_training.png)",
            "",
            "## Cara menjalankan",
            "",
            "```powershell",
            "# 1. Siapkan environment & validasi dataset Microsoft Cats vs Dogs",
            r".\.venv\Scripts\python.exe dl_parallel_utils.py prepare --raw-dir I:\model_os\data\PetImages",
            "",
            "# 2. Jalankan seluruh benchmark (mode quick atau full)",
            r".\.venv\Scripts\python.exe -u dl_parallel_utils.py benchmark --mode quick",
            "",
            "# 3. Atau buka notebook untuk melihat seluruh hasil, tabel, dan grafik",
            r".\.venv\Scripts\python.exe -m jupyterlab deep_learning_parallelism_benchmark.ipynb",
            "```",
            "",
            "## Struktur repositori",
            "",
            "```text",
            "cats-vs-dogs-parallel-benchmark/",
            "├── README.md",
            "├── .gitignore",
            "├── deep_learning_parallelism_benchmark.ipynb # Eksperimen, visualisasi, dan analisis",
            "├── dl_parallel_utils.py                      # Dataset, loader, model, monitoring, benchmark & report",
            "├── data/                                     # Manifest lokal; tidak masuk Git",
            "└── results/",
            "    ├── auto_report.md                        # Analisis dan kesimpulan otomatis",
            "    ├── summary_tables.md                     # Ringkasan tabel hasil",
            "    ├── environment.json                      # Spesifikasi hardware & library",
            "    ├── experiment_config.json                # Konfigurasi run tersimpan",
            "    ├── data_pipeline_results.csv             # Data mentah Eksperimen A",
            "    ├── training_results.csv                  # Data mentah per epoch Eksperimen B",
            "    ├── training_runs.csv                     # Ringkasan per run Eksperimen B",
            "    ├── *_resource_timeseries.csv             # Sampel monitoring CPU/RAM/GPU",
            "    ├── summary_*.csv                         # Agregasi pengukuran",
            "    ├── statistics_*.csv                      # Uji statistik (CI 95%, Welch, omnibus)",
            "    └── figures/                              # 23 grafik PNG hasil eksperimen",
            "```",
            "",
            "## Lingkungan dan batas interpretasi",
            "",
            "| Komponen | Lingkungan run tersimpan |",
            "| --- | --- |",
            f"| OS | {env_info['os']}; multiprocessing `{env_info['multiprocessing_start_method']}` |",
            f"| CPU | {env_info['cpu_model']} — {env_info['cpu_physical_cores']} core fisik / {env_info['cpu_logical_cores']} logical |",
            f"| RAM | {env_info['ram_total_gb']} GB |",
            f"| GPU | {env_info['gpu_name']} — {env_info['gpu_total_vram_gb']} GB VRAM |",
            f"| Python | {env_info['python_version']}, {env_info['python_implementation']} (GIL aktif: `{env_info['gil_enabled']}`) |",
            f"| PyTorch / torchvision | {env_info['torch_version']} / {env_info['torchvision_version']} |",
            f"| CUDA | {env_info['cuda_version']} |",
            f"| Model / optimizer | `SmallBinaryCNN`, AdamW; learning rate {cfg.learning_rate} |",
            f"| Seed | {cfg.seed} |",
            "",
        ]
    )
    return "\n".join(lines)

# ============================================================================
# Section: prepare_dataset.py
# ============================================================================

"""Validate, clean, and split the Microsoft Cats vs Dogs JPEG dataset.

Features:
- Auto-discovers Cat/Dog folders under `--raw-dir` (works with PetImages/Cat & Dog,
  Kaggle extracts, or nested zip extractions).
- Optionally extracts a downloaded `.zip` archive first (`--zip-path`).
- Verifies every JPEG via PIL (open -> verify -> reopen -> convert('RGB')) and
  records all corrupt/0-byte/unreadable files in `data/manifests/invalid_files.csv`.
- Produces deterministic stratified train/test manifests (`train.csv`, `test.csv`)
  and `dataset_stats.json`.
- Supports `--create-synthetic N` to generate a realistic variable-resolution JPEG
  test dataset for end-to-end smoke testing before the real dataset is downloaded.
"""


import argparse
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CAT_FOLDER_NAMES = {"cat", "cats"}
DOG_FOLDER_NAMES = {"dog", "dogs"}


def extract_zip_if_needed(zip_path: Path, dest_dir: Path) -> None:
    print(f"[prepare] Extracting {zip_path} -> {dest_dir} ...")
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    print("[prepare] Extraction complete.")


def create_synthetic_dataset(raw_dir: Path, num_per_class: int = 200, seed: int = 42) -> None:
    """Create a synthetic variable-resolution JPEG Cats vs Dogs dataset (+2 corrupt files)."""
    rng = np.random.default_rng(seed)
    cat_dir = raw_dir / "PetImages" / "Cat"
    dog_dir = raw_dir / "PetImages" / "Dog"
    cat_dir.mkdir(parents=True, exist_ok=True)
    dog_dir.mkdir(parents=True, exist_ok=True)

    resolutions = [(200, 180), (320, 240), (400, 300), (500, 375), (256, 256)]
    for cls_name, cls_dir, base_rgb in [
        ("Cat", cat_dir, (190, 120, 80)),
        ("Dog", dog_dir, (80, 130, 195)),
    ]:
        for idx in range(num_per_class):
            w, h = resolutions[idx % len(resolutions)]
            noise = rng.integers(-35, 36, size=(h, w, 3), dtype=np.int16)
            arr = np.clip(np.array(base_rgb, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr, mode="RGB")
            draw = ImageDraw.Draw(img)
            cx, cy = w // 2, h // 2
            r = min(w, h) // 4
            if cls_name == "Cat":
                draw.polygon([(cx - r, cy + r), (cx, cy - r), (cx + r, cy + r)], fill=(245, 220, 180))
            else:
                draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=(180, 220, 245))
            img.save(cls_dir / f"{idx}.jpg", format="JPEG", quality=88)

    # Inject 2 synthetic corrupt files to verify cleaning logic
    (cat_dir / "corrupt_zero.jpg").write_bytes(b"")
    (dog_dir / "corrupt_garbage.jpg").write_bytes(b"not-a-valid-jpeg-header")
    print(
        f"[prepare] Created synthetic dataset at {raw_dir / 'PetImages'} "
        f"({num_per_class} Cat + {num_per_class} Dog + 2 corrupt files)."
    )


def discover_class_files(raw_dir: Path) -> list[tuple[Path, int, str]]:
    """Find image files in Cat/Dog directories under raw_dir."""
    records: list[tuple[Path, int, str]] = []
    for path in raw_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parent_name = path.parent.name.lower()
        if parent_name in CAT_FOLDER_NAMES:
            records.append((path, 0, "Cat"))
        elif parent_name in DOG_FOLDER_NAMES:
            records.append((path, 1, "Dog"))
    records.sort(key=lambda item: str(item[0]).lower())
    return records


def validate_image(path: Path) -> tuple[bool, dict | str]:
    """Validate that a file is a non-empty, readable image convertible to RGB."""
    try:
        size_bytes = path.stat().st_size
        if size_bytes == 0:
            return False, "zero_byte_file"
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            width, height = img.size
            orig_mode = img.mode
            orig_format = img.format or "UNKNOWN"
            if width <= 0 or height <= 0:
                return False, f"invalid_dimensions_{width}x{height}"
            rgb = img.convert("RGB")
            rgb.load()
        return True, {
            "width": int(width),
            "height": int(height),
            "orig_mode": str(orig_mode),
            "orig_format": str(orig_format),
            "file_size_bytes": int(size_bytes),
        }
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def prepare_manifests(
    raw_dir: Path,
    manifest_dir: Path,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> dict:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    discovered = discover_class_files(raw_dir)
    if not discovered:
        raise FileNotFoundError(
            f"Tidak ditemukan folder Cat/Dog berisi gambar di {raw_dir}. "
            "Pastikan dataset Cats vs Dogs sudah diekstrak ke dalam folder tersebut."
        )

    print(f"[prepare] Found {len(discovered):,} candidate image files. Validating...")
    valid_rows: list[dict] = []
    invalid_rows: list[dict] = []
    mode_counts: Counter[str] = Counter()

    for idx, (path, label, class_name) in enumerate(discovered, start=1):
        ok, info = validate_image(path)
        if ok and isinstance(info, dict):
            mode_counts[info["orig_mode"]] += 1
            valid_rows.append(
                {
                    "filepath": str(path.resolve()),
                    "label": label,
                    "class_name": class_name,
                    **info,
                }
            )
        else:
            invalid_rows.append(
                {
                    "filepath": str(path.resolve()),
                    "label": label,
                    "class_name": class_name,
                    "reason": str(info),
                }
            )
        if idx % 2500 == 0 or idx == len(discovered):
            print(
                f"  validated {idx:,}/{len(discovered):,} "
                f"(valid={len(valid_rows):,}, invalid={len(invalid_rows):,})"
            )

    valid_df = pd.DataFrame(valid_rows)
    invalid_df = pd.DataFrame(invalid_rows)

    # Stratified deterministic split
    rng = random.Random(seed)
    train_indices: list[int] = []
    test_indices: list[int] = []
    for label_val in sorted(valid_df["label"].unique()):
        cls_idx = valid_df.index[valid_df["label"] == label_val].tolist()
        rng.shuffle(cls_idx)
        n_test = max(1, int(round(len(cls_idx) * test_ratio)))
        test_indices.extend(cls_idx[:n_test])
        train_indices.extend(cls_idx[n_test:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    train_df = valid_df.loc[train_indices].reset_index(drop=True)
    test_df = valid_df.loc[test_indices].reset_index(drop=True)

    train_path = manifest_dir / "train.csv"
    test_path = manifest_dir / "test.csv"
    invalid_path = manifest_dir / "invalid_files.csv"
    stats_path = manifest_dir / "dataset_stats.json"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    invalid_df.to_csv(invalid_path, index=False)

    stats = {
        "raw_dir": str(raw_dir.resolve()),
        "seed": seed,
        "test_ratio": test_ratio,
        "total_discovered": len(discovered),
        "total_valid": len(valid_df),
        "total_invalid": len(invalid_df),
        "train_count": len(train_df),
        "test_count": len(test_df),
        "class_distribution_valid": valid_df["class_name"].value_counts().to_dict(),
        "class_distribution_train": train_df["class_name"].value_counts().to_dict(),
        "class_distribution_test": test_df["class_name"].value_counts().to_dict(),
        "original_color_modes": dict(mode_counts),
        "width_min": int(valid_df["width"].min()),
        "width_median": float(valid_df["width"].median()),
        "width_max": int(valid_df["width"].max()),
        "height_min": int(valid_df["height"].min()),
        "height_median": float(valid_df["height"].median()),
        "height_max": int(valid_df["height"].max()),
        "avg_file_size_kb": round(float(valid_df["file_size_bytes"].mean() / 1024.0), 2),
        "total_size_mb": round(float(valid_df["file_size_bytes"].sum() / (1024.0 * 1024.0)), 2),
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(
        f"[prepare] Done! Valid={len(valid_df):,}, Corrupt/Removed={len(invalid_df):,}, "
        f"Train={len(train_df):,}, Test={len(test_df):,}"
    )
    print(f"[prepare] Manifests saved to {manifest_dir}")
    return stats




# ============================================================================
# Unified CLI entrypoint (prepare | benchmark)
# ============================================================================

def run_full_benchmark_cli(args) -> None:
    results_dir = args.results_dir
    figures_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train_manifest = args.manifest_dir / "train.csv"
    test_manifest = args.manifest_dir / "test.csv"
    stats_json = args.manifest_dir / "dataset_stats.json"
    if not train_manifest.exists() or not test_manifest.exists():
        raise FileNotFoundError(
            f"Manifest tidak ditemukan di {args.manifest_dir}. Jalankan subcommand `prepare` terlebih dahulu."
        )

    dataset_stats = json.loads(stats_json.read_text(encoding="utf-8")) if stats_json.exists() else {}
    cfg = ExperimentConfig.from_mode(
        args.mode,
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        epochs=args.epochs,
        num_repeats=args.repeats,
        train_num_repeats=args.repeats,
        batch_size=args.batch_size,
        image_size=args.image_size,
        force_cpu=args.force_cpu,
        run_micro_experiments=not args.skip_micro,
    )
    power_info = configure_windows_power_policy()
    pd.DataFrame([power_info]).to_csv(results_dir / "windows_power_policy.csv", index=False)
    env_info = collect_environment_info()
    (results_dir / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")
    (results_dir / "experiment_config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    batch_equiv = verify_batch_equivalence(train_manifest, image_size=cfg.image_size, batch_size=min(16, cfg.batch_size))
    (results_dir / "batch_equivalence.json").write_text(json.dumps(batch_equiv, indent=2), encoding="utf-8")

    df_heavy_step = df_gil = df_persist = None
    if not args.skip_benchmark and cfg.run_micro_experiments:
        df_heavy_step = run_heavy_step_profile(train_manifest, cfg)
        df_heavy_step.to_csv(results_dir / "heavy_transform_step_profile.csv", index=False)
        run_preprocessing_cost(train_manifest, cfg).to_csv(results_dir / "preprocessing_cost.csv", index=False)
        df_gil = run_gil_control_experiment(cfg)
        df_gil.to_csv(results_dir / "gil_control_results.csv", index=False)
        df_persist = run_persistent_workers_ablation(train_manifest, cfg)
        df_persist.to_csv(results_dir / "persistent_workers_ablation.csv", index=False)
    else:
        if (results_dir / "heavy_transform_step_profile.csv").exists():
            df_heavy_step = pd.read_csv(results_dir / "heavy_transform_step_profile.csv")
        if (results_dir / "gil_control_results.csv").exists():
            df_gil = pd.read_csv(results_dir / "gil_control_results.csv")
        if (results_dir / "persistent_workers_ablation.csv").exists():
            df_persist = pd.read_csv(results_dir / "persistent_workers_ablation.csv")

    if not args.skip_benchmark:
        df_a, ts_a = run_data_pipeline_benchmark(train_manifest, cfg)
        df_a.to_csv(results_dir / "data_pipeline_results.csv", index=False)
        ts_a.to_csv(results_dir / "data_pipeline_resource_timeseries.csv", index=False)
        df_b_epochs, df_b_runs, ts_b = run_training_benchmark(train_manifest, test_manifest, cfg)
        df_b_epochs.to_csv(results_dir / "training_results.csv", index=False)
        df_b_runs.to_csv(results_dir / "training_runs.csv", index=False)
        ts_b.to_csv(results_dir / "training_resource_timeseries.csv", index=False)
    else:
        df_a = pd.read_csv(results_dir / "data_pipeline_results.csv")
        ts_a = pd.read_csv(results_dir / "data_pipeline_resource_timeseries.csv")
        df_b_runs = pd.read_csv(results_dir / "training_runs.csv")
        ts_b = pd.read_csv(results_dir / "training_resource_timeseries.csv")

    sum_a = summarize_pipeline(df_a)
    sum_b = summarize_training(df_b_runs)
    best_cfg = compute_best_configurations(sum_a, sum_b)
    stats_tables = compute_statistics(df_a, df_b_runs, alpha=cfg.analysis_thresholds["significance_alpha"])
    sum_a.to_csv(results_dir / "summary_data_pipeline.csv", index=False)
    sum_b.to_csv(results_dir / "summary_training.csv", index=False)
    best_cfg.to_csv(results_dir / "best_configurations.csv", index=False)
    for name, st_df in stats_tables.items():
        st_df.to_csv(results_dir / f"{name}.csv", index=False)

    generate_all_charts(train_manifest, cfg.image_size, figures_dir, sum_a, sum_b, ts_a, ts_b, df_heavy_step, df_gil)
    (results_dir / "summary_tables.md").write_text(generate_summary_tables_md(sum_a, sum_b), encoding="utf-8")
    (results_dir / "auto_report.md").write_text(
        generate_auto_report_md(
            cfg, env_info, dataset_stats, batch_equiv, sum_a, sum_b, best_cfg, stats_tables, df_heavy_step, df_gil, df_persist
        ),
        encoding="utf-8",
    )
    (PROJECT_ROOT / "README.md").write_text(generate_readme_md(cfg, env_info, dataset_stats, best_cfg, sum_b), encoding="utf-8")
    print(f"[DONE] All outputs saved to {results_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cats vs Dogs Parallelism Benchmark CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Validate JPEGs and create train/test manifests")
    p_prep.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    p_prep.add_argument("--zip-path", type=Path, default=None)
    p_prep.add_argument("--manifest-dir", type=Path, default=MANIFEST_DIR)
    p_prep.add_argument("--test-ratio", type=float, default=0.2)
    p_prep.add_argument("--seed", type=int, default=42)

    p_bench = sub.add_parser("benchmark", help="Run Experiment A, B, micro-experiments, charts & reports")
    p_bench.add_argument("--mode", choices=["smoke", "quick", "full"], default="quick")
    p_bench.add_argument("--manifest-dir", type=Path, default=MANIFEST_DIR)
    p_bench.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p_bench.add_argument("--train-samples", type=int, default=None)
    p_bench.add_argument("--test-samples", type=int, default=None)
    p_bench.add_argument("--epochs", type=int, default=None)
    p_bench.add_argument("--repeats", type=int, default=None)
    p_bench.add_argument("--batch-size", type=int, default=None)
    p_bench.add_argument("--image-size", type=int, default=None)
    p_bench.add_argument("--force-cpu", action="store_true")
    p_bench.add_argument("--skip-micro", action="store_true")
    p_bench.add_argument("--skip-benchmark", action="store_true")

    args = parser.parse_args()
    if args.command == "prepare":
        if args.zip_path is not None:
            extract_zip_if_needed(args.zip_path, args.raw_dir)
        prepare_manifests(args.raw_dir, args.manifest_dir, test_ratio=args.test_ratio, seed=args.seed)
    else:
        run_full_benchmark_cli(args)


if __name__ == "__main__":
    main()
