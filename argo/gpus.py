"""The GPUs ARGO runs on. ``ARGO_GPUS`` names them for every process that uses a GPU: COLMAP, FoundationStereo, the
refinement, Material Palette and Isaac Sim. It holds comma-separated ids as ``nvidia-smi`` numbers them (e.g. ``0,1``) and
is read from the environment, else from ``.env``. Without it the processes follow ``CUDA_VISIBLE_DEVICES``, and with
neither they use every GPU of the machine. ``ARGO_ISAAC_GPUS`` names the GPUs of Isaac Sim alone and ``ARGO_STEREO_GPUS``
those of FoundationStereo alone. Whatever the choice, Isaac Sim keeps an OpenGL context of a few MiB on the machine's
first GPU.

Standard library only: Isaac's Python imports this module before ``SimulationApp``."""
import os

from argo.env import setting


def ids(name: str, value: str) -> list:
    """The GPU ids of a setting's value. A ValueError names the setting when they are not distinct numbers."""
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts or not all(p.isdigit() for p in parts) or len(set(parts)) != len(parts):
        raise ValueError(f"{name}={value!r}: expected distinct GPU ids separated by commas, e.g. 0,1")
    return [int(p) for p in parts]


def limit_cuda(gpus: list) -> None:
    """CUDA in this process and the ones it starts sees only ``gpus``, numbered as ``nvidia-smi`` does."""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)


def assign() -> list | None:
    """Apply ``ARGO_GPUS`` to this process and the ones it starts, before any of them touches a GPU. Returns the ids, or
    None when the setting is absent (the processes then follow ``CUDA_VISIBLE_DEVICES`` as they find it)."""
    value = setting("ARGO_GPUS")
    if value is None:
        return None
    gpus = ids("ARGO_GPUS", value)
    os.environ["ARGO_GPUS"] = ",".join(str(g) for g in gpus)
    limit_cuda(gpus)
    return gpus


def isaac_gpus() -> list | None:
    """The GPUs Isaac Sim may use: ``ARGO_ISAAC_GPUS``, else ``ARGO_GPUS``, else the ids of ``CUDA_VISIBLE_DEVICES``. None
    means Isaac Sim's default. A ``CUDA_VISIBLE_DEVICES`` that is not a list of ids (GPU UUIDs) restricts CUDA alone."""
    for name in ("ARGO_ISAAC_GPUS", "ARGO_GPUS"):
        value = setting(name)
        if value is not None:
            return ids(name, value)
    try:
        return ids("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    except ValueError:
        return None


def isaac_config(config: dict) -> dict:
    """``config`` for ``SimulationApp`` restricted to ``isaac_gpus()``. The renderer runs on the one GPU, or on all of them
    in multi-GPU mode. CUDA (the physics, the denoiser) is limited to the same GPUs."""
    gpus = isaac_gpus()
    if gpus is None:
        return dict(config)
    limit_cuda(gpus)
    extra = list(config.get("extra_args", []))
    if len(gpus) > 1:
        extra.append("--/renderer/multiGpu/activeGpus=" + ",".join(str(g) for g in gpus))
    return dict(config, active_gpu=gpus[0], physics_gpu=0, multi_gpu=len(gpus) > 1, max_gpu_count=len(gpus), extra_args=extra)
