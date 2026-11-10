"""Check the [ml] stack on the GPU: a PhysicsNeMo Transolver trains for a few steps.

The model is the size used for AirfRANS in the Transolver paper (8 blocks, width 256, 8 heads,
32 slices, MLP ratio 2). The data are synthetic: one point cloud per run with 5 input features,
2 coordinates as the embedding and 4 outputs (u, v, p and nu_t on the airfoil cases later). The
target is a smooth function of the inputs, so the loss must fall if the backward pass is right.

Prints versions, step times, peak memory and losses as JSON. Nothing machine-identifying beyond
the hardware model names: no host name, user name or path.

Usage: uv run --extra ml python scripts/gpu_check.py [--points N ...] [--out FILE]
"""

# torch annotates some of its own functions only in part (manual_seed, Tensor.backward,
# Optimizer.step, cuda.get_device_properties), which a strict type check reports at every call.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
import physicsnemo
import torch
from physicsnemo.models.transolver import Transolver

FEATURES, COORDS, OUTPUTS = 5, 2, 4


class ModelSize(TypedDict):
    n_layers: int
    n_hidden: int
    n_head: int
    slice_num: int
    mlp_ratio: int


MODEL: ModelSize = {"n_layers": 8, "n_hidden": 256, "n_head": 8, "slice_num": 32, "mlp_ratio": 2}
WARMUP, TIMED, INFERENCE = 3, 20, 20
LR = 1e-3


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def driver_version() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return "unknown"


def environment(device: torch.device) -> dict[str, Any]:
    props = cast(Any, torch.cuda.get_device_properties(device))
    return {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu": cpu_model(),
        "gpu": props.name,
        "gpu_memory_gib": round(props.total_memory / 2**30, 2),
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(device))),
        "driver": driver_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "torch_arch_list": torch.cuda.get_arch_list(),
        "physicsnemo": physicsnemo.__version__,
        "numpy": np.__version__,
    }


def synthetic_batch(
    n: int, device: torch.device, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Coordinates in a box around a unit chord, features and a smooth target."""
    xy = torch.rand(1, n, COORDS, generator=generator) * torch.tensor([2.0, 1.0])
    xy -= torch.tensor([0.5, 0.5])
    fx = torch.randn(1, n, FEATURES, generator=generator)
    x, y = xy[..., 0], xy[..., 1]
    target = torch.stack(
        [
            torch.sin(math.pi * x) * torch.cos(math.pi * y) + 0.3 * fx[..., 0],
            torch.cos(math.pi * x) * torch.sin(math.pi * y) - 0.3 * fx[..., 1],
            torch.exp(-4.0 * (x**2 + y**2)) + 0.2 * fx[..., 2] * fx[..., 3],
            torch.tanh(2.0 * y) * fx[..., 4],
        ],
        dim=-1,
    )
    return fx.to(device), xy.to(device), target.to(device)


def run(n: int, precision: str, device: torch.device) -> dict[str, Any]:
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    fx, xy, target = synthetic_batch(n, device, generator)
    model = Transolver(
        functional_dim=FEATURES, out_dim=OUTPUTS, embedding_dim=COORDS, use_te=False, **MODEL
    ).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16")

    def step() -> float:
        optimiser.zero_grad(set_to_none=True)
        with autocast:
            pred = model(fx, embedding=xy)
        loss = torch.nn.functional.mse_loss(pred.float(), target)
        loss.backward()
        optimiser.step()
        return loss.item()

    torch.cuda.reset_peak_memory_stats(device)
    losses = [step() for _ in range(WARMUP)]
    grads_finite = all(
        torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None
    )
    times_ms: list[float] = []
    for _ in range(TIMED):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        losses.append(step())
        end.record()
        torch.cuda.synchronize(device)
        times_ms.append(start.elapsed_time(end))
    train_peak = torch.cuda.max_memory_allocated(device)

    model.eval()
    infer_ms: list[float] = []
    with torch.no_grad(), autocast:
        for i in range(WARMUP + INFERENCE):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            model(fx, embedding=xy)
            end.record()
            torch.cuda.synchronize(device)
            if i >= WARMUP:
                infer_ms.append(start.elapsed_time(end))

    return {
        "points": n,
        "precision": precision,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_step_ms_median": round(statistics.median(times_ms), 2),
        "train_step_ms_min": round(min(times_ms), 2),
        "inference_ms_median": round(statistics.median(infer_ms), 2),
        "train_peak_memory_gib": round(train_peak / 2**30, 3),
        "loss_first": round(losses[0], 5),
        "loss_last": round(losses[-1], 5),
        "loss_fell": losses[-1] < losses[0],
        "grads_finite": grads_finite,
        "steps": len(losses),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--points", type=int, nargs="+", default=[32_768, 131_072])
    parser.add_argument("--out", type=Path, help="also write the JSON here")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        print("no CUDA device visible to torch", file=sys.stderr)
        return 1
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    runs = [run(n, p, device) for n in args.points for p in ("fp32", "bf16")]
    report: dict[str, Any] = {
        "check": "Transolver forward, backward and AdamW steps on synthetic point clouds",
        "model": {
            "class": "physicsnemo.models.transolver.Transolver",
            "functional_dim": FEATURES,
            "embedding_dim": COORDS,
            "out_dim": OUTPUTS,
            "use_te": False,
            **MODEL,
        },
        "steps": {"warmup": WARMUP, "timed": TIMED, "inference": INFERENCE, "lr": LR},
        "environment": environment(device),
        "runs": runs,
    }
    text = json.dumps(report, indent=2) + "\n"
    sys.stdout.write(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    ok = all(r["loss_fell"] and r["grads_finite"] for r in runs)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
