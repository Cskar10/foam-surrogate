"""S2's members: PhysicsNeMo's Transolver at the prereg's size, trained on one case a step (its
sampled box cells and every face of its section) with a checkpoint after every epoch, and its
prediction at every point of a case. Needs the [ml] extra (PyTorch and PhysicsNeMo).

A step takes one training case: ``recipe.cells`` of its box cells drawn uniformly without
replacement, and every face. The loss is the mean squared error of the cells' scaled u, v, p and
nut plus ``s2.SURFACE_WEIGHT`` times that of the faces' scaled p and wall shear stress, each
point judged on its own outputs only. Adam under PyTorch's one-cycle schedule, peaking at
``recipe.lr``, takes a step per case; an epoch takes every training case once, in an order drawn
afresh. A member is seeded with its number: ``torch.manual_seed`` for its initial weights, and a
generator of its own for the order and the cells, which a checkpoint keeps, so that a run stopped
and resumed ends as one run straight through.
"""

# torch annotates some of its own functions only in part (manual_seed, Tensor.backward,
# Optimizer.step, the learning-rate schedulers), which a strict type check reports at every call.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import contextlib
import ctypes
import math
import os
import re
import time
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

# Deterministic cuBLAS needs its workspace fixed before CUDA starts.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from physicsnemo.models.transolver import Transolver  # noqa: E402

from foam_surrogate import s2, solution  # noqa: E402

Array = s2.Array

#: The paper's AirfRANS model (prereg.md, "The surrogates"): 8 blocks, width 256, 8 heads and 32
#: slices, and an MLP ratio of 2.
SIZE: dict[str, int] = {
    "n_layers": 8,
    "n_hidden": 256,
    "n_head": 8,
    "slice_num": 32,
    "mlp_ratio": 2,
}
OUTPUTS = len(s2.CELL_OUTPUTS) + len(s2.WALL_OUTPUTS)
CHECKPOINT = "checkpoint.pt"
MEMBER = "member.pt"


def transolver(size: Mapping[str, int] = SIZE) -> Transolver:
    """PhysicsNeMo's Transolver for an unstructured set of points: the position as its embedding,
    the features as its inputs, and the cells' and the faces' outputs, PyTorch's own layers."""
    return Transolver(
        functional_dim=len(s2.FEATURES),
        out_dim=OUTPUTS,
        embedding_dim=2,
        n_layers=size["n_layers"],
        n_hidden=size["n_hidden"],
        n_head=size["n_head"],
        slice_num=size["slice_num"],
        mlp_ratio=size["mlp_ratio"],
        use_te=False,
    )


@dataclass(frozen=True, eq=False)
class Sample:
    """One case as S2 is trained on it, scaled: each point's position and features (cells first,
    then faces), the cells' targets and the faces'."""

    name: str
    x: torch.Tensor
    cells: torch.Tensor
    faces: torch.Tensor

    @property
    def n_cells(self) -> int:
        return int(self.cells.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])


def forward(net: Transolver, x: torch.Tensor) -> torch.Tensor:
    """The outputs (points, 7) at the points x (points, 9): position, then features."""
    return net(x[None, :, 2:], embedding=x[None, :, :2])[0]


def loss(
    out: torch.Tensor, cells: torch.Tensor, faces: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The step's loss, with its cells' and faces' parts: ``out`` holds the cells' rows, then the
    faces'; a cell is judged on u, v, p and nut, a face on p and the shear's x and y."""
    m = cells.shape[0]
    if out.shape != (m + faces.shape[0], OUTPUTS):
        raise ValueError(f"{tuple(out.shape)} outputs for {m} cells and {faces.shape[0]} faces")
    on_cells = torch.mean((out[:m, : len(s2.CELL_OUTPUTS)] - cells) ** 2)
    on_faces = torch.mean((out[m:, len(s2.CELL_OUTPUTS) :] - faces) ** 2)
    return on_cells + s2.SURFACE_WEIGHT * on_faces, on_cells, on_faces


#: The CUDA driver's context flag by which the CPU waits for the GPU blocked on a synchronisation
#: primitive, not spinning (``CU_CTX_SCHED_BLOCKING_SYNC``).
BLOCKING_SYNC = 0x04


def _driver(name: str, *args: Any) -> None:
    status = getattr(ctypes.CDLL("libcuda.so.1"), name)(*args)
    if status != 0:
        raise RuntimeError(f"the CUDA driver's {name} returned {status}")


def _context(device: torch.device) -> tuple[ctypes.c_int, int]:
    """The CUDA driver's handle of ``device``, which must name its index, and its primary
    context's flags."""
    index = cast(int | None, device.index)
    if index is None:
        raise ValueError(f"{device}: name the GPU's index")
    handle, flags, active = ctypes.c_int(), ctypes.c_uint(), ctypes.c_int()
    _driver("cuInit", 0)
    _driver("cuDeviceGet", ctypes.byref(handle), index)
    _driver("cuDevicePrimaryCtxGetState", handle, ctypes.byref(flags), ctypes.byref(active))
    return handle, flags.value


def settle(device: torch.device) -> None:
    """Run S2 with one CPU thread for PyTorch and, on the GPU, the CPU waiting for it blocked,
    not spinning: about half a core busy beside the GPU instead of three, and the same results
    (prereg.md, 4 December). Called before anything has used the GPU; the context's other flags
    are kept."""
    torch.set_num_threads(1)
    if device.type == "cuda":
        handle, flags = _context(device)
        _driver("cuDevicePrimaryCtxSetFlags_v2", handle, (flags & ~0x07) | BLOCKING_SYNC)


def sync(device: torch.device) -> int | None:
    """How the CPU waits for ``device``: its primary context's scheduling flags
    (``BLOCKING_SYNC`` once ``settle`` has run); None off the GPU."""
    if device.type != "cuda":
        return None
    return _context(device)[1] & 0x07


def driver(device: torch.device) -> str | None:
    """The NVIDIA driver's version on the GPU, as its kernel module gives it; None off it."""
    if device.type != "cuda":
        return None
    found = re.search(r"\s(\d+\.\d+(?:\.\d+)?)\s", Path("/proc/driver/nvidia/version").read_text())
    if found is None:
        raise RuntimeError("no NVIDIA driver version in /proc/driver/nvidia/version")
    return found.group(1)


@contextlib.contextmanager
def tf32(enabled: bool) -> Generator[None]:
    """TensorFloat-32 products on the GPU, or none, for the duration."""
    before = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = enabled
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before


def autocast(precision: str, device: torch.device) -> torch.autocast:
    if precision not in s2.PRECISIONS:
        raise ValueError(f"no precision {precision!r}: {', '.join(s2.PRECISIONS)}")
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16")


@dataclass(frozen=True)
class Trained:
    """A member's file and its history: each epoch's mean loss (and its cells' and faces' parts)
    over its steps, and its seconds."""

    path: Path
    history: list[dict[str, float]] = field(default_factory=list[dict[str, float]])

    @property
    def finite(self) -> bool:
        """Whether its loss stayed finite: a member stops after an epoch whose loss is not."""
        return bool(self.history) and math.isfinite(self.history[-1]["loss"])


def _fsync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def durable(part: Path, path: Path) -> None:
    """``part``, written in full, put in ``path``'s place: its bytes on the disk before its name,
    and its name there before this returns, so that a crash of the machine leaves one whole file
    or the other."""
    _fsync(part)
    os.replace(part, path)
    _fsync(path.parent)


def _save(path: Path, payload: dict[str, Any]) -> None:
    part = path.with_name(path.name + ".part")
    torch.save(payload, part)
    durable(part, path)


def identity(
    recipe: s2.Recipe,
    member: int,
    cases: Sequence[str],
    size: Mapping[str, int] = SIZE,
    run: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """What a member's checkpoint and file say it is: its recipe, number, size, training cases in
    order, and the run that trains it (the caller's: its code, data and machine, say)."""
    return {
        "recipe": recipe._asdict(),
        "member": member,
        "size": dict(size),
        "cases": list(cases),
        "run": dict(run or {}),
    }


def _read(path: Path, about: Mapping[str, Any], what: str) -> dict[str, Any]:
    # Read onto the CPU: a generator's state must stay there, and the model's and the
    # optimiser's states are copied onto their parameters' device as they load.
    saved = cast(dict[str, Any], torch.load(path, map_location="cpu", weights_only=False))
    if {key: saved.get(key) for key in about} != dict(about):
        raise ValueError(f"{path}: a {what} of another recipe, number, size, set of cases or run")
    return saved


def verify(folder: Path, about: Mapping[str, Any]) -> None:
    """Refuse ``folder``'s checkpoint and member, where it has them, unless they are ``about``'s."""
    for name, what in ((CHECKPOINT, "checkpoint"), (MEMBER, "member")):
        if (folder / name).exists():
            _read(folder / name, about, what)


def finished(folder: Path, about: Mapping[str, Any]) -> Trained | None:
    """The finished member in ``folder``; None if there is none. Refused unless it is ``about``'s
    and its history is a whole run's: its epochs numbered 1 to n, and either n the recipe's epochs
    with every loss finite, or every loss but the last finite (a member that stopped there)."""
    final = folder / MEMBER
    if not final.exists():
        return None
    history: list[dict[str, float]] = _read(final, about, "member")["history"]
    epochs = int(about["recipe"]["epochs"])
    losses = [float(entry["loss"]) for entry in history]
    numbered = [entry["epoch"] for entry in history] == list(range(1, len(history) + 1))
    whole = len(losses) == epochs and all(math.isfinite(loss) for loss in losses)
    stopped = (
        0 < len(losses) <= epochs
        and all(math.isfinite(loss) for loss in losses[:-1])
        and not math.isfinite(losses[-1])
    )
    if not (numbered and (whole or stopped)):
        raise ValueError(f"{final}: not a whole run's member ({len(losses)} of {epochs} epochs)")
    return Trained(final, history)


def train(
    recipe: s2.Recipe,
    member: int,
    samples: Sequence[Sample],
    folder: Path,
    *,
    size: Mapping[str, int] = SIZE,
    device: torch.device | None = None,
    stop_after: int | None = None,
    log: Any = None,
    run: Mapping[str, Any] | None = None,
) -> Trained | None:
    """Train member ``member`` of ``recipe`` on ``samples`` in ``folder``, from its checkpoint if
    it has one; or read it back if it is there already. A checkpoint or member is refused unless
    its ``identity`` is this one's, ``run`` included. With ``stop_after`` it stops after that many
    epochs, keeping its checkpoint, and returns None."""
    device = device or torch.device("cpu")
    torch.use_deterministic_algorithms(True)
    folder.mkdir(parents=True, exist_ok=True)
    about = identity(recipe, member, [s.name for s in samples], size, run)
    final = folder / MEMBER
    done = finished(folder, about)
    if done is not None:
        return done
    torch.manual_seed(member)
    net = transolver(size).to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=recipe.lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=recipe.lr, total_steps=recipe.epochs * len(samples)
    )
    generator = torch.Generator().manual_seed(member)
    history: list[dict[str, float]] = []
    checkpoint = folder / CHECKPOINT
    if checkpoint.exists():
        saved = _read(checkpoint, about, "checkpoint")
        net.load_state_dict(saved["state"])
        optimiser.load_state_dict(saved["optimiser"])
        schedule.load_state_dict(saved["schedule"])
        generator.set_state(saved["generator"])
        history = saved["history"]
    with tf32(recipe.precision == "tf32"):
        while len(history) < recipe.epochs:
            start = time.perf_counter()
            net.train()
            totals = torch.zeros(3, dtype=torch.float64, device=device)
            order = cast(list[int], torch.randperm(len(samples), generator=generator).tolist())
            for k in order:
                sample = samples[k]
                pick = torch.randperm(sample.n_cells, generator=generator)[: recipe.cells]
                faces = torch.arange(sample.n_cells, sample.n_cells + sample.n_faces)
                rows = torch.cat([pick, faces]).to(device)
                with autocast(recipe.precision, device):
                    out = forward(net, sample.x[rows])
                total, on_cells, on_faces = loss(
                    out.float(), sample.cells[rows[: pick.numel()]], sample.faces
                )
                optimiser.zero_grad(set_to_none=True)
                total.backward()
                optimiser.step()
                schedule.step()
                totals += torch.stack(
                    [total.detach(), on_cells.detach(), on_faces.detach()]
                ).double()
            means = cast(list[float], (totals / len(samples)).tolist())
            history.append(
                {
                    "epoch": len(history) + 1,
                    "loss": means[0],
                    "cells": means[1],
                    "faces": means[2],
                    "seconds": time.perf_counter() - start,
                }
            )
            if log is not None:
                log(history[-1])
            if not math.isfinite(means[0]) or len(history) == recipe.epochs:
                break
            _save(
                checkpoint,
                {
                    **about,
                    "state": net.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "schedule": schedule.state_dict(),
                    "generator": generator.get_state(),
                    "history": history,
                },
            )
            if stop_after is not None and len(history) >= stop_after:
                return None
    _save(final, {**about, "state": net.state_dict(), "history": history})
    checkpoint.unlink(missing_ok=True)
    return Trained(final, history)


def load(
    path: Path, size: Mapping[str, int] = SIZE, device: torch.device | None = None
) -> Transolver:
    """A trained member, read back from its file, with PyTorch's deterministic algorithms on, as
    in training."""
    torch.use_deterministic_algorithms(True)
    saved = torch.load(path, map_location=device or "cpu", weights_only=False)
    if saved["size"] != dict(size):
        raise ValueError(f"{path}: a member of size {saved['size']}, not {dict(size)}")
    net = transolver(size).to(device or torch.device("cpu"))
    net.load_state_dict(saved["state"])
    net.eval()
    return net


@dataclass(frozen=True, eq=False)
class Prediction:
    """A member's prediction for a case, in the outputs' own units: u, v, p and nut at each box
    cell (cells, 4); p and the wall shear stress's x and y at each face (faces, 3); and its latent,
    the mean over the points of the features the last block passes to its output layer."""

    cells: Array
    faces: Array
    latent: Array


def given(
    found: s2.Points, scalings: s2.Scalings, device: torch.device | None = None
) -> torch.Tensor:
    """A case's points as a member is given them, from its grid and set-up alone: ``s2.inputs``
    scaled by ``Scalings.given``, the one path for training, validation and every prediction."""
    return to_tensor(scalings.given(s2.inputs(found)), device)


def predict(
    net: Transolver, x: torch.Tensor, n_cells: int, scalings: s2.Scalings, precision: str
) -> Prediction:
    """The member's prediction at every point of a case given as ``x`` (``given``'s), its first
    ``n_cells`` points cells and the rest faces: one pass over all of them, in the precision it
    was trained in."""
    device = next(net.parameters()).device
    captured: list[torch.Tensor] = []
    head = cast(torch.nn.Module, net.blocks[-1].ln_mlp2)

    def keep(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        captured.append(args[0].detach())

    hook = head.register_forward_pre_hook(keep)
    net.eval()
    try:
        with torch.no_grad(), tf32(precision == "tf32"), autocast(precision, device):
            out = forward(net, x.to(device))
    finally:
        hook.remove()
    values = out.double().cpu().numpy()
    n = n_cells
    if not 0 < n < values.shape[0]:
        raise ValueError(f"{n} cells among {values.shape[0]} points")
    return Prediction(
        cells=scalings.cells.undo(values[:n, : len(s2.CELL_OUTPUTS)]),
        faces=scalings.faces.undo(values[n:, len(s2.CELL_OUTPUTS) :]),
        latent=captured[0][0].double().mean(dim=0).cpu().numpy(),
    )


def lift_drag(area: Array, alpha_deg: float, faces: Array) -> tuple[float, float]:
    """Cl and Cd from the faces' predicted pressure and shear, as ``forceCoeffs`` integrates the
    CFD's (``solution.coefficients``)."""
    return solution.coefficients(area, faces[:, 0], faces[:, 1:], alpha_deg)


def to_tensor(
    values: NDArray[np.floating[Any]], device: torch.device | None = None
) -> torch.Tensor:
    """Scaled values as the float32 the members take."""
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).to(device or "cpu")
