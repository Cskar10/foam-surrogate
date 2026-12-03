"""S2's members: the Transolver, its training with checkpoints and a resume, and its prediction.
These need the [ml] extra (PyTorch and PhysicsNeMo), which CI does not install, so they skip
there; they run a tiny Transolver on the CPU."""

# torch annotates its modules' methods only in part.
# pyright: reportUnknownMemberType=false, reportUnknownLambdaType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false

from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("physicsnemo")

from foam_surrogate import s2, s2train, solution  # noqa: E402
from foam_surrogate.cgrid import GridFamily, generate  # noqa: E402
from foam_surrogate.geometry import Naca4  # noqa: E402

TINY = {"n_layers": 2, "n_hidden": 16, "n_head": 2, "slice_num": 4, "mlp_ratio": 2}
CELLS, FACES = 60, 8


def made_up(cases: int = 4, seed: int = 0) -> list[Any]:
    """Cases whose scaled inputs are random and whose targets are smooth functions of them; the
    fourth input column (cos alpha) is the case's number, so a case can be told by its inputs."""
    g = torch.Generator().manual_seed(seed)
    out: list[Any] = []
    for k in range(cases):
        x = torch.randn(CELLS + FACES, 9, generator=g)
        x[:, 3] = float(k)
        c, f = x[:CELLS], x[CELLS:]
        cells = torch.stack(
            [torch.sin(c[:, 0]), torch.cos(c[:, 1]), c[:, 2] * 0.5, torch.tanh(c[:, 4])], dim=1
        )
        faces = torch.stack([torch.sin(f[:, 1]), f[:, 2] * 0.3, torch.cos(f[:, 0])], dim=1)
        out.append(s2train.Sample(name=f"case-{k}", x=x, cells=cells, faces=faces))
    return out


def recipe(**changes: Any) -> s2.Recipe:
    return s2.Recipe(box="airfrans", cells=40, epochs=3, lr=0.01, precision="tf32")._replace(
        **changes
    )


def state(path: Path) -> dict[str, Any]:
    return torch.load(path, weights_only=False)


# ---------------------------------------------------------------------------------------------
# The model


def test_the_model_is_physicsnemo_s_transolver_at_the_prereg_s_size():
    from physicsnemo.models.transolver import Transolver

    assert s2train.SIZE == {
        "n_layers": 8,
        "n_hidden": 256,
        "n_head": 8,
        "slice_num": 32,
        "mlp_ratio": 2,
    }
    torch.manual_seed(0)
    net = s2train.transolver()
    assert isinstance(net, Transolver) and len(net.blocks) == 8
    torch.manual_seed(0)
    reference = Transolver(
        functional_dim=7,
        out_dim=7,
        embedding_dim=2,
        n_layers=8,
        n_hidden=256,
        n_head=8,
        slice_num=32,
        mlp_ratio=2,
        use_te=False,
    )
    ours, theirs = net.state_dict(), reference.state_dict()
    assert ours.keys() == theirs.keys()
    assert all(torch.equal(ours[k], theirs[k]) for k in ours)


# ---------------------------------------------------------------------------------------------
# The loss


def test_the_loss_is_the_cells_mean_squared_error_plus_the_faces_each_on_its_own_outputs():
    # Two cells and one face. The cells' errors in u, v, p and nut: 1, 2, 0, 1 and 0, 0, 3, 0;
    # the face's in p and the shear: 2, 0, 1. The outputs no point is judged on are 100.
    out = torch.tensor(
        [
            [1.0, 2.0, 0.0, 1.0, 100.0, 100.0, 100.0],
            [0.0, 0.0, 3.0, 0.0, 100.0, 100.0, 100.0],
            [100.0, 100.0, 100.0, 100.0, 2.0, 0.0, 1.0],
        ]
    )
    total, cells, faces = s2train.loss(out, torch.zeros(2, 4), torch.zeros(1, 3))
    assert float(cells) == pytest.approx((1 + 4 + 0 + 1 + 0 + 0 + 9 + 0) / 8)
    assert float(faces) == pytest.approx((4 + 0 + 1) / 3)
    assert float(total) == pytest.approx(15 / 8 + 5 / 3)


# ---------------------------------------------------------------------------------------------
# Training


def test_a_member_s_loss_falls_on_made_up_cases(tmp_path: Path):
    trained = s2train.train(recipe(epochs=30), 0, made_up(), tmp_path, size=TINY)
    assert trained is not None
    losses = [epoch["loss"] for epoch in trained.history]
    assert len(losses) == 30 and losses[-1] < 0.5 * losses[0]


def cpu_bf16_backward() -> bool:
    """Whether this CPU can take a tiny Transolver's bf16 backward pass (oneDNN refuses it on
    some)."""
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = s2train.forward(s2train.transolver(TINY), torch.ones(5, 9))
        out.float().sum().backward()
    except RuntimeError:
        return False
    return True


BF16 = pytest.mark.skipif(
    not cpu_bf16_backward(), reason="this CPU has no bf16 backward; the GPU smoke run covers it"
)


@pytest.mark.parametrize("precision", ["tf32", pytest.param("bf16", marks=BF16)])
def test_a_run_stopped_after_an_epoch_and_resumed_ends_as_one_run_straight_through(
    tmp_path: Path, precision: str
):
    cases, plan = made_up(), recipe(precision=precision)
    straight = s2train.train(plan, 0, cases, tmp_path / "straight", size=TINY)
    assert straight is not None
    stopped = s2train.train(plan, 0, cases, tmp_path / "stopped", size=TINY, stop_after=1)
    assert stopped is None
    assert (tmp_path / "stopped" / "checkpoint.pt").exists()
    assert not (tmp_path / "stopped" / s2train.MEMBER).exists()
    resumed = s2train.train(plan, 0, cases, tmp_path / "stopped", size=TINY)
    assert resumed is not None
    a, b = state(straight.path)["state"], state(resumed.path)["state"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert [e["loss"] for e in straight.history] == [e["loss"] for e in resumed.history]
    # Another seed starts elsewhere.
    other = s2train.train(plan, 1, cases, tmp_path / "other", size=TINY)
    assert other is not None
    c = state(other.path)["state"]
    assert not all(torch.equal(a[k], c[k]) for k in a)


def test_member_m_starts_from_the_weights_torch_manual_seed_m_gives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    initial: list[dict[str, Any]] = []
    build = s2train.transolver

    def recording(size: Any = s2train.SIZE) -> Any:
        net = build(size)
        initial.append({k: v.clone() for k, v in net.state_dict().items()})
        return net

    monkeypatch.setattr(s2train, "transolver", recording)
    s2train.train(recipe(epochs=1), 3, made_up(), tmp_path, size=TINY)
    torch.manual_seed(3)
    expected = build(TINY).state_dict()
    assert all(torch.equal(initial[0][k], expected[k]) for k in expected)


def test_a_finished_member_is_read_back_not_trained_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    first = s2train.train(recipe(), 0, made_up(), tmp_path, size=TINY)
    assert first is not None

    def tripwire(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a finished member was trained again")

    monkeypatch.setattr(s2train, "transolver", tripwire)
    again = s2train.train(recipe(), 0, made_up(), tmp_path, size=TINY)
    assert again is not None and again.path == first.path
    assert [e["loss"] for e in again.history] == [e["loss"] for e in first.history]


def test_a_checkpoint_or_member_of_another_recipe_member_size_cases_or_run_is_refused(
    tmp_path: Path,
):
    cases = made_up()
    run = {"code": "1"}
    assert (
        s2train.train(recipe(), 0, cases, tmp_path / "a", size=TINY, stop_after=1, run=run) is None
    )
    for plan, member, size, given, own in (
        (recipe(lr=0.02), 0, TINY, cases, run),
        (recipe(), 1, TINY, cases, run),
        (recipe(), 0, {**TINY, "n_hidden": 32}, cases, run),
        (recipe(), 0, TINY, cases[::-1], run),
        (recipe(), 0, TINY, cases, {"code": "2"}),
    ):
        with pytest.raises(ValueError, match="checkpoint"):
            s2train.train(plan, member, given, tmp_path / "a", size=size, run=own)
    assert s2train.train(recipe(), 0, cases, tmp_path / "b", size=TINY, run=run) is not None
    for plan, own in ((recipe(lr=0.02), run), (recipe(), {"code": "2"})):
        with pytest.raises(ValueError, match="member"):
            s2train.train(plan, 0, cases, tmp_path / "b", size=TINY, run=own)


def test_a_finished_member_is_found_under_its_own_identity_alone(tmp_path: Path):
    cases = made_up()
    about = s2train.identity(recipe(), 0, [c.name for c in cases], TINY, {"code": "1"})
    assert s2train.finished(tmp_path, about) is None
    trained = s2train.train(recipe(), 0, cases, tmp_path, size=TINY, run={"code": "1"})
    assert s2train.finished(tmp_path, about) == trained
    with pytest.raises(ValueError, match="member"):
        s2train.finished(tmp_path, {**about, "run": {"code": "2"}})


def test_reading_a_member_back_or_loading_it_turns_on_deterministic_algorithms(tmp_path: Path):
    trained = s2train.train(recipe(epochs=1), 0, made_up(), tmp_path, size=TINY)
    assert trained is not None
    try:
        torch.use_deterministic_algorithms(False)
        s2train.train(recipe(epochs=1), 0, made_up(), tmp_path, size=TINY)
        assert torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(False)
        s2train.load(trained.path, TINY)
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(True)


def test_each_step_takes_one_case_its_sampled_cells_and_every_face_each_case_once_an_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    seen: list[tuple[int, int]] = []
    build = s2train.transolver

    class Spy(torch.nn.Module):
        def __init__(self, net: Any) -> None:
            super().__init__()
            self.net = net

        def forward(self, fx: Any, embedding: Any) -> Any:
            cases = {int(v) for v in fx[0, :, 1].tolist()}  # cos alpha: the case's number
            rows = {tuple(row) for row in fx[0].tolist()}
            assert len(rows) == fx.shape[1]  # no point twice: cells drawn without replacement
            seen.append((cases.pop() if len(cases) == 1 else -1, fx.shape[1]))
            return self.net(fx, embedding=embedding)

    monkeypatch.setattr(s2train, "transolver", lambda size=s2train.SIZE: Spy(build(size)))
    cases = made_up()
    s2train.train(recipe(cells=25, epochs=2), 0, cases, tmp_path, size=TINY)
    assert [n for _, n in seen] == [25 + FACES] * 8
    first, second = [k for k, _ in seen[:4]], [k for k, _ in seen[4:]]
    assert sorted(first) == sorted(second) == [0, 1, 2, 3]
    assert first != second  # shuffled afresh each epoch
    # More cells asked for than a case has: all of them.
    seen.clear()
    s2train.train(recipe(cells=1000, epochs=1), 0, cases, tmp_path / "all", size=TINY)
    assert [n for _, n in seen] == [CELLS + FACES] * 4


def test_a_member_whose_loss_is_not_finite_stops_and_is_recorded_so(tmp_path: Path):
    cases = made_up()
    cases[2] = s2train.Sample(
        name="bad", x=cases[2].x, cells=cases[2].cells * float("nan"), faces=cases[2].faces
    )
    trained = s2train.train(recipe(epochs=5), 0, cases, tmp_path, size=TINY)
    assert trained is not None
    assert len(trained.history) == 1 and not np.isfinite(trained.history[-1]["loss"])
    assert trained.finite is False


# ---------------------------------------------------------------------------------------------
# Prediction


def test_the_prediction_is_each_point_s_outputs_unscaled_and_the_latent_is_ln_mlp2_s_input():
    torch.manual_seed(3)
    net = s2train.transolver(TINY)
    net.eval()
    sample = made_up(1)[0]
    scaling = s2.Scalings(
        inputs=s2.Standard(np.zeros(9), np.ones(9)),
        cells=s2.Standard(np.array([0.5, -0.1, 0.0, 1e-4]), np.array([2.0, 3.0, 0.5, 1e-5])),
        faces=s2.Standard(np.array([-0.2, 1e-3, 0.0]), np.array([0.7, 2e-3, 1e-3])),
    )
    found = s2train.predict(net, sample.x, CELLS, scaling, "tf32")
    captured: list[Any] = []
    head: Any = net.blocks[-1].ln_mlp2
    hook = head.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
    with torch.no_grad():
        out = net(sample.x[None, :, 2:], embedding=sample.x[None, :, :2])[0].double().numpy()
    hook.remove()
    assert found.cells == pytest.approx(scaling.cells.undo(out[:CELLS, :4]), rel=1e-6, abs=1e-9)
    assert found.faces == pytest.approx(scaling.faces.undo(out[CELLS:, 4:]), rel=1e-6, abs=1e-9)
    latent = captured[0][0].double().mean(dim=0).numpy()
    assert found.latent.shape == (16,)
    assert found.latent == pytest.approx(latent, rel=1e-6, abs=1e-9)


def test_a_case_is_given_to_a_member_from_its_points_alone_as_s2_inputs_and_given_scale_them():
    grid = generate(Naca4(0.02, 0.4, 0.12), GridFamily(6, 4, 6, 10), 2)
    found = s2.points(grid, 4.0, 2.0e6, s2.BOXES["airfrans"])
    scaling = s2.Scalings(
        inputs=s2.Standard(np.linspace(-1.0, 1.0, 9) / 3.0, np.linspace(0.5, 2.0, 9) / 7.0),
        cells=s2.Standard(np.zeros(4), np.ones(4)),
        faces=s2.Standard(np.zeros(3), np.ones(3)),
    )
    x = s2train.given(found, scaling)
    assert x.dtype == torch.float32
    assert torch.equal(x, torch.from_numpy(scaling.given(s2.inputs(found))))


def test_lift_and_drag_are_integrated_from_the_faces_as_forcecoeffs_integrates_the_cfd_s():
    rng = np.random.default_rng(5)
    area = rng.normal(size=(FACES, 2))
    faces = np.column_stack([rng.normal(size=FACES), rng.normal(scale=1e-3, size=(FACES, 2))])
    assert s2train.lift_drag(area, 7.5, faces) == solution.coefficients(
        area, faces[:, 0], faces[:, 1:], 7.5
    )
