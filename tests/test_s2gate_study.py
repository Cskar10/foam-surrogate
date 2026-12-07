"""S2's gate, its OODGuards and its fit's record (``studies/surrogates/s2gate.py``), on a made-up
S2 of five tiny members: each member's OODGuard against a rewrite of prereg.md's rule in numpy;
each member's Cl, Cd and latent for a case as the search's S2 and the members themselves give
them; and the script end to end in a throwaway pushed repository, on the CPU, with a few of the
training and validation cases. Nothing predicts a judged case. It needs the [ml] extra, which CI
does not install, so CI skips it."""

# torch annotates its own functions only in part.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

pytest.importorskip("sklearn")
torch = pytest.importorskip("torch")
pytest.importorskip("physicsnemo")

from foam_surrogate import s2, s2ensemble, s2train, scalar  # noqa: E402

STUDY = Path(__file__).resolve().parent.parent / "studies" / "surrogates"
TINY = {"n_layers": 2, "n_hidden": 16, "n_head": 2, "slice_num": 4, "mlp_ratio": 2}

#: The prereg's OODGuard: the 10 nearest training latents, 1.5 times the 99th percentile.
NEAREST = 10
SENSITIVITY = 1.5


def unit(values: np.ndarray) -> np.ndarray:
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


def threshold(latents: np.ndarray) -> float:
    """prereg.md's threshold for one member, in numpy: 1.5 times the 99th percentile (linear) of
    each training latent's mean distance to its 10 nearest others, all at unit length."""
    store = unit(latents)
    apart = np.linalg.norm(store[:, None, :] - store[None, :, :], axis=2)
    np.fill_diagonal(apart, np.inf)  # a latent is not one of its own nearest others
    own = np.sort(apart, axis=1)[:, :NEAREST].mean(axis=1)
    return SENSITIVITY * float(np.percentile(own, 99))


def score(latents: np.ndarray, latent: np.ndarray) -> float:
    """prereg.md's score of a case for one member: its mean distance to the 10 nearest training
    latents, all at unit length."""
    return float(np.sort(np.linalg.norm(unit(latents) - unit(latent), axis=1))[:NEAREST].mean())


def made_up_latents() -> np.ndarray:
    """Five members' latents of 40 training cases: each member's its own scale and centre, so
    that a distance not taken at unit length, or the members' rules swapped, show."""
    rng = np.random.default_rng(7)
    out: list[np.ndarray] = []
    for member in range(5):
        centre = rng.normal(size=256) * (1.0 + member)
        out.append(centre + rng.normal(size=(40, 256)) * (0.5 + 0.3 * member))
    return np.array(out)


def test_each_member_s_oodguard_is_prereg_s_rule_and_a_case_is_flagged_on_the_members_mean(
    tmp_path: Path,
):
    latents = made_up_latents()
    guards = s2ensemble.Guards.fill(latents)
    expected = np.array([threshold(member) for member in latents])
    # The guard holds its latents in float32: its distances agree to about 1e-7.
    assert guards.thresholds() == pytest.approx(expected, rel=1e-5)
    rng = np.random.default_rng(11)
    near = latents[:, 3] + rng.normal(size=(5, 256)) * 0.01  # by a training case, each member
    far = rng.normal(size=(5, 256)) * 9.0  # nowhere near
    # One member far, the others near: that member alone is over its own threshold, and the
    # members' mean is not over the mean of their thresholds.
    one = near.copy()
    one[2] = far[2]
    for case, flagged in ((near, False), (far, True), (one, False)):
        expected_score = float(np.mean([score(m, c) for m, c in zip(latents, case, strict=True)]))
        assert guards.score(case) == pytest.approx(expected_score, rel=1e-5)
        assert guards.flags(guards.score(case)) is flagged
    assert score(latents[2], one[2]) > expected[2]  # the case that sets one member apart
    # Flagged above the mean of the thresholds, not at it, nor above their median.
    mean = float(np.mean(guards.thresholds()))
    assert not guards.flags(mean) and guards.flags(float(np.nextafter(mean, np.inf)))
    assert abs(mean - float(np.median(expected))) > 1e-3 * mean
    between = (mean + float(np.median(expected))) / 2.0
    assert guards.flags(between) is (between > mean)
    # Written and read back, by the SHA-256 of the file's bytes.
    path = tmp_path / "guards-S2.pt"
    guards.save(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    again = s2ensemble.Guards.load(path, digest)
    assert np.array_equal(again.thresholds(), guards.thresholds())
    assert again.score(far) == guards.score(far)
    with pytest.raises(ValueError, match="guards-S2.pt: not the file its record names"):
        s2ensemble.Guards.load(path, "0" * 64)
    # Nor read back as guards of other settings than these.
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(s2ensemble, "GUARD", {"knn_k": 5, "sensitivity": 1.5})
        with pytest.raises(ValueError, match="guards-S2.pt: guards of"):
            s2ensemble.Guards.load(path, digest)


def script() -> ModuleType:
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))  # the script imports fit.py, search.py and s2fit.py
    spec = importlib.util.spec_from_file_location("surrogates_s2gate", STUDY / "s2gate.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


SCALING = s2.Scalings(
    inputs=s2.Standard(
        np.array([0.6, 0.0, 0.2, 0.98, 0.07, 6.5, 0.0, 0.0, 0.003]),
        np.array([1.4, 0.8, 0.4, 0.03, 0.08, 0.14, 0.05, 0.05, 0.05]),
    ),
    cells=s2.Standard(np.array([0.9, 0.02, 0.05, 1e-4]), np.array([0.3, 0.1, 0.4, 2e-4])),
    faces=s2.Standard(np.array([-0.2, 0.003, 0.0]), np.array([0.6, 0.003, 0.001])),
)
BOX, PRECISION = "airfrans", "bf16"
RECIPE = {"box": BOX, "cells": 32768, "epochs": 400, "lr": 0.001, "precision": PRECISION}
#: The made-up search's and members' cost, as their records keep it.
SEARCH_COST = {"attempts": 1, "cpu_seconds": 1000.5, "wall_seconds": 400.0, "gpu_seconds": 400.0}
MEMBERS_COST = {
    "attempts": 2,
    "cpu_seconds": 3000.25,
    "wall_seconds": 6000.0,
    "gpu_seconds": 6000.0,
}


#: The cache's identity, as the search's record and the members' run name it.
CACHE = "c" * 64


def made_up_members(folder: Path, recorded: Path, train: list[str], validation: list[str]) -> None:
    """S2's members as ``s2fit.py members`` leaves them, made up: five tiny members, each with its
    own initial weights, ``members.json`` and ``run.json``, trained on the cases ``train``; and the
    search's record (``recorded``) they were trained from, which chose the recipe ``base``."""
    searched = {"recipe": RECIPE, "size": TINY, "cost": SEARCH_COST, "cache": CACHE}
    searched |= {"chosen": "base", "candidates": {"base": {"scaling": SCALING.to_json()}}}
    searched |= {"cases": {"train": train, "validation": validation}}
    recorded.write_text(json.dumps(searched))
    entries: list[dict[str, Any]] = []
    for m in range(s2.MEMBERS):
        torch.manual_seed(m)
        path = folder / f"member-{m}" / s2train.MEMBER
        path.parent.mkdir(parents=True)
        torch.save({"size": TINY, "state": s2train.transolver(TINY).state_dict()}, path)
        entries.append(
            {
                "member": m,
                "file": f"member-{m}/{s2train.MEMBER}",
                "sha256": digest(path),
                "finite": True,
                "epochs": 400,
            }
        )
    identity = {"code": {"commit": "e" * 40, "modified": False}, "environment": {"gpu": "made-up"}}
    identity |= {"cache": CACHE, "search": digest(recorded)}
    trained = {"recipe": RECIPE, "members": entries, "scaling": SCALING.to_json()}
    (folder / "members.json").write_text(json.dumps(trained | identity | {"cost": MEMBERS_COST}))
    run = {"cases": {"train": train}, "size": TINY, "recipe": RECIPE, "members": s2.MEMBERS}
    (folder / "run.json").write_text(json.dumps(run | identity))


def by_members(
    rows: list[dict[str, str]], folder: Path, cases: ModuleType
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each member's Cl and Cd and its latent for each case of ``rows``, from the members'
    files themselves: the case's grid as the training script builds it, its points and inputs,
    and each member's prediction at the faces integrated."""
    nets = [s2train.load(folder / f"member-{m}" / s2train.MEMBER, TINY) for m in range(5)]
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for row in rows:
        case = cases.FIELDS.case_of(row)
        found = s2.points(cases.grid_of(row), case.alpha_deg, case.reynolds, s2.BOXES[BOX])
        x = s2train.given(found, SCALING)
        coefficients: list[tuple[float, float]] = []
        latents: list[np.ndarray] = []
        for net in nets:
            predicted = s2train.predict(net, x, found.n_cells, SCALING, PRECISION)
            coefficients.append(s2train.lift_drag(found.area, case.alpha_deg, predicted.faces))
            latents.append(predicted.latent)
        out.append((np.array(coefficients), np.array(latents)))
    return out


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)
    return done.stdout.strip()


IDENTITY = (
    "-c",
    "user.name=test",
    "-c",
    "user.email=test@example.com",
    "-c",
    "commit.gpgsign=false",
)


def pushed_repository(path: Path) -> Path:
    """A made-up repository with one commit, pushed (in origin/main)."""
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    (path / "README.md").write_text("made up\n")
    git(path, "add", "-A")
    git(path, *IDENTITY, "commit", "-q", "--no-verify", "-m", "x")
    git(path, "update-ref", "refs/remotes/origin/main", "HEAD")
    return path


class Gate:
    """A made-up S2's gate run: its script, its training and validation cases (the first 12 and
    3 of the real ones, the validation cases' Cl and Cd of record set beside S2's own mean so that
    two of three pass the tolerance on each), its members, its repository and its outputs'
    folder; S2 on the CPU, on a coarser grid than the fine one, for time."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.module = module = script()
        self.cases = module.s2fit  # the training script, whose case path the gate takes
        monkeypatch.setattr(self.cases, "MULTIPLIER", 1)
        train, validation = module.fit.read()
        self.train = train[:12]
        self.validation = [dict(row) for row in validation[:3]]
        self.members = tmp_path / "members"
        self.recorded = tmp_path / "search-S2.json"
        names = [[row["name"] for row in rows] for rows in (self.train, self.validation)]
        made_up_members(self.members, self.recorded, *names)
        self.found = by_members(self.train + self.validation, self.members, self.cases)
        for k, row in enumerate(self.validation):
            cl, cd = self.found[len(self.train) + k][0].mean(axis=0)
            # Lift off by 0.002, 0.009 and 0.03 (fails); drag by 1%, 10% (fails) and 1.5%.
            row["Cl_fine"] = repr(float(cl) + (0.002, -0.009, 0.03)[k])
            row["Cd_fine"] = repr(float(cd) * (1.0 + (0.01, 0.1, -0.015)[k]))
            row["flagged"] = ("False", "True", "False")[k]
        # The guards' sensitivity lowered from 1.5, so that they flag some of the three
        # validation cases and not others (prereg.md's 1.5 is checked on its own, above).
        monkeypatch.setattr(s2ensemble, "SENSITIVITY", 0.55)
        monkeypatch.setattr(s2ensemble, "GUARD", {"knn_k": 10, "sensitivity": 0.55})
        self.repo = pushed_repository(tmp_path / "repo")
        self.out = tmp_path / "out"
        self.out.mkdir()

        def read() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
            return self.train, self.validation

        def gpu() -> Any:
            return torch.device("cpu")  # the GPU's stand-in

        monkeypatch.setattr(module.fit, "read", read)
        monkeypatch.setattr(module, "gpu", gpu)
        monkeypatch.setattr(module, "REPO", self.repo)
        monkeypatch.setattr(module, "HERE", self.out)
        monkeypatch.setattr(module, "MEMBERS", self.members)
        monkeypatch.setattr(module, "RECORDED", self.recorded)


def test_s2_s_gate_guards_and_fit_record_are_its_members_on_the_training_and_validation_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run = Gate(tmp_path, monkeypatch)
    run.module.main()
    out, train, validation = run.out, run.train, run.validation
    assert sorted(p.name for p in out.iterdir()) == sorted(run.module.OUTPUTS)
    members = np.array([run.found[len(train) + k][0] for k in range(len(validation))])
    mean, sigma = members.mean(axis=1), members.std(axis=1, ddof=1)
    # d: the mean distance from each validation case's scaled inputs to its 5 nearest training
    # cases', each input scaled to [0, 1] by its training range.
    raw, raw_validation = scalar.inputs(train), scalar.inputs(validation)
    low, high = raw.min(axis=0), raw.max(axis=0)
    scaled, scaled_validation = (raw - low) / (high - low), (raw_validation - low) / (high - low)
    apart = np.linalg.norm(scaled_validation[:, None, :] - scaled[None, :, :], axis=2)
    d = np.sort(apart, axis=1)[:, :5].mean(axis=1)
    # Each member's guard, filled with its latents of the 12 training cases.
    latents = np.stack([run.found[k][1] for k in range(len(train))], axis=1)
    guards = s2ensemble.Guards.fill(latents)
    scores = [guards.score(run.found[len(train) + k][1]) for k in range(len(validation))]
    with (out / "validation-S2.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [row["name"] for row in rows] == [row["name"] for row in validation]
    for k, row in enumerate(rows):
        assert row["flagged"] == validation[k]["flagged"]
        for q, quantity in enumerate(("Cl", "Cd")):
            for m in range(5):
                assert float(row[f"{quantity}_member_{m}"]) == members[k, m, q]
            assert float(row[quantity]) == pytest.approx(mean[k, q], rel=1e-12)
            assert float(row[f"{quantity}_sigma"]) == pytest.approx(sigma[k, q], rel=1e-12)
        assert float(row["d"]) == pytest.approx(d[k], rel=1e-12)
        assert float(row["ood_score"]) == pytest.approx(scores[k], rel=1e-12)
        assert row["ood_flag"] == str(guards.flags(scores[k]))
    # The gate, from the predictions that do not fail: two of three on each quantity, not the
    # same two.
    gates = json.loads((out / "gate-S2.json").read_text())["S2"]
    unflagged = np.array([True, False, True])
    for q, quantity in enumerate(("Cl", "Cd")):
        kept = np.array([True, True, False]) if quantity == "Cl" else np.array([True, False, True])
        s95 = float(np.percentile(sigma[kept, q], 95))
        d95 = float(np.percentile(d[kept], 95))
        found = gates[quantity]
        assert found["gate"]["sigma_95"] == pytest.approx(s95, rel=1e-12)
        assert found["gate"]["d_95"] == pytest.approx(d95, rel=1e-12)
        g = np.maximum(sigma[:, q] / s95, d / d95)
        for part, mask in (("all", np.ones(3, dtype=bool)), ("unflagged", unflagged)):
            assert found[part] == {
                "cases": int(mask.sum()),
                "failing": int((~kept & mask).sum()),
                "flagged": int(((g > 1.0) & mask).sum()),
                "flagged_by_sigma": int(((sigma[:, q] > s95) & mask).sum()),
                "flagged_by_d": int(((d > d95) & mask).sum()),
            }
    flags = np.array([guards.flags(score) for score in scores])
    assert 0 < flags.sum() < 3  # the guards flag some of the three validation cases, not all
    assert gates["OODGuard"] == {
        "all": {"cases": 3, "flagged": int(flags.sum())},
        "unflagged": {"cases": 2, "flagged": int(flags[unflagged].sum())},
    }
    # The fit's record: what the search, timing and numbers read of it, and how it was made.
    record = json.loads((out / "fits-S2.json").read_text())
    trained = json.loads((run.members / "members.json").read_text())
    assert record["members"] == [
        {key: entry[key] for key in ("member", "file", "sha256")} for entry in trained["members"]
    ]
    assert (record["recipe"], record["size"]) == (RECIPE, TINY)
    assert record["scaling"] == SCALING.to_json()
    assert record["search"] == {
        "file": "studies/surrogates/search-S2.json",
        "sha256": digest(run.recorded),
    }
    assert record["trained"] == {
        "commit": "e" * 40,
        "members.json": digest(run.members / "members.json"),
        "run.json": digest(run.members / "run.json"),
    }
    path = out / "guards-S2.pt"
    assert record["guards"]["file"] == "studies/surrogates/guards-S2.pt"
    assert record["guards"]["sha256"] == digest(path)
    assert record["guards"]["thresholds"] == [float(v) for v in guards.thresholds()]
    assert record["guards"]["threshold"] == pytest.approx(float(np.mean(guards.thresholds())))
    assert record["guards"]["constructor"] == (
        "OODGuard(buffer_size=12, geometry_embed_dim=16, knn_k=10, sensitivity=0.55)"
    )
    again = s2ensemble.Guards.load(path, record["guards"]["sha256"])
    assert np.array_equal(again.thresholds(), guards.thresholds())
    # The break-even's cost: the recipe search's and the members' CPU and GPU seconds.
    assert record["cost"]["S2_cpu_seconds"] == 1000.5 + 3000.25
    assert record["cost"]["S2_gpu_seconds"] == 400.0 + 6000.0
    assert record["code"] == {"commit": git(run.repo, "rev-parse", "HEAD"), "modified": False}
    # And the record reads back as S2, as the search and the timing read it.
    again_s2 = s2ensemble.load(run.members, record, torch.device("cpu"))
    case = run.cases.FIELDS.case_of(validation[0])
    found = s2.points(run.cases.grid_of(validation[0]), case.alpha_deg, case.reynolds, again_s2.box)
    assert np.array_equal(again_s2.coefficients(found, case.alpha_deg), members[0])
    words = (out / "summary-S2.md").read_text()
    assert (
        f"| Cl | {gates['Cl']['gate']['sigma_95']:.3g} | {gates['Cl']['gate']['d_95']:.3g} |"
        in words
    )
    assert f"It flags {int(flags.sum())} of the 3 validation cases" in words


def rewrite(path: Path, change: dict[str, Any]) -> None:
    """A JSON file with ``change`` applied: each key a path of keys and list indices, joined by
    dots."""
    found = json.loads(path.read_text())
    for key, value in change.items():
        *parents, last = key.split(".")
        node: Any = found
        for part in parents:
            node = node[int(part)] if part.isdigit() else node[part]
        node[int(last) if last.isdigit() else last] = value
    path.write_text(json.dumps(found))


@pytest.mark.parametrize(
    ("file", "change", "message"),
    [
        ("members.json", {"members.3.finite": False}, "member 3: 400 epochs, finite False"),
        ("members.json", {"members.1.epochs": 399}, "member 1: 399 epochs, finite True"),
        ("members.json", {"members.4.member": 3}, r"members.json names members \[0, 1, 2, 3, 3\]"),
        ("members.json", {"search": "0" * 64}, "the members were not trained from search-S2.json"),
        ("run.json", {"search": "0" * 64}, "the members were not trained from search-S2.json"),
        ("members.json", {"recipe.lr": 0.0003}, "the members' recipe is not the one search-S2"),
        ("run.json", {"recipe.box": "wide"}, "the members' recipe is not the one search-S2"),
        # Both records of the members' run agree with each other, and not with the search's.
        ("members.json run.json", {"recipe.lr": 0.0003}, "the members' recipe is not the one"),
        ("run.json", {"size.n_hidden": 32}, "the members' size is not the one search-S2.json"),
        ("members.json", {"members.2.sha256": "0" * 64}, "member-2/member.pt: not the file its"),
        # Trained on other cases or another cache than the search's, or as part of a run.
        ("run.json", {"cases.train": []}, "the members were not trained on the training cases"),
        ("members.json run.json", {"cache": "0" * 64}, "not trained on the cache search-S2"),
        ("run.json", {"members": 4}, "a run of 4 members, not 5"),
        ("members.json run.json", {"code.modified": True}, "trained with their code modified"),
        ("members.json", {"scaling.inputs": None}, "the members' scaling is not the one search"),
        # The two records of the members' run not one run's.
        ("run.json", {"cache": "0" * 64}, "members.json and run.json are not one run's"),
        ("run.json", {"code.commit": "f" * 40}, "members.json and run.json are not one run's"),
        ("members.json", {"environment.gpu": "other"}, "members.json and run.json are not one"),
        # A member's entry naming another member's file.
        ("members.json", {"members.4.file": "member-0/member.pt"}, "member 4's file is member-0"),
    ],
)
def test_s2_s_gate_refuses_members_not_the_searched_recipe_trained_whole_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file: str, change: dict[str, Any], message: str
):
    run = Gate(tmp_path, monkeypatch)
    for name in file.split():
        rewrite(run.members / name, change)
    with pytest.raises(ValueError, match=message):
        run.module.main()
    assert list(run.out.iterdir()) == []  # neither an output nor the staging folder


def test_s2_s_gate_is_set_only_from_a_pushed_commit_with_nothing_modified_or_a_run_left_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run = Gate(tmp_path, monkeypatch)
    module = run.module

    def tripwire(*args: object) -> Any:
        raise AssertionError("S2 was read")

    monkeypatch.setattr(module, "trained", tripwire)
    (run.repo / "README.md").write_text("modified\n")
    with pytest.raises(SystemExit, match="README.md differs from the commit"):
        module.main()
    git(run.repo, "add", "-A")
    git(run.repo, *IDENTITY, "commit", "-q", "--no-verify", "-m", "y")
    with pytest.raises(SystemExit, match="HEAD is not pushed"):
        module.main()
    (run.repo / "src").mkdir()
    (run.repo / "src" / "new.py").write_text("NEW = 1\n")  # a file of the code, not in git
    git(run.repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    with pytest.raises(SystemExit, match="src/new.py is not committed"):
        module.main()
    (run.repo / "src" / "new.py").unlink()
    (run.out / f"{module.STAGING}left").mkdir()
    with pytest.raises(SystemExit, match="left by a run that was stopped or killed"):
        module.main()
    assert [p.name for p in run.out.iterdir()] == [f"{module.STAGING}left"]


def test_a_validation_prediction_that_is_not_finite_stops_s2_s_gate_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run = Gate(tmp_path, monkeypatch)
    lift_drag = s2train.lift_drag
    angle = float(run.validation[1]["alpha_deg"])  # the second validation case's, alone

    def spoilt(area: Any, alpha_deg: float, faces: Any) -> tuple[float, float]:
        cl, cd = lift_drag(area, alpha_deg, faces)
        return (math.nan, cd) if alpha_deg == angle else (cl, cd)

    assert sum(float(row["alpha_deg"]) == angle for row in run.train + run.validation) == 1
    monkeypatch.setattr(s2train, "lift_drag", spoilt)
    with pytest.raises(ValueError, match=f"{run.validation[1]['name']}: S2's validation"):
        run.module.main()
    assert list(run.out.iterdir()) == []


def test_s2_s_gate_moves_its_fit_s_record_last_and_a_move_stopped_part_way_stops_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run = Gate(tmp_path, monkeypatch)
    module = run.module
    assert module.OUTPUTS[-1] == "fits-S2.json"
    replace = module.os.replace
    moved: list[str] = []

    def stopped(source: Path, target: Path) -> None:
        if Path(target).name == "fits-S2.json":
            raise KeyboardInterrupt  # stopped before the last move
        moved.append(Path(target).name)
        replace(source, target)

    monkeypatch.setattr(module.os, "replace", stopped)
    with pytest.raises(KeyboardInterrupt):
        module.main()
    assert moved == list(module.OUTPUTS[:-1])
    left = sorted(p.name for p in run.out.iterdir())
    assert "fits-S2.json" not in left and len(left) == len(module.OUTPUTS)  # four and the staging
    monkeypatch.setattr(module.os, "replace", replace)
    with pytest.raises(SystemExit, match="left by a run that was stopped or killed"):
        module.main()


def test_a_latent_that_is_not_finite_stops_s2_s_gate_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run = Gate(tmp_path, monkeypatch)
    module = run.module
    original = module.predicted
    # A training case's latent (its guard's buffer), then a validation case's (its score): one
    # feature of one member's, infinite.
    for name in (run.train[4]["name"], run.validation[2]["name"]):

        def spoilt(ensemble: Any, row: dict[str, str], name: str = name) -> tuple[Any, Any]:
            coefficients, latents = original(ensemble, row)
            if row["name"] == name:
                latents = latents.copy()
                latents[2, 7] = math.inf
            return coefficients, latents

        monkeypatch.setattr(module, "predicted", spoilt)
        with pytest.raises(ValueError, match=f"{name}: S2's latent is not finite"):
            module.main()
        assert list(run.out.iterdir()) == []


def test_s2_s_gate_refuses_a_member_whose_file_is_another_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run = Gate(tmp_path, monkeypatch)
    # Member 4's file holds member 0's weights, and members.json names those bytes.
    first = run.members / "member-0" / s2train.MEMBER
    (run.members / "member-4" / s2train.MEMBER).write_bytes(first.read_bytes())
    rewrite(run.members / "members.json", {"members.4.sha256": digest(first)})
    with pytest.raises(ValueError, match="two members' files are the same"):
        run.module.main()
    assert list(run.out.iterdir()) == []


def test_s2_s_gate_is_set_once_by_one_process_from_the_records_it_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run = Gate(tmp_path, monkeypatch)
    module = run.module
    records = {name: (run.members / name).read_bytes() for name in ("members.json", "run.json")}
    original = module.predicted
    start = git(run.repo, "rev-parse", "HEAD")
    calls = [0]

    def changing(ensemble: Any, row: dict[str, str]) -> tuple[Any, Any]:
        # While it predicts, the members' records are rewritten and a commit is made: it keeps
        # what it checked. And it holds the folder against another run all the while.
        calls[0] += 1
        if calls[0] == 1:
            rewrite(run.members / "members.json", {"cost.cpu_seconds": 1.0})
            git(run.repo, *IDENTITY, "commit", "-q", "--no-verify", "--allow-empty", "-m", "y")
            other = os.open(run.out, os.O_RDONLY)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(other)
        return original(ensemble, row)

    monkeypatch.setattr(module, "predicted", changing)
    module.main()
    git(run.repo, "update-ref", "refs/remotes/origin/main", "HEAD")  # the later commit pushed
    record = json.loads((run.out / "fits-S2.json").read_text())
    assert record["code"] == {"commit": start, "modified": False}  # the commit it checked
    assert record["trained"]["members.json"] == hashlib.sha256(records["members.json"]).hexdigest()
    assert record["trained"]["run.json"] == hashlib.sha256(records["run.json"]).hexdigest()
    assert record["cost"]["members"] == MEMBERS_COST
    # Set once: a second start, its outputs there, is refused before anything runs.
    monkeypatch.setattr(module, "predicted", original)
    written = {p.name: p.read_bytes() for p in run.out.iterdir()}
    with pytest.raises(SystemExit, match="already: S2's gate is set once"):
        module.main()
    assert {p.name: p.read_bytes() for p in run.out.iterdir()} == written
    # And by one process at a time.
    for path in run.out.iterdir():
        path.unlink()
    held = os.open(run.out, os.O_RDONLY)
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="another process is writing here"):
            module.main()
    finally:
        os.close(held)
    assert list(run.out.iterdir()) == []


def test_s2_s_gate_refuses_training_cases_other_than_those_its_members_were_trained_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run = Gate(tmp_path, monkeypatch)
    run.train.reverse()  # the manifest's training cases, in another order than the search's
    with pytest.raises(ValueError, match="the members were not trained on the training cases"):
        run.module.main()
    assert list(run.out.iterdir()) == []


def test_s2_s_gate_will_not_start_where_any_one_of_its_outputs_is_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run = Gate(tmp_path, monkeypatch)
    for name in run.module.OUTPUTS:
        (run.out / name).write_text("made up\n")
        with pytest.raises(SystemExit, match=f"holds {name} already: S2's gate is set once"):
            run.module.main()
        assert [path.name for path in run.out.iterdir()] == [name]
        (run.out / name).unlink()
