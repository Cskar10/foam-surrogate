"""The PALMO comparison: NASA's PALMO files read back unchanged, its sections set against this
project's, and the study's set-up."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import math
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from foam_surrogate import fields, palmo, polymesh
from foam_surrogate.cgrid import LEVELS, GridFamily, generate
from foam_surrogate.geometry import Naca4, half_thickness

STUDY = Path(__file__).resolve().parent.parent / "studies" / "palmo"
REFERENCE = STUDY / "reference"

#: PALMO's files as NASA/TM-20240014546 embeds them (extracted with ``pdfdetach -saveall``),
#: committed gzipped: the SHA-256 and size of each original, as recorded when it was extracted.
ORIGINALS = {
    "PALMO_NACA_4_series_cl.txt": (
        "0eb183fc9d6089882a6d80537da06ec100dc7382a9e8ff6fbe719f4d583d8220",
        2713803,
    ),
    "PALMO_NACA_4_series_cd.txt": (
        "f6aca706604b713c0bc70632063cd239a8ddc536cbd8987171eda0f33335f3fe",
        2689493,
    ),
    "NACA_0012_CFD.txt": (
        "00088d806d7415aadd64cd1c565dba881e505a1a7121d6607df0a168c14f371b",
        112550,
    ),
    "NACA_2412_CFD.txt": (
        "83851c44e28ab51cf03a6f5a4fc3ffe6334ed98882dce090867307b973625723",
        112551,
    ),
    "NACA_4412_CFD.txt": (
        "4de9b67b77cdfd83a9bf8fd96594c110ff271544332ac89cd1f95f39013b31f9",
        112551,
    ),
}


@pytest.mark.parametrize("name", sorted(ORIGINALS))
def test_each_palmo_file_is_committed_unchanged(name: str):
    digest, size = ORIGINALS[name]
    data = gzip.decompress((REFERENCE / f"{name}.gz").read_bytes())
    assert (hashlib.sha256(data).hexdigest(), len(data)) == (digest, size)


def test_palmo_s_tables_read_back_as_published():
    lift = palmo.read_table(REFERENCE / "PALMO_NACA_4_series_cl.txt.gz")
    drag = palmo.read_table(REFERENCE / "PALMO_NACA_4_series_cd.txt.gz")
    assert (lift.quantity, drag.quantity) == ("cl", "cd")
    # 16 sections, 8 Reynolds numbers, 10 Mach numbers and 41 angles, every point in both tables.
    assert len(lift.values) == 16 * 8 * 10 * 41
    assert lift.values.keys() == drag.values.keys()
    assert {point.airfoil for point in lift.values} == {
        *("0006", "0012", "0018", "0024", "2406", "2412", "2418", "2424"),
        *("3415", "3418", "4406", "4412", "4415", "4418", "4421", "4424"),
    }
    # Rows as the files print them.
    point = palmo.Point("0012", 4.0e6, 0.25, 4.0)
    assert (lift.values[point], drag.values[point]) == (0.415974, 0.008431)
    point = palmo.Point("4412", 4.0e6, 0.25, 8.0)
    assert (lift.values[point], drag.values[point]) == (1.103224, 0.0244)
    point = palmo.Point("0006", 75000.0, 0.25, -20.0)
    assert lift.values[point] == -0.836201


HEADER = "Airfoil, %Camber, %Thickness, Reynolds#, Mach#, Alpha, cl, ln(Reynolds#)"
SWAPPED = HEADER.replace("Reynolds#, Mach#", "Mach#, Reynolds#")


@pytest.mark.parametrize(
    "table",
    [
        f"{SWAPPED}\n12,0,12,4000000,0.25,4,0.4,15.2",  # Mach before Reynolds
        f"{HEADER}\n2412,4,12,4000000,0.25,4,0.6,15.2",  # camber 4 is not the 2412's
        f"{HEADER}\n12,0,12,4000000,0.25,4,0.4,15.2\n12,0,12,4000000,0.25,4,0.4,15.2",  # twice
        f"{HEADER}\n12,0,12,4000000,0.25,4,15.2",  # the coefficient left out: ln(Re) would shift
        f"{HEADER.replace(' cl,', ' banana,')}\n12,0,12,4000000,0.25,4,0.4,15.2",  # no quantity
        f"{HEADER}\n12,0,12,4000000,0.25,4,nan,15.2",  # not a finite number
    ],
)
def test_a_table_with_other_columns_a_wrong_section_or_a_point_twice_is_refused(
    table: str, tmp_path: Path
):
    (tmp_path / "table.txt").write_text(table + "\n")
    with pytest.raises(ValueError):
        palmo.read_table(tmp_path / "table.txt")


#: Sections laid out otherwise than PALMO's, made from its NACA 0012.
OTHERWISE: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "the other way round, ending on the lower corner": lambda xy: xy[::-1],
    "a third column": lambda xy: np.column_stack([xy, xy[:, 1]]),
    "no nose: it starts at 80% of the chord": lambda xy: xy[xy[:, 0] > 0.8],
    "upside down, the lower surface above the upper": lambda xy: xy * np.array([1.0, -1.0]),
}


@pytest.mark.parametrize("change", sorted(OTHERWISE))
def test_a_section_laid_out_otherwise_is_refused(change: str, tmp_path: Path):
    xy = np.loadtxt(io.StringIO(palmo.text(REFERENCE / "NACA_0012_CFD.txt.gz")), comments="#")
    np.savetxt(tmp_path / "section.txt", OTHERWISE[change](xy))
    with pytest.raises(ValueError):
        palmo.read_section(tmp_path / "section.txt")


def line_s_zero_lift_angle(lift_0: float, lift_4: float) -> float:
    """The README's 0-4 degree line's zero-lift angle: where the straight line through the lift
    at 0 and 4 degrees crosses zero."""
    return -4.0 * lift_0 / (lift_4 - lift_0)


@pytest.mark.parametrize(
    ("airfoil", "line", "tabulated", "thin_airfoil"),
    [("0012", -0.004, -0.004, 0.0), ("2412", -1.83, -1.79, -2.08), ("4412", -3.73, -3.56, -4.15)],
)
def test_the_zero_lift_angles_known_before_the_runs(
    airfoil: str, line: float, tabulated: float, thin_airfoil: float
):
    # PALMO's, at Re 4 million and Mach 0.25: the 0-4 degree line's, and where its tabulated
    # lift crosses zero, by a straight line between the whole degrees either side.
    lift = palmo.read_table(REFERENCE / "PALMO_NACA_4_series_cl.txt.gz").values
    curve = [lift[palmo.Point(airfoil, 4.0e6, 0.25, float(alpha))] for alpha in range(-20, 21)]
    assert line_s_zero_lift_angle(curve[20], curve[24]) == pytest.approx(line, abs=0.005)
    k = next(k for k in range(40) if curve[k] < 0.0 <= curve[k + 1])
    crossing = (k - 20) - curve[k] / (curve[k + 1] - curve[k])
    assert crossing == pytest.approx(tabulated, abs=0.005)
    # Inviscid thin-airfoil theory's, for the mean line both share: alpha_L0 = -(1/pi) times the
    # integral over theta from 0 to pi of the mean line's slope times (cos theta - 1), at
    # x = (1 - cos theta)/2 (the trapezoidal rule).
    theta = np.linspace(0.0, math.pi, 20001)
    _, slope = Naca4.from_designation(airfoil).camber(0.5 * (1.0 - np.cos(theta)))
    f = slope * (np.cos(theta) - 1.0)
    integral = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(theta)))
    assert -math.degrees(integral / math.pi) == pytest.approx(thin_airfoil, abs=0.005)


def open_thickness(x: np.ndarray) -> np.ndarray:
    """The NACA 4-digit half-thickness with its open trailing edge, per unit of thickness
    (Abbott and von Doenhoff, Theory of Wing Sections, eq. 6.2)."""
    return 5.0 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)


@pytest.mark.parametrize("airfoil", ["0012", "2412", "4412"])
def test_palmo_s_sections_are_the_naca_mean_line_with_the_open_thickness_added_vertically(
    airfoil: str,
):
    # So PALMO's coordinates check this project's mean line with no solver: halfway between the
    # surfaces at each x is the mean line, and half the distance between them the thickness.
    upper, lower = palmo.read_section(REFERENCE / f"NACA_{airfoil}_CFD.txt.gz")
    x = np.linspace(0.02, 0.98, 400)
    y_upper, y_lower = (
        np.interp(x, upper[:, 0], upper[:, 1]),
        np.interp(x, lower[:, 0], lower[:, 1]),
    )
    mean, _ = Naca4.from_designation(airfoil).camber(x)
    assert np.abs(0.5 * (y_upper + y_lower) - mean).max() < 2e-6
    thickness = int(airfoil[2:]) / 100
    assert np.abs(0.5 * (y_upper - y_lower) - thickness * open_thickness(x)).max() < 2e-5
    # Both surfaces run from the leading edge to the trailing edge, open by 0.25% of the chord.
    assert upper[0, 0] == lower[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert upper[-1] == pytest.approx((1.0, 0.00125), abs=2e-6)
    assert lower[-1] == pytest.approx((1.0, -0.00125), abs=2e-6)


@pytest.mark.parametrize(
    ("airfoil", "apart", "where"),
    [
        ("0012", 0.00124, (0.99, 1.0)),
        ("2412", 0.00125, (0.99, 1.0)),
        ("4412", 0.00225, (0.0, 0.05)),
    ],
)
def test_how_far_palmo_s_sections_lie_from_this_project_s(
    airfoil: str, apart: float, where: tuple[float, float]
):
    # The largest distance from one of PALMO's points to this project's section: on the NACA
    # 0012 and 2412 at the trailing edge, open by 0.25% of the chord in PALMO's and closed in
    # this project's; on the 4412 near the nose, where the thickness added vertically and the
    # thickness added at right angles to the mean line part most.
    points = np.vstack(palmo.read_section(REFERENCE / f"NACA_{airfoil}_CFD.txt.gz"))
    section = Naca4.from_designation(airfoil)
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, 10001)))
    ours = np.vstack([np.column_stack(section.surface(x, upper=side)) for side in (True, False)])
    nearest = np.concatenate(
        [
            np.hypot(*(chunk[:, None, :] - ours[None, :, :]).transpose(2, 0, 1)).min(axis=1)
            for chunk in np.array_split(points, 30)
        ]
    )
    assert nearest.max() == pytest.approx(apart, abs=2e-5)
    assert where[0] <= points[nearest.argmax(), 0] <= where[1]


def test_this_project_s_sections_are_thinner_than_palmo_s():
    # Its thickness is closed at the trailing edge the way NASA TMR closes it, which leaves a
    # 12% section 11.9% thick; PALMO's, open, is 12%.
    x = np.linspace(0.0, 1.0, 100001)
    assert 2.0 * half_thickness(x, 0.12).max() == pytest.approx(0.119, abs=5e-4)
    assert 2.0 * 0.12 * open_thickness(x).max() == pytest.approx(0.120, abs=5e-5)


def script(path: Path = STUDY / "generate.py") -> ModuleType:
    """A study's script (this study's ``generate.py`` by default), imported as a module."""
    spec = importlib.util.spec_from_file_location(f"{path.parent.name}_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_study_is_three_sections_at_three_angles_on_three_grids_and_a_mach_run_with_lift():
    chains = script().chains()
    cases = [
        f"{airfoil}-a{alpha:02d}" for airfoil in ("0012", "2412", "4412") for alpha in (0, 4, 8)
    ]
    assert [chain[0].case.split("/")[0] for chain in chains] == cases
    for chain, case in zip(chains, cases, strict=True):
        levels = chain[:3]
        assert [job.case for job in levels] == [f"{case}/{level}" for level in LEVELS]
        assert [job.start_from for job in levels] == [None, f"{case}/coarse", f"{case}/medium"]
        assert {job.solver for job in levels} == {"simpleFoam"}
        # Then every case with lift runs its medium grid at Mach 0.25, last in its chain: all
        # but the NACA 0012 at 0 degrees.
        mach = [(job.case, job.solver, job.start_from) for job in chain[3:]]
        expected = [] if case == "0012-a00" else [(f"{case}/mach025", "rhoSimpleFoam", None)]
        assert mach == expected


def test_every_grid_of_the_study_generates_without_a_fold():
    for airfoil in ("0012", "2412", "4412"):
        for multiplier in LEVELS.values():
            generate(Naca4.from_designation(airfoil), GridFamily(), multiplier)  # refuses a fold


def test_a_level_is_set_up_with_its_section_angle_reynolds_number_and_cap(tmp_path: Path):
    module = script()
    version = {"commit": "abc1234", "modified": False}
    module.setup(module.runner.Job("2412-a08/medium"), tmp_path, {"medium": 75}, version)
    folder = tmp_path / "2412-a08" / "medium"
    inputs = json.loads((folder / "case.json").read_text())
    assert inputs == {
        "airfoil": "2412",
        "alpha_deg": 8.0,
        "reynolds": 4.0e6,
        "level": "medium",
        "iterations": 75,
        "commit": "abc1234",
        "modified": False,
    }
    assert "endTime         75;" in (folder / "system" / "controlDict").read_text()
    # The case files say the same: 1/Re, the freestream at 8 degrees, the 2412's medium grid.
    transport = (folder / "constant" / "transportProperties").read_text()
    nu = re.search(r"\bnu\s+(\S+);", transport)
    assert nu is not None and float(nu[1]) == pytest.approx(2.5e-7, rel=1e-12)
    velocity = re.search(r"internalField\s+uniform\s+\(([^)]*)\)", (folder / "0" / "U").read_text())
    assert velocity is not None
    angle = math.radians(8.0)
    assert [float(v) for v in str(velocity[1]).split()] == pytest.approx(
        [math.cos(angle), math.sin(angle), 0.0], abs=1e-12
    )
    text = (folder / "constant" / "polyMesh" / "points").read_text()
    body = text[text.index("\n(\n") + 3 : text.rindex(")\n")]
    written = np.loadtxt(io.StringIO(body.replace("(", " ").replace(")", " ")))
    grid = generate(Naca4.from_designation("2412"), GridFamily(), LEVELS["medium"])
    assert np.array_equal(written, polymesh.build(grid).points)


def test_the_mach_run_starts_from_the_medium_level_s_solution_in_dimensional_units(
    tmp_path: Path,
):
    module = script()
    version = {"commit": "abc1234", "modified": False}
    module.setup(module.runner.Job("0012-a04/medium"), tmp_path, {"medium": 75}, version)
    medium = tmp_path / "0012-a04" / "medium"
    # A solved medium level: its last iteration's fields, uniform for the test.
    shape = json.loads((medium / "grid.json").read_text())
    cells = shape["ni"] * shape["nj"]
    solved = medium / "75"
    solved.mkdir()
    for name, value in (("U", (0.9, 0.1, 0.0)), ("p", 0.02), ("nuTilda", 3.0e-5)):
        template = (medium / "0" / name).read_text()
        values = np.tile(value, (cells, 1)) if isinstance(value, tuple) else np.full(cells, value)
        (solved / name).write_text(fields.with_internal(template, values))
    job = module.runner.Job("0012-a04/mach025", solver="rhoSimpleFoam")
    # Not before the medium level's record says it solved, and names the time it ended at.
    with pytest.raises(RuntimeError):
        module.setup(job, tmp_path, {"mach025": 40}, version)
    assert not (tmp_path / "0012-a04" / "mach025").exists()
    (medium / "run.json").write_text(json.dumps({"returncode": 0, "last_time": "75"}))
    # Nor while that time lacks one of the solved fields.
    nu_tilda = (solved / "nuTilda").read_text()
    (solved / "nuTilda").unlink()
    with pytest.raises(RuntimeError):
        module.setup(job, tmp_path, {"mach025": 40}, version)
    assert not (tmp_path / "0012-a04" / "mach025").exists()
    (solved / "nuTilda").write_text(nu_tilda)
    module.setup(job, tmp_path, {"mach025": 40}, version)
    mach = tmp_path / "0012-a04" / "mach025"
    # Air at 300 K and 101,325 Pa: sound at sqrt(1.4 x 287.10 x 300) = 347.25 m/s, so Mach 0.25
    # is 86.81 m/s, and the density is 101325 / (287.10 x 300) = 1.1764 kg/m^3.
    speed, density = 86.81, 1.1764
    u = fields.read_internal(mach / "0" / "U")
    assert u[0] == pytest.approx((0.9 * speed, 0.1 * speed, 0.0), rel=2e-4)
    p = fields.read_internal(mach / "0" / "p")
    assert p[0] - 101325.0 == pytest.approx(density * speed**2 * 0.02, rel=2e-3)
    assert fields.read_internal(mach / "0" / "nuTilda")[0] == pytest.approx(
        3.0e-5 * speed, rel=2e-4
    )
    assert "endTime         40;" in (mach / "system" / "controlDict").read_text()
    inputs = json.loads((mach / "case.json").read_text())
    assert inputs == {
        "airfoil": "0012",
        "alpha_deg": 4.0,
        "reynolds": 4.0e6,
        "level": "medium",
        "mach": 0.25,
        "iterations": 40,
        "start_from": "0012-a04/medium/75",
        "commit": "abc1234",
        "modified": False,
    }


def test_the_levels_run_at_the_dataset_s_caps_and_the_mach_run_at_the_check_s():
    caps = script().CAPS
    dataset = script(STUDY.parent / "dataset" / "generate.py")
    check = script(STUDY.parent / "naca0012" / "compressibility.py")
    assert {level: caps[level] for level in LEVELS} == dataset.ITERATIONS
    assert caps["mach025"] == check.ITERATIONS


def test_a_root_holding_ended_runs_set_up_otherwise_or_from_another_commit_is_refused(
    tmp_path: Path,
):
    # The queue keeps a run that has ended, so it must not meet one set up otherwise.
    module = script()
    caps = {**module.CAPS, "coarse": 30}
    clean = {"commit": "abc1234", "modified": False}
    module.setup(module.runner.Job("4412-a00/coarse"), tmp_path, caps, clean)
    folder = tmp_path / "4412-a00" / "coarse"
    assert module.mismatched(tmp_path, module.CAPS, clean) == []  # not ended: it is set up again
    (folder / "run.json").write_text(json.dumps({"returncode": 0}))
    assert module.mismatched(tmp_path, caps, clean) == []
    assert module.mismatched(tmp_path, module.CAPS, clean) == ["4412-a00/coarse"]
    assert module.mismatched(tmp_path, caps, clean | {"commit": "def5678"}) == ["4412-a00/coarse"]
    assert module.mismatched(tmp_path, caps, clean | {"modified": True}) == ["4412-a00/coarse"]
    (folder / "case.json").unlink()
    assert module.mismatched(tmp_path, caps, clean) == ["4412-a00/coarse"]


def test_the_runs_wait_for_a_commit_that_holds_the_study(tmp_path: Path):
    module = script()

    def git(*args: str) -> None:
        identity = ("-c", "user.name=test", "-c", "user.email=test@example.com")
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "before the study")
    for name in module.STUDY_FILES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("the study\n")
    assert module.unrecorded(tmp_path) == [
        f"{name} is not committed" for name in module.STUDY_FILES
    ]
    git("add", ".")
    git("commit", "-q", "-m", "the study")
    assert module.unrecorded(tmp_path) == []
    changed = [f"{module.STUDY_FILES[0]} differs from the commit"]
    (tmp_path / module.STUDY_FILES[0]).write_text("the study, changed\n")
    assert module.unrecorded(tmp_path) == changed
    assert module.code_version(tmp_path)["modified"]
    # A change staged and then undone in the working tree still differs from the commit.
    git("add", module.STUDY_FILES[0])
    (tmp_path / module.STUDY_FILES[0]).write_text("the study\n")
    assert module.unrecorded(tmp_path) == changed
    assert module.code_version(tmp_path)["modified"]


def fake_run(module: ModuleType, root: Path, job: Any, returncode: int, caps: Any) -> None:
    """A run's folder as a solved (or failed) run leaves it, as far as ``collect`` reads it."""
    folder = root / job.case
    for name in ("system", "0", "constant/polyMesh", "postProcessing/forceCoeffs/0"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    (folder / "system" / "controlDict").write_text("endTime 30;\n")
    (folder / "constant" / "polyMesh" / "boundary").write_text("()\n")
    (folder / "constant" / "polyMesh" / "owner").write_text("FoamFile {}\n// * * //\n0\n()\n")
    (folder / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat").write_text("# c\n")
    (folder / "grid.json").write_text("{}\n")
    (folder / "log.simpleFoam").write_text("Time = 30\n")
    (folder / "run.json").write_text(json.dumps({"returncode": returncode}))
    inputs = module.inputs(job, caps) | {"commit": "abc1234", "modified": False}
    (folder / "case.json").write_text(json.dumps(inputs))


def test_collect_waits_for_every_chain_to_end_then_copies_the_solved_and_the_failed(
    tmp_path: Path,
):
    module = script()
    root, out = tmp_path / "build", tmp_path / "out"
    root.mkdir()
    chains = module.chains()
    for chain in chains[1:]:
        for job in chain:
            fake_run(module, root, job, 0, module.CAPS)
    # The first chain's medium level failed for good; its fine level is still to run.
    coarse, medium, fine = chains[0]
    fake_run(module, root, coarse, 0, module.CAPS)
    fake_run(module, root, medium, 13, module.CAPS)
    assert fine.case == "0012-a00/fine"
    (out / "0012-a00").mkdir(parents=True)
    (out / "0012-a00" / "stale").write_text("from an earlier collection\n")
    module.collect(root, out)
    # The failed medium level ended its chain: the fine level never runs, and is not waited for.
    assert sorted(p.name for p in (out / "0012-a00").iterdir()) == ["coarse", "medium"]
    assert sorted(p.name for p in (out / "0012-a00" / "medium").iterdir()) == [
        "case.json",
        "log.simpleFoam",
        "run.json",
    ]
    assert (out / "4412-a08" / "mach025" / "postProcessing").is_dir()
    assert not list(out.glob(".collect-*"))


def test_collect_copies_nothing_from_a_run_still_to_come_a_smoke_run_or_onto_its_source(
    tmp_path: Path,
):
    module = script()
    root, out = tmp_path / "build", tmp_path / "out"
    root.mkdir()
    jobs = module.jobs()
    for job in jobs[:-1]:
        fake_run(module, root, job, 0, module.CAPS)
    with pytest.raises(SystemExit):  # the last run is still to come
        module.collect(root, out)
    smoke = dict.fromkeys(module.CAPS, 30)
    fake_run(module, root, jobs[-1], 0, smoke)
    with pytest.raises(SystemExit):  # set up at a smoke run's caps
        module.collect(root, out)
    assert not out.exists()
    fake_run(module, root, jobs[-1], 0, module.CAPS)
    with pytest.raises(SystemExit):  # the copies would overwrite the runs themselves
        module.collect(root, root)
    assert all((root / job.case / "run.json").exists() for job in jobs)


def test_collect_copies_nothing_from_runs_naming_no_commit_or_from_a_folder_it_would_replace(
    tmp_path: Path,
):
    module = script()
    jobs = module.jobs()
    # Every run names the same commit, none: that is not one commit.
    root, out = tmp_path / "build", tmp_path / "out"
    for job in jobs:
        fake_run(module, root, job, 0, module.CAPS)
        written = json.loads((root / job.case / "case.json").read_text())
        written.pop("commit")
        (root / job.case / "case.json").write_text(json.dumps(written))
    with pytest.raises(SystemExit):
        module.collect(root, out)
    assert not out.exists()
    # The runs inside a case folder of the target, which putting that case's copies in place
    # replaces.
    inside = out / "0012-a00" / "build"
    for job in jobs:
        fake_run(module, inside, job, 0, module.CAPS)
    with pytest.raises(SystemExit):
        module.collect(inside, out)
    assert all((inside / job.case / "run.json").exists() for job in jobs)
