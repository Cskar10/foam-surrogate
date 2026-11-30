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
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest

from foam_surrogate import assess, extract, fields, palmo, polymesh
from foam_surrogate.cgrid import LEVELS, GridFamily, generate
from foam_surrogate.geometry import Naca4, half_thickness
from foam_surrogate.readme import markers, readme_block, with_block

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


# The result, read by the rule committed before the runs (compare.py).


def comparison() -> ModuleType:
    return script(STUDY / "compare.py")


def made_up_qoi(order: float | None, phi_ext: float | None) -> dict[str, Any]:
    """A quantity's assessment as foam_surrogate.assess gives it: an order and phi_ext only where
    foam-verify extrapolated."""
    return {
        "values": {"coarse": 0.41, "medium": 0.42, "fine": 0.43},
        "observed_order": order,
        "phi_ext": phi_ext,
    }


@pytest.mark.parametrize(
    ("order", "phi_ext", "expected"),
    [
        (2.0, 0.44, (0.44, "phi_ext")),
        (0.5, 0.44, (0.44, "phi_ext")),
        (4.0, 0.44, (0.44, "phi_ext")),
        (0.49, 0.44, (0.43, "fine")),
        (4.01, 0.44, (0.43, "fine")),
        (None, None, (0.43, "fine")),
    ],
)
def test_the_value_compared_is_phi_ext_only_where_extrapolated_at_an_order_of_a_half_to_four(
    order: float | None, phi_ext: float | None, expected: tuple[float, str]
):
    assert comparison().value(made_up_qoi(order, phi_ext)) == expected


N = 3000
ITERATIONS = np.arange(1, N + 1, dtype=float)
DRIFTING = 0.5 + 0.1 * ITERATIONS / N  # rises by a fifth over the run: the check refuses it


def made_up_history(lift: float | np.ndarray, drag: float | np.ndarray = 0.01) -> np.ndarray:
    """A force-coefficient history as extract.force_coefficients reads it: iteration, drag,
    lift and moment coefficients, one row per iteration."""
    columns = [np.broadcast_to(np.asarray(c, dtype=float), (N,)) for c in (drag, lift, 0.0)]
    return np.column_stack([ITERATIONS, *columns])


def test_a_case_takes_its_own_lift_factor_only_where_both_lift_histories_settle_on_a_real_lift():
    module = comparison()
    own = module.lift_factor(made_up_history(0.515), made_up_history(0.5))
    assert own["factor"] == pytest.approx(1.03, rel=1e-12) and own["from"] == "own"
    not_finite = np.where(ITERATIONS > N - 10, np.nan, 0.5)
    undefined = module.lift_factor(made_up_history(not_finite), made_up_history(0.5))
    assert undefined["measured"] is None and undefined["from"] == "Prandtl-Glauert"
    for compressible, medium in [
        (made_up_history(DRIFTING), made_up_history(0.5)),
        (made_up_history(0.515), made_up_history(DRIFTING)),
        (made_up_history(0.01), made_up_history(0.0)),  # both settle, on no lift
        (made_up_history(0.515), made_up_history(not_finite)),
    ]:
        fallback = module.lift_factor(compressible, medium)
        assert fallback["from"] == "Prandtl-Glauert"
        assert fallback["factor"] == pytest.approx(1.0 / math.sqrt(1.0 - 0.25**2), rel=1e-12)


def test_the_drag_ratio_is_given_as_computed_and_marked_where_either_drag_history_drifts():
    module = comparison()
    settled = module.drag_ratio(made_up_history(0.5, 0.0101), made_up_history(0.5, 0.01))
    assert settled["ratio"] == pytest.approx(1.01, rel=1e-12) and settled["marked"] is False
    undefined = module.drag_ratio(made_up_history(0.5, 0.0101), made_up_history(0.5, 0.0))
    assert undefined["ratio"] is None and undefined["marked"] is False
    for compressible, medium in [
        (made_up_history(0.5, DRIFTING / 50.0), made_up_history(0.5, 0.01)),
        (made_up_history(0.5, 0.0101), made_up_history(0.5, DRIFTING / 50.0)),
    ]:
        assert module.drag_ratio(compressible, medium)["marked"] is True


@pytest.mark.parametrize(
    ("airfoil", "line", "tabulated", "thin_airfoil"),
    [("0012", -0.004, -0.004, 0.0), ("2412", -1.83, -1.79, -2.08), ("4412", -3.73, -3.56, -4.15)],
)
def test_the_result_s_zero_lift_angles_of_palmo_and_of_theory_are_those_known_before_the_runs(
    airfoil: str, line: float, tabulated: float, thin_airfoil: float
):
    module = comparison()
    lift = palmo.read_table(REFERENCE / "PALMO_NACA_4_series_cl.txt.gz").values
    at = {alpha: lift[palmo.Point(airfoil, 4.0e6, 0.25, alpha)] for alpha in (0.0, 4.0)}
    assert module.line_zero_lift(at[0.0], at[4.0]) == pytest.approx(line, abs=0.005)
    assert module.tabulated_crossing(lift, airfoil) == pytest.approx(tabulated, abs=0.005)
    assert module.thin_airfoil(airfoil) == pytest.approx(thin_airfoil, abs=0.005)


def made_up_case(
    airfoil: str,
    alpha: int,
    lift: tuple[float, str, str],
    drag: tuple[float, str],
    with_factor: float = 0.5,
) -> dict[str, Any]:
    """A case of the result: its lift offset, stop-rule verdict and factor's source, and its drag
    offset in per cent and verdict."""
    offset, lift_rule, factor_from = lift
    return {
        "airfoil": airfoil,
        "alpha_deg": alpha,
        "lift": {
            "offset": offset,
            "rule": lift_rule,
            "factor_from": factor_from,
            "with_factor": with_factor,
        },
        "drag": {"offset_percent": drag[0], "rule": drag[1]},
    }


def test_the_summary_ranges_every_offset_present_flagged_or_not_and_sets_apart_a_residual():
    cases = {
        # A symmetric section at 0 degrees: its lift is a residual, kept out of its range however
        # far from PALMO's it lies, and given apart.
        "0012-a00": made_up_case("0012", 0, (0.9, "no U_num", "none"), (56.0, "pass"), 1e-7),
        "0012-a04": made_up_case("0012", 4, (0.03, "miss", "own"), (10.0, "pass")),
        "0012-a08": made_up_case("0012", 8, (0.10, "pass", "own"), (-40.0, "pass")),
        "2412-a00": made_up_case("2412", 0, (0.04, "miss", "Prandtl-Glauert"), (46.0, "miss")),
        "2412-a04": made_up_case("2412", 4, (0.08, "pass", "own"), (3.0, "pass")),
    }
    summary = comparison().summary(cases)
    assert summary["lift"] == {
        "0012": {"low": 0.03, "high": 0.10, "angles": [4, 8]},
        "2412": {"low": 0.04, "high": 0.08, "angles": [0, 4]},
    }
    assert summary["residuals"] == {"0012": 1e-7}
    assert summary["drag"] == {
        "0012": {"low": -40.0, "high": 56.0, "angles": [0, 4, 8]},
        "2412": {"low": 3.0, "high": 46.0, "angles": [0, 4]},
    }
    assert summary["values"] == 10
    assert summary["flagged"] == {"lift": 3, "drag": 1, "angles": [0, 4]}
    assert (summary["own_factor"], summary["prandtl_glauert"]) == (3, 1)


NAMES = [f"{airfoil}-a{alpha:02d}" for airfoil in ("0012", "2412", "4412") for alpha in (0, 4, 8)]
RATIO = ("mach025", "medium")  # a factor's two runs: compressible over incompressible
#: The commit the runs were made from, pushed before any of them started.
RUNS_COMMIT = "38f21c18bd668562d5ecd64f42373caa5c3a11d8"
#: SHA-256 of README.md as committed in RUNS_COMMIT, up to its Files section: the rule.
RULE = "11dbb1cd520f9907fdd9e32a0a713db5b6b74fed2923b0250ea0fef42ed08a96"


def same(a: Any, b: Any) -> bool:
    """Equal JSON values, with floats compared to nine digits (libm differs between platforms)."""
    if isinstance(a, dict) and isinstance(b, dict):
        da, db = cast(dict[str, Any], a), cast(dict[str, Any], b)
        return da.keys() == db.keys() and all(same(da[k], db[k]) for k in da)
    if isinstance(a, list) and isinstance(b, list):
        la, lb = cast(list[Any], a), cast(list[Any], b)
        return len(la) == len(lb) and all(same(x, y) for x, y in zip(la, lb, strict=True))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-15)
    return a == b


def test_every_committed_run_solved_at_its_cap_from_the_commit_that_holds_the_rule():
    module = script()
    expected = sorted(job.case for chain in module.chains() for job in chain)
    found = sorted(str(p.parent.relative_to(STUDY)) for p in STUDY.glob("*/*/run.json"))
    assert found == expected and len(found) == 35
    assert module.mismatched(STUDY, module.CAPS, {"commit": RUNS_COMMIT, "modified": False}) == []
    for run in expected:
        cap = int(module.CAPS[run.split("/")[1]])
        record = json.loads((STUDY / run / "run.json").read_text())
        stamp = json.loads((STUDY / run / "case.json").read_text())
        assert record["returncode"] == 0 and record["iterations"] == stamp["iterations"] == cap
        assert (stamp["commit"], stamp["modified"]) == (RUNS_COMMIT, False)
        history = extract.force_coefficients(STUDY / run)
        assert np.array_equal(history[:, 0], np.arange(1, cap + 1))


def test_the_committed_comparison_is_the_comparison_of_the_committed_runs():
    for name in NAMES:
        assert (STUDY / name / "study.toml").read_text() == assess.study_toml(name)
    module, driver = comparison(), script()
    assert module.CAPS == driver.CAPS and module.CASES == driver.CASES  # the runs' set-up
    result, text = module.evaluate()
    committed = json.loads((STUDY / "comparison.json").read_text())
    assert same(json.loads(json.dumps(result, allow_nan=False)), committed)
    assert text == (STUDY / "comparison.md").read_text()
    assert list(committed["cases"]) == NAMES and committed["runs"]["commit"] == RUNS_COMMIT
    # The case without lift takes no factor; every other case its own: its compressible run's
    # last lift over its medium level's, read here from the two histories.
    for name, case in committed["cases"].items():
        lift = case["lift"]
        if name == "0012-a00":
            assert (lift["factor"], lift["factor_from"]) == (1.0, "none")
            continue
        last = {run: extract.force_coefficients(STUDY / name / run)[-1, 2] for run in RATIO}
        ratio = float(last["mach025"] / last["medium"])
        assert lift["factor_from"] == "own"
        assert lift["factor"] == lift["measured_factor"] == pytest.approx(ratio, rel=1e-12)
        assert lift["with_factor"] == pytest.approx(lift["value"] * ratio, rel=1e-12)


def test_the_readme_carries_the_comparison_below_its_rule_as_committed_before_the_runs():
    raw = (STUDY / "README.md").read_bytes()
    assert hashlib.sha256(raw.split(b"\n## The result\n")[0]).hexdigest() == RULE
    readme = raw.decode()
    block = readme_block((STUDY / "comparison.md").read_text())
    begin, end = markers("comparison.md")
    assert f"{begin}\n\n{block}\n{end}" in readme
    assert with_block(readme, "comparison.md", block) == readme
    order = ["\n## The result\n", begin, "\n## Files\n", "\n## Changes after the runs\n"]
    assert [readme.index(mark) for mark in order] == sorted(readme.index(m) for m in order)


def test_the_comparison_refuses_runs_from_another_commit_or_set_up_or_that_failed(
    tmp_path: Path,
):
    module = comparison()
    for record in STUDY.glob("*/*/run.json"):
        folder = tmp_path / record.parent.relative_to(STUDY)
        folder.mkdir(parents=True)
        for name in ("run.json", "case.json"):
            shutil.copy2(record.parent / name, folder / name)
    assert module.runs(tmp_path)["commit"] == RUNS_COMMIT
    edits = {
        "2412-a04/fine/case.json": [
            (RUNS_COMMIT, "1" * 40),
            ('"airfoil": "2412"', '"airfoil": "4412"'),  # filed under another case
            ('"modified": false', '"modified": true'),
        ],
        "2412-a04/fine/run.json": [
            ('"case": "2412-a04/fine"', '"case": "2412-a08/fine"'),
            ('"start_from": "2412-a04/medium"', '"start_from": "2412-a08/medium"'),
        ],
        "4412-a08/mach025/case.json": [
            ('"start_from": "4412-a08/medium/3000"', '"start_from": "4412-a04/medium/3000"'),
        ],
        "4412-a08/mach025/run.json": [
            ('"solver": "rhoSimpleFoam"', '"solver": "simpleFoam"'),
            ('"returncode": 0', '"returncode": 13'),
            ('"iterations": 6000', '"iterations": 5999'),
        ],
    }
    for path, changes in edits.items():
        file = tmp_path / path
        good = file.read_text()
        for old, new in changes:
            assert old in good
            file.write_text(good.replace(old, new))
            with pytest.raises(ValueError, match=path.rsplit("/", 1)[0]):
                module.runs(tmp_path)
        file.write_text(good)
    missing = tmp_path / "0012-a08" / "coarse" / "run.json"
    missing.unlink()
    with pytest.raises(ValueError, match="0012-a08/coarse"):
        module.runs(tmp_path)


def test_an_offset_is_this_project_s_value_less_palmo_s_lift_after_its_factor_drag_in_per_cent():
    module = comparison()
    lift = module.lift_offsets(0.5, 1.03, 0.45)
    assert lift["with_factor"] == pytest.approx(0.515, rel=1e-12)
    assert lift["offset"] == pytest.approx(0.065, rel=1e-12)
    assert lift["offset_without_factor"] == pytest.approx(0.05, rel=1e-12)
    assert module.drag_offset(0.011, 0.010) == pytest.approx(10.0, rel=1e-12)
    assert module.drag_offset(0.009, 0.010) == pytest.approx(-10.0, rel=1e-12)


def test_a_zero_lift_line_carries_the_verdicts_of_both_lifts_it_is_drawn_from():
    module = comparison()
    table = palmo.read_table(REFERENCE / "PALMO_NACA_4_series_cl.txt.gz").values
    verdicts = {"0012": ("pass", "pass"), "2412": ("miss", "no U_num"), "4412": ("pass", "miss")}
    cases = {
        f"{airfoil}-a{alpha:02d}": {"lift": {"with_factor": lift, "rule": verdicts[airfoil][k]}}
        for airfoil in verdicts
        for k, (alpha, lift) in enumerate([(0, 0.2), (4, 0.6)])
    }
    lines = module.zero_lift(cases, table)
    assert [line["flags"] for line in lines.values()] == [
        [], [[0, "miss"], [4, "no U_num"]], [[4, "miss"]],
    ]  # fmt: skip
    assert lines["2412"]["this_project"] == pytest.approx(-2.0, rel=1e-12)  # -4 x 0.2 / 0.4
    assert lines["2412"]["palmo"] == pytest.approx(-1.83, abs=0.005)
    assert lines["2412"]["offset"] == pytest.approx(-2.0 - lines["2412"]["palmo"], rel=1e-12)


def test_the_text_reads_right_with_no_value_flagged_and_with_a_drag_ratio_marked():
    module = comparison()
    result = json.loads((STUDY / "comparison.json").read_text())
    result["summary"]["flagged"] = {"lift": 0, "drag": 0, "angles": []}
    for case in result["cases"].values():
        case["flag_reason"] = ""
    result["cases"]["2412-a04"]["drag"]["ratio_marked"] = True
    text = " ".join(module.markdown(result).split())
    assert "0 of the 18 values carry the stop rule's flag." in text
    assert "1 of the 8 ratios is marked." in text and " 1.0118 (marked) " in text


def test_each_value_meets_palmo_s_own_point_by_the_rule_read_apart_from_the_script():
    committed = json.loads((STUDY / "comparison.json").read_text())
    tables = {
        quantity: palmo.read_table(REFERENCE / f"PALMO_NACA_4_series_{quantity}.txt.gz").values
        for quantity in ("cl", "cd")
    }
    for name, case in committed["cases"].items():
        airfoil, alpha = name.split("-a")
        at = palmo.Point(airfoil, 4.0e6, 0.25, float(alpha))
        study = assess.assess(STUDY / name / "study.toml")
        for quantity, compared in (("Cl", case["lift"]), ("Cd", case["drag"])):
            qoi = study["qoi"][quantity]
            order = qoi["observed_order"]
            extrapolated = qoi["phi_ext"] is not None and order is not None and 0.5 <= order <= 4
            source = "phi_ext" if extrapolated else "fine"
            assert compared["from"] == source
            fine = qoi["values"]["fine"]
            assert compared["value"] == pytest.approx(qoi["phi_ext"] if extrapolated else fine)
        lift, drag = case["lift"], case["drag"]
        assert (lift["palmo"], drag["palmo"]) == (tables["cl"][at], tables["cd"][at])
        assert lift["with_factor"] == pytest.approx(lift["value"] * lift["factor"], rel=1e-12)
        assert lift["offset"] == pytest.approx(lift["with_factor"] - lift["palmo"], rel=1e-12)
        without = lift["value"] - lift["palmo"]
        assert lift["offset_without_factor"] == pytest.approx(without, rel=1e-12)
        percent = 100.0 * (drag["value"] - drag["palmo"]) / drag["palmo"]
        assert drag["offset_percent"] == pytest.approx(percent, rel=1e-12)
    for airfoil, line in committed["zero_lift"].items():
        ours = [
            committed["cases"][f"{airfoil}-a{alpha:02d}"]["lift"]["with_factor"] for alpha in (0, 4)
        ]
        theirs = [tables["cl"][palmo.Point(airfoil, 4.0e6, 0.25, alpha)] for alpha in (0.0, 4.0)]
        for side, (at_0, at_4) in (("this_project", ours), ("palmo", theirs)):
            crossing = -4.0 * at_0 / (at_4 - at_0)  # the 0-4 degree line's zero-lift angle
            assert line[side] == pytest.approx(crossing, rel=1e-9, abs=1e-12)


def test_the_text_gives_the_baseline_in_the_rule_s_own_words():
    rule = (STUDY / "README.md").read_text().split("\n## The result\n")[0]
    text = (STUDY / "comparison.md").read_text()
    baseline = (
        "(lift at 4 and 8 degrees, drag at all three){} are the baseline that the cambered"
        " sections' offsets at the same angles are read against"
    )
    assert baseline.format(",") in " ".join(rule.split())
    assert "the NACA 0012's offsets " + baseline.format("") in " ".join(text.split())
