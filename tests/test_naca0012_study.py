"""The committed NACA 0012 check: every derived file is that of the data beside it."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest
from foam_verify.gci import grid_convergence
from foam_verify.report import render_json, verification_report
from foam_verify.study import assess_study, load_study

from foam_surrogate import extract, tecplot

STUDY = Path(__file__).resolve().parent.parent / "studies" / "naca0012"
ANGLES = ("alpha00", "alpha10", "alpha15")
#: Cells per level, finest first: this project's family, and NASA TMR's family II grids.
OWN_CELLS = [960 * 260, 672 * 182, 480 * 130]
TMR_CELLS = [1792 * 512, 896 * 256, 448 * 128]
FOLDERS = [STUDY / a for a in ANGLES] + [STUDY / "tmr" / a for a in ANGLES]
#: Iterations of each run, finest level first: where every run first stopped, and where the
#: runs that were continued ended (this project's grids at zero angle; README.md says why).
FIRST_STOP = (3000, 3000, 4000)
CONTINUED = {STUDY / "alpha00": (12000, 18000, 24000)}

#: NASA TMR's files, copied unchanged from https://tmbwg.github.io/turbmodels/ (SHA-256).
REFERENCE = {
    "CLCD_Ladson_expdata.dat": "78cd2f6aa4968e80f44cbf6c96f699bd9c6e45681d958ec528a10cf72ed23357",
    "cfl3d_results_sa_nopv_2ndorderturbadvection_withN.dat": (
        "85d6db8244beb8f566cdedf4a1b18c9afdd00fb062a87ee918ceaa3e4e327af4"
    ),
    "fun3d_results_sa_nopv_withN.dat": (
        "77946088e15198667c81715ec76590503ed89bc34b6bfa52bb34e63b9cb224d8"
    ),
    "n0012clcd_cfl3d_sa.dat": "b07afec6ce3ae4bf2f2d1a1d53785fde0a5ca68481a0d4186aa92754d811944e",
    "tau_results_sa_nopv_withN.dat": (
        "3275620ca8684395230696947d78b417a9358d5495a769aeb0dcd10a3e5ca855"
    ),
}
#: TMR's own analysis of its finest three family II grids by Celik's method, as printed on its
#: page "SA Model Results without Point Vortex BC": apparent order and extrapolated value.
TMR_CELIK = {
    ("fun3d_results_sa_nopv_withN.dat", "CL"): (2.18, 1.09102722),
    ("fun3d_results_sa_nopv_withN.dat", "CD"): (2.04, 0.0122724643),
    ("tau_results_sa_nopv_withN.dat", "CL"): (2.15, 1.09104043),
    ("tau_results_sa_nopv_withN.dat", "CD"): (2.09, 0.0122725244),
    ("cfl3d_results_sa_nopv_2ndorderturbadvection_withN.dat", "CL"): (2.01, 1.09090004),
    ("cfl3d_results_sa_nopv_2ndorderturbadvection_withN.dat", "CD"): (2.23, 0.0122702792),
}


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


def script(name: str) -> ModuleType:
    """A script of the study as a module. The scripts import each other by file name."""
    sys.path.insert(0, str(STUDY))
    try:
        spec = importlib.util.spec_from_file_location(f"naca0012_{name}", STUDY / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(STUDY))
        sys.modules.pop("generate", None)


def ids(path: Path) -> str:
    return str(path.relative_to(STUDY))


@pytest.mark.parametrize("folder", FOLDERS, ids=ids)
def test_committed_report_is_the_report_of_the_committed_data(folder: Path) -> None:
    fresh = json.loads(render_json(verification_report(folder)))
    committed = json.loads((folder / "report.json").read_text())
    assert same(fresh, committed)


@pytest.mark.parametrize("folder", FOLDERS, ids=ids)
def test_levels_are_the_three_grids_of_the_family(folder: Path) -> None:
    result = assess_study(load_study(folder))
    expected = TMR_CELLS if folder.parent.name == "tmr" else OWN_CELLS
    assert [level.cells for level in result.levels] == expected


@pytest.mark.parametrize("folder", FOLDERS, ids=ids)
def test_every_run_finished_and_its_history_is_complete(folder: Path) -> None:
    # No run met the solver's residual targets, so the force histories decide convergence.
    levels = load_study(folder).levels
    totals = CONTINUED.get(folder, FIRST_STOP)
    for level, first, total in zip(levels, FIRST_STOP, totals, strict=True):
        record = json.loads((level.path / "run.json").read_text())
        assert record["returncode"] == 0 and record["converged"] is False
        assert record["iterations"] == total and record["last_time"] == str(total)
        if total == first:
            assert "segments" not in record
        else:
            segments = record["segments"]
            assert [s["from_time"] for s in segments] == ["0", str(first)]
            assert [s["iterations"] for s in segments] == [first, total - first]
            assert all(s["returncode"] == 0 for s in segments)
        history = extract.force_coefficients(level.path)
        assert np.array_equal(history[:, 0], np.arange(1, total + 1))


def test_reference_files_are_tmr_s_own() -> None:
    files = sorted(p.name for p in (STUDY / "reference").iterdir() if p.suffix == ".dat")
    assert files == sorted(REFERENCE)
    for name, digest in REFERENCE.items():
        assert hashlib.sha256((STUDY / "reference" / name).read_bytes()).hexdigest() == digest


def test_foam_verify_reproduces_tmr_s_grid_convergence_analysis() -> None:
    # TMR's page takes r = 2; the node counts give 1.9994 and 1.9987, hence the margins.
    for (name, quantity), (order, extrapolated) in TMR_CELIK.items():
        names, zones = tecplot.read_zones(STUDY / "reference" / name)
        (table,) = (rows for title, rows in zones.items() if "Family II," in title)
        finest = np.argsort(-tecplot.column(names, table, "N"))[:3]
        gci = grid_convergence(
            tecplot.column(names, table, quantity)[finest].tolist(),
            cells=tecplot.column(names, table, "N")[finest].tolist(),
            dim=2,
        )
        assert gci.richardson is not None and gci.clean_pass, (name, quantity)
        assert gci.richardson.p == pytest.approx(order, abs=0.01), (name, quantity)
        assert gci.richardson.phi_ext == pytest.approx(extrapolated, rel=1e-6), (name, quantity)


def test_the_committed_references_are_tmr_s_numbers() -> None:
    checks = {
        c["alpha_deg"]: c for c in tomllib.loads((STUDY / "tolerances.toml").read_text())["check"]
    }
    for (_, quantity), (_, extrapolated) in TMR_CELIK.items():
        reference = checks[10.0]["cl_ref" if quantity == "CL" else "cd_ref"]
        assert reference == pytest.approx(extrapolated, rel=2e-4)  # three codes: within 0.02%
    names, zones = tecplot.read_zones(STUDY / "reference" / "n0012clcd_cfl3d_sa.dat")
    assert names == ("alpha, deg", "cl", "cd")
    rows = {row[0]: row for row in zones[""]}
    assert abs(rows[0.0][1]) < 1e-4 and checks[0.0]["cl_ref"] == 0.0
    assert float(f"{rows[0.0][2]:.5g}") == checks[0.0]["cd_ref"]
    assert float(f"{rows[15.0][1]:.5g}") == checks[15.0]["cl_ref"]
    assert float(f"{rows[15.0][2]:.5g}") == checks[15.0]["cd_ref"]


def test_lift_factor_is_that_of_the_committed_runs() -> None:
    fresh = script("compressibility").summarise()
    committed = json.loads((STUDY / "compressibility.json").read_text())
    assert same(json.loads(json.dumps(fresh)), committed)
    for row in committed["angles"]:
        record = json.loads(
            (STUDY / "compressible" / f"alpha{row['alpha_deg']:02.0f}" / "medium" / "run.json")
            .read_text()
        )  # fmt: skip
        assert record["solver"] == "rhoSimpleFoam" and record["returncode"] == 0
        assert record["iterations"] == row["iterations"] == 6000
        # Within half a percent of linear theory: 0.02% below it at 10 degrees, 0.3% at 15.
        assert 0.995 < row["cl_ratio"] / committed["prandtl_glauert"] < 1.005
        assert row["iterative_check_passed"] is True


def test_committed_check_is_the_check_of_the_committed_data() -> None:
    result, text = script("check").evaluate()
    committed = json.loads((STUDY / "check.json").read_text())
    assert same(json.loads(json.dumps(result)), committed)
    assert text == (STUDY / "check.md").read_text()
    assert committed["passed"] is True
    assert [(c["alpha_deg"], c["quantity"]) for c in committed["checks"]] == [
        (10.0, "Cd"), (10.0, "Cl"), (0.0, "Cd"), (0.0, "Cl"), (15.0, "Cd"), (15.0, "Cl"),
    ]  # fmt: skip


def test_readme_carries_the_text_of_the_check() -> None:
    check = script("check")
    readme = (STUDY / "README.md").read_text()
    block = check.readme_block((STUDY / "check.md").read_text())
    assert f"{check.BEGIN}\n\n{block}\n{check.END}" in readme
    assert len([line for line in block.splitlines() if line.startswith("|")]) > 30
    assert check.with_block(readme, block) == readme
    with pytest.raises(ValueError, match="markers"):
        check.with_block("no markers here", block)
