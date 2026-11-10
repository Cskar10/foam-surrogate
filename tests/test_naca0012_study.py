"""The committed NACA 0012 results: the foam-verify reports are those of the data beside them."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import pytest
from foam_verify.report import render_json, verification_report
from foam_verify.study import assess_study, load_study

STUDY = Path(__file__).resolve().parent.parent / "studies" / "naca0012"
ANGLES = ("alpha00", "alpha10", "alpha15")
#: Cells per level, finest first: this project's family, and NASA TMR's family II grids.
OWN_CELLS = [960 * 260, 672 * 182, 480 * 130]
TMR_CELLS = [1792 * 512, 896 * 256, 448 * 128]
FOLDERS = [STUDY / a for a in ANGLES] + [STUDY / "tmr" / a for a in ANGLES]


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


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda p: str(p.relative_to(STUDY)))
def test_committed_report_is_the_report_of_the_committed_data(folder: Path) -> None:
    fresh = json.loads(render_json(verification_report(folder)))
    committed = json.loads((folder / "report.json").read_text())
    assert same(fresh, committed)


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda p: str(p.relative_to(STUDY)))
def test_levels_are_the_three_grids_of_the_family(folder: Path) -> None:
    result = assess_study(load_study(folder))
    expected = TMR_CELLS if folder.parent.name == "tmr" else OWN_CELLS
    assert [level.cells for level in result.levels] == expected


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda p: str(p.relative_to(STUDY)))
def test_every_run_finished_and_stopped_at_its_iteration_cap(folder: Path) -> None:
    # No run met the solver's residual targets, so the force histories decide convergence.
    for run in sorted(folder.glob("*/run.json")):
        record = json.loads(run.read_text())
        assert record["returncode"] == 0
        assert record["converged"] is False
        assert record["iterations"] in (3000, 4000)
