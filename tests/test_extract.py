"""Reading a solved case's function-object files, across the segments of a resumed run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from foam_surrogate import extract, tecplot

HEADER = "# Force and moment coefficients\n# Time    \tCd      \tCl      \tCmPitch \n"


def coefficients(case: Path, start: str, rows: list[tuple[int, float, float, float]]) -> None:
    folder = case / "postProcessing" / "forceCoeffs" / start
    folder.mkdir(parents=True)
    body = "".join(f"{i}\t{cd:.12e}\t{cl:.12e}\t{cm:.12e}\n" for i, cd, cl, cm in rows)
    (folder / "coefficient.dat").write_text(HEADER + body)


def test_segments_are_joined_in_the_order_of_their_start_times(tmp_path: Path):
    coefficients(tmp_path, "0", [(i, 0.1 * i, 1.0, 0.0) for i in range(1, 3001)])
    coefficients(tmp_path, "3000", [(i, 0.2 * i, 2.0, 0.0) for i in range(3001, 12001)])
    # "12000" sorts before "3000" as text; a restart from an earlier time rewrites its rows.
    coefficients(tmp_path, "12000", [(i, 0.3 * i, 3.0, 0.0) for i in range(11991, 12011)])
    files = extract.segment_files(tmp_path, "forceCoeffs", "coefficient.dat")
    assert [f.parent.name for f in files] == ["0", "3000", "12000"]
    table = extract.force_coefficients(tmp_path)
    assert table.shape == (12010, 4)
    assert np.array_equal(table[:, 0], np.arange(1, 12011))  # every iteration once
    assert table[2999, 2] == 1.0 and table[3000, 2] == 2.0
    assert table[11989, 2] == 2.0 and table[11990, 2] == 3.0  # 11991 on: the later file
    assert table[-1, 1] == pytest.approx(0.3 * 12010)


def test_a_single_segment_and_unexpected_files(tmp_path: Path):
    coefficients(tmp_path, "0", [(1, 0.5, 0.25, -0.125)])
    assert extract.force_coefficients(tmp_path).tolist() == [[1.0, 0.5, 0.25, -0.125]]
    with pytest.raises(FileNotFoundError, match="forces"):
        extract.forces(tmp_path)
    other = tmp_path / "other"
    folder = other / "postProcessing" / "forceCoeffs" / "0"
    folder.mkdir(parents=True)
    (folder / "coefficient.dat").write_text("# Time\tCl\tCd\tCmPitch\n1\t1\t2\t3\n")
    with pytest.raises(ValueError, match="columns"):
        extract.force_coefficients(other)


def test_forces_are_those_of_the_last_iteration_written(tmp_path: Path):
    for start, time, scale in (("0", 3000, 1.0), ("3000", 12000, 2.0)):
        folder = tmp_path / "postProcessing" / "forces" / start
        folder.mkdir(parents=True)
        row = " ".join(f"{scale * v:.6e}" for v in (9, 8, 7, 6, 5, 4, 3, 3, 3))
        (folder / "force.dat").write_text(f"# Force\n# Time total pressure viscous\n{time} {row}\n")
    forces = extract.forces(tmp_path)
    assert forces["total"].tolist() == [18.0, 16.0, 14.0]
    assert forces["pressure"].tolist() == [12.0, 10.0, 8.0]
    assert forces["viscous"].tolist() == [6.0, 6.0, 6.0]


def test_tecplot_tables(tmp_path: Path):
    path = tmp_path / "results.dat"
    path.write_text(
        'VARIABLES = "N" "h=sqrt(1/N)" "CL"\n'
        "# a comment\n"
        'ZONE T="code, Family I, 10 deg"\n'
        " 14336  .00835 0.10835690990E+01\n"
        'zone, t="code, Family II, 10 deg"\n'
        "   57344  .00418  0.10873493524E+01\n"
        "   14336  .00835  0.10829061464E+01\n"
        "\n"
    )
    names, zones = tecplot.read_zones(path)
    assert names == ("N", "h=sqrt(1/N)", "CL")
    assert list(zones) == ["code, Family I, 10 deg", "code, Family II, 10 deg"]
    table = zones["code, Family II, 10 deg"]
    assert tecplot.column(names, table, "cl").tolist() == [1.0873493524, 1.0829061464]
    assert tecplot.column(names, table, "N").tolist() == [57344.0, 14336.0]
    with pytest.raises(KeyError):
        tecplot.column(names, table, "CD")

    path.write_text('variables="alpha, deg","cl"\n0. 0.5\n10. 1.5\n')
    names, zones = tecplot.read_zones(path)
    assert names == ("alpha, deg", "cl") and zones[""].tolist() == [[0.0, 0.5], [10.0, 1.5]]

    path.write_text('variables="a","b"\n1 2 3\n')
    with pytest.raises(ValueError, match="3 values for 2 variables"):
        tecplot.read_zones(path)
    path.write_text('variables="a"\nzone t="one"\n1\nzone t="one"\n2\n')
    with pytest.raises(ValueError, match="zone line"):
        tecplot.read_zones(path)
    path.write_text("# nothing\n")
    with pytest.raises(ValueError, match="no variables"):
        tecplot.read_zones(path)
