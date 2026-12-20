"""The camber study's rule (``studies/camber/README.md``): its text above "## Files" held to the
SHA-256 it was committed with, and every number it states that the repository can give checked
against the code or the committed file it comes from. The S0-thin rows of the probe's table are the
exception: that probe ran outside the repository, before the rule, on sets already judged."""

from __future__ import annotations

import csv
import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType

import pytest

from foam_surrogate import judge, scalar, thin_airfoil
from foam_surrogate.geometry import Naca5

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / "studies" / "camber"
README = STUDY / "README.md"
#: SHA-256 of the README above "## Files", as committed before S0-thin was fitted.
PINNED = "5f0dcbb47dad0d6806eb8d5a8a94034ce14bfad7942855841a14d949cc56f5f1"
LINES = ("210", "220", "240", "250")


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def text() -> str:
    return README.read_text()


def flat() -> str:
    """The README with each run of white space one space, so a phrase may cross a line break."""
    return re.sub(r"\s+", " ", text())


def table(heading: str) -> list[list[str]]:
    """The cells of the first table from the line that starts with ``heading`` on, header first,
    without the line under the header."""
    lines = text().splitlines()
    start = next(k for k, line in enumerate(lines) if line.strip().startswith(heading))
    found: list[list[str]] = []
    for line in lines[start:]:
        line = line.strip()
        if not line.startswith("|"):
            if found:
                break
            continue
        found.append([cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip("|"))])
    return [found[0], *found[2:]]


def rows(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def degrees(value: float) -> str:
    return f"{value:.3f}°"


def test_the_rule_is_the_text_committed_with_its_sha256():
    design = load("camber_design", STUDY / "design.py")
    data = README.read_bytes()
    assert data.count(design.RULE_ENDS) == 1
    assert design.rule(data) == design.RULE == PINNED


def test_the_rule_ends_where_the_files_begin():
    headings = re.findall(r"^## (.+)$", text(), re.M)
    assert headings[-4:] == ["Files", "The run", "The result", "Changes after the rule"]
    design = load("camber_design", STUDY / "design.py")
    assert design.rule(b"no heading") is None
    assert design.rule(design.RULE_ENDS * 2) is None


def test_the_lines_table_is_thin_airfoil_theory_s_numbers_of_each_line():
    found = table("The lines in thin-airfoil theory")
    assert found[0] == ["Line", "Peak", "At", "Zero-lift angle", "Moment, c/4", "Design lift"]
    expected: list[list[str]] = []
    for line in ("210", "220", "230", "240", "250"):
        section = Naca5(0.12, line=line)
        m, p = thin_airfoil.peak(section)
        numbers = thin_airfoil.numbers(section)
        expected.append(
            [
                line,
                f"{100 * m:.2f}%",
                f"{100 * p:.1f}%",
                degrees(numbers.zero_lift_deg),
                f"{numbers.moment:.4f}",
                f"{numbers.design_lift:.3f}",
            ]
        )
    assert found[1:] == expected


def committed_inputs() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    design = rows(STUDY / "design.csv")
    train = [
        row for row in rows(ROOT / "studies" / "dataset" / "design.csv") if row["set"] == "train"
    ]
    return design, train


def test_the_distances_table_is_each_model_s_d_for_each_line_s_cases():
    design, train = committed_inputs()
    raw = scalar.inputs(train)
    scale = scalar.Scaling.of(raw)
    committed = scalar.distance(scale(thin_airfoil.peak_inputs(design)), scale(raw))
    raw_thin = thin_airfoil.inputs(train)
    scale_thin = scalar.Scaling.of(raw_thin)
    thin = scalar.distance(scale_thin(thin_airfoil.inputs(design)), scale_thin(raw_thin))
    gates = json.loads((ROOT / "studies" / "surrogates" / "gate.json").read_text())["S0"]
    d95 = {quantity: gates[quantity]["gate"]["d_95"] for quantity in ("Cl", "Cd")}
    assert {f"{value:.3f}" for value in d95.values()} == {"0.321"}  # "for lift and drag alike"
    assert "beyond the committed S0's d95 (0.321, for lift and drag alike)" in flat()
    found = table("| Line | d, committed S0")
    assert found[0] == ["Line", "d, committed S0", "Beyond 0.321", "d, S0-thin"]
    expected: list[list[str]] = []
    for k, line in enumerate(LINES):
        block = slice(8 * k, 8 * (k + 1))
        expected.append(
            [
                line,
                f"{committed[block].min():.3f} to {committed[block].max():.3f}",
                str(int((committed[block] > d95["Cl"]).sum())),
                f"{thin[block].min():.3f} to {thin[block].max():.3f}",
            ]
        )
    assert found[1:] == expected


def test_the_training_ranges_named_are_the_training_cases():
    design, train = committed_inputs()
    p = [float(row["p"]) for row in train]
    assert f"(p from {min(p):.3f} to {max(p):.3f})" in flat()
    # Forward of every training section's p: the 210, 220 and 240; the 250 inside.
    peaks = {line: thin_airfoil.peak(Naca5(0.12, line=line))[1] for line in LINES}
    assert [line for line in LINES if peaks[line] < min(p)] == ["210", "220", "240"]
    assert min(p) < peaks["250"] < max(p)
    raw = thin_airfoil.inputs(train)
    low, high = raw.min(axis=0), raw.max(axis=0)
    assert (
        f"zero-lift angles from {low[0]:.2f}° to {high[0]:.3f}°, moments from {low[1]:.4f} to"
        f" {high[1]:.5f}"
    ) in flat()
    lines = thin_airfoil.inputs(design)
    assert (low[:2] < lines[:, :2]).all() and (lines[:, :2] < high[:2]).all()


def test_the_design_s_numbers_are_design_py_s():
    design = load("camber_design", STUDY / "design.py")
    words = flat()
    assert f"{len(design.LINES) * design.PER_LINE} cases, {design.PER_LINE} on each of the" in words
    assert f"scipy's, seed {design.SEED})" in words
    assert "in the order 210, 220, 240, 250" in words and design.LINES == LINES
    t, alpha, re_ = design.SPACE["t"], design.SPACE["alpha_deg"], design.SPACE["reynolds"]
    assert (
        f"(t from {t[0]:.2f} to {t[1]:.2f}, α from {alpha[0]:.0f} to {alpha[1]:.0f} degrees, Re"
        f" from {re_[0] / 1e6:.0f} to {re_[1] / 1e6:.0f} million)"
    ) in words
    assert "(`210xx-001` to `250xx-008`)" in words
    names = [row["name"] for row in rows(STUDY / "design.csv")]
    assert (names[0], names[-1]) == ("210xx-001", "250xx-008")
    assert f"All {3 * len(names)} grids of the design, three levels for each case" in words


def test_the_threads_named_are_fit_py_s():
    pytest.importorskip("sklearn")  # fit.py imports scikit-learn
    fit = load("surrogates_fit_for_readme", ROOT / "studies" / "surrogates" / "fit.py")
    assert f"with the BLAS on {fit.THREADS} threads" in flat()


def test_the_rule_s_constants_are_the_code_s():
    words = flat()
    assert (
        f"{judge.RESAMPLES:,} resamples of the cases, drawn by numpy's `default_rng({judge.SEED})`"
        in words
    )
    assert "|E| ≤ 0.01 in lift and |E| ≤ 0.02 |φ1| in drag" in words
    assert (scalar.LIFT_TOLERANCE, scalar.DRAG_TOLERANCE) == (0.01, 0.02)
    assert (
        f"S ± {judge.COVERAGE_WIDTH}σ: the share of cases with |E| ≤ {judge.COVERAGE_WIDTH}σ"
        in words
    )
    assert f"where fewer than {judge.PERCENTILE_CASES} cases have a U" in words
    assert "the 2.5th and 97.5th percentiles" in words
    assert re.search(
        r"low, high = np\.percentile\(values, \[2\.5, 97\.5\]\)",
        (ROOT / "src" / "foam_surrogate" / "judge.py").read_text(),
    )


def three(value: float) -> str:
    return f"{value:.3g}"


def test_the_committed_s0_s_rows_of_the_probe_s_table_are_its_committed_results():
    results = json.loads((ROOT / "studies" / "surrogates" / "results.json").read_text())
    found = table("| Set | Quantity | Model")
    assert found[0] == [
        "Set",
        "Quantity",
        "Model",
        "Median of \\|E\\|/U (95% interval)",
        "Within U",
        "Within the tolerance",
    ]
    committed = [row for row in found[1:] if row[2] == "S0, as committed"]
    assert len(committed) == 4 and len(found) == 9
    for row in committed:
        quantity = {"lift": "Cl", "drag": "Cd"}[row[1]]
        numbers = results["question1"]["S0"][quantity][row[0]]["all"]
        median = numbers["ratio_median"]
        within_u, tolerance = numbers["within_error_bar"], numbers["within_tolerance"]
        assert row[3:] == [
            f"{three(median['value'])} ({three(median['low'])} to {three(median['high'])})",
            f"{within_u['count']} of {within_u['cases']}",
            f"{tolerance['count']} of {tolerance['cases']}",
        ]
    lift = results["question1"]["S0"]["Cl"]["230xx"]["all"]["ratio_median"]["value"]
    assert f"lift error was {round(lift)} times the CFD's error bar" in flat()


def test_the_cost_named_is_the_230xx_set_s():
    manifest = [
        row for row in rows(ROOT / "studies" / "dataset" / "manifest.csv") if row["set"] == "230xx"
    ]
    mean = sum(float(row["core_seconds"]) for row in manifest) / len(manifest)
    assert len(manifest) == 30
    assert f"took {mean:,.0f} core-seconds a case, so the 32 cases need about" in flat()
    assert f"about {32 * mean / 3600:.0f} core-hours" in flat()


def test_the_run_s_numbers_are_the_dataset_s():
    dataset = load("dataset_generate_for_readme", ROOT / "studies" / "dataset" / "generate.py")
    run = load("camber_run_for_readme", STUDY / "run.py")
    words = flat()
    caps = dataset.ITERATIONS
    assert caps["medium"] == caps["fine"]
    assert (
        f"at the dataset's caps ({caps['coarse']:,} iterations on the coarse grid,"
        f" {caps['medium']:,} on the medium and on the fine), {dataset.WORKERS} at once" in words
    )
    assert dataset.RUN_ON_FACTOR == 2 and "runs on once, to twice its cap" in words
    assert run.RUN_ON == dataset.RUN_ON_LEVELS == ("coarse", "medium")
    assert f"every level of its {dataset.CHECK_COUNT} cases nearest zero lift" in words
    manifest = rows(ROOT / "studies" / "dataset" / "manifest.csv")
    checks = [row for row in manifest if row["check"] == "True"]
    assert len(checks) == dataset.CHECK_COUNT
    assert not [row for row in checks if row["set"] == "230xx"]
    assert "none of them was a 230xx case" in words
    sets = [row for row in manifest if row["set"] == "230xx"]
    hours = 32 * sum(float(row["core_seconds"]) for row in sets) / len(sets) / 3600
    assert f"the run takes about {round(hours / dataset.WORKERS)} hours" in words


@pytest.mark.parametrize(
    "name",
    [
        "design.py",
        "fit_thin.py",
        "predict_design.py",
        "design.csv",
        "run.py",
        "answer.py",
        "figure.py",
        "lift.png",
        "predict_judged.py",
        "judged.csv",
        "families.py",
        "families.png",
    ],
)
def test_every_file_the_readme_names_is_there(name: str):
    assert f"`{name}`" in text()
    assert (STUDY / name).exists()
