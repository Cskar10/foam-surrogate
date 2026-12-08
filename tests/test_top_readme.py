"""The top README's results: every number in them comes from a committed file."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import re
import statistics
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from foam_surrogate.readme import numbers, unbacked, where
from foam_surrogate.scalar import DRAG_TOLERANCE, LIFT_TOLERANCE

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "studies" / "dataset"
SURROGATES = ROOT / "studies" / "surrogates"
#: Names that carry digits, set apart by a space or a hyphen, but are not numbers.
NAMES = ("NACA 0012", "NACA 4-digit", "NACA 230")


def table_script() -> ModuleType:
    """``studies/surrogates/table.py``, which writes the first table from ``results.json``."""
    spec = importlib.util.spec_from_file_location("surrogates_table", SURROGATES / "table.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def results() -> dict[str, object]:
    return json.loads((SURROGATES / "results.json").read_text())


def rows(name: str) -> list[dict[str, str]]:
    with (DATASET / name).open() as f:
        return list(csv.DictReader(f))


def way(deviation: float) -> str:
    """A deviation in percent as the README words it: ``0.20% below``."""
    return f"{abs(deviation):.2f}% {'below' if deviation < 0 else 'above'}"


def claims() -> dict[str, list[str]]:
    """The sentences of each results section that carry a number, written from the committed
    files: the surrogates' results and tolerances, the manifests and their summary, the NACA 0012
    check and the timing study's size."""
    counts = json.loads((DATASET / "summary.json").read_text())
    sets = counts["sets"]
    final, caps = rows("manifest.csv"), rows("manifest-caps.csv")
    families = Counter(r["family"] for r in final)
    drag = [100 * float(r["Cd_u_num"]) / abs(float(r["Cd_fine"])) for r in final if r["Cd_u_num"]]
    lift = [float(r["Cl_u_num"]) for r in final if r["Cl_u_num"]]
    check = json.loads((ROOT / "studies" / "naca0012" / "check.json").read_text())
    at_10 = {c["quantity"]: c for c in check["checks"] if c["alpha_deg"] == 10.0}
    cl, cd = at_10["Cl"], at_10["Cd"]
    assert cl["passed"] and cd["passed"]
    assert cl["compared_is"] == cd["compared_is"] == "phi_ext"  # the extrapolated values
    sized = json.loads((ROOT / "studies" / "timing" / "timings.json").read_text())["dataset"]
    seconds = [float(r["core_seconds"]) for r in caps]
    case = math.fsum(seconds) / len(seconds)
    by_name = {r["name"]: r for r in caps}

    def took(row: dict[str, str], level: str) -> float:
        """A run-on's own solver seconds: its level's of record less those at the cap."""
        cap = by_name[row["name"]][f"{level}_solver_seconds"]
        return float(row[f"{level}_solver_seconds"]) - float(cap)

    ran_on = math.fsum(took(r, level) for r in final for level in r["ran_on"].split())
    (cpu,) = {r["cpu"] for r in [*caps, *final]}
    (out,) = {sets[name]["cases"] for name in ("thick", "high-alpha", "230xx")}
    first = table_script()
    return {
        "The result so far": [
            f"within {LIFT_TOLERANCE:g} in lift and {DRAG_TOLERANCE:.0%} of the fine grid's value "
            "in drag",
            first.START,
            *first.HEADER,
            *first.rows(results()),
            f"The dataset holds {counts['cases']} cases: {families['4-digit']} NACA 4-digit "
            f"sections and {families['230xx']} of the NACA 230 series",
            f"{sets['train']['cases']} are for training, {sets['validation']['cases']} for "
            f"validation and {sets['test']['cases']} for testing, and three sets of {out} each",
            f"drag on {len(drag)} of the {counts['cases']} cases and lift on {len(lift)}",
            f"a median {statistics.median(drag):.2f}% of drag and at most {max(drag):.2f}%",
            f"a median {statistics.median(lift):.2g} in Cl and at most {max(lift):.2g}",
            f"{counts['flagged']} of the {counts['cases']} cases are still flagged",
            f"At {cl['alpha_deg']:g} degrees the extrapolated lift is "
            f"{way(cl['deviation_percent'])} TMR's",
            "after that correction, measured with a compressible solver "
            f"({way(cl['uncorrected_deviation_percent'])} without it)",
            f"extrapolated drag {way(cd['deviation_percent'])} "
            f"({way(cd['deviation_with_drag_ratio_percent'])} with drag's own measured ratio "
            "applied)",
            f"inside tolerances of {cl['tolerance']} and {cd['tolerance']}",
        ],
        "What it cost": [
            f"the dataset ran {sized['concurrency']} single-core OpenFOAM runs at once (the timing "
            f"study's choice) on an {cpu}",
            f"A case cost a mean {case:,.0f} core-seconds at its caps, "
            f"{case / sized['case_seconds'] - 1:.0%} more than the {sized['case_seconds']:,.0f} "
            "it was sized on",
            f"{math.fsum(seconds) / 3600:,.0f} core-hours at the caps and {ran_on / 3600:,.0f} "
            "more for the run-ons",
        ],
    }


def problems(readme: str) -> list[tuple[str, str]]:
    """What the results sections say that no committed file backs: each claim not found whole,
    and each number left over once every claim is taken out of its section."""
    return unbacked(readme, claims(), NAMES)


def test_every_number_in_the_readme_s_results_comes_from_a_committed_file():
    assert problems((ROOT / "README.md").read_text()) == []


@pytest.mark.parametrize(
    ("text", "claim", "at"),
    [
        ("lift on 761.", "lift on 761", 0),
        ("lift on 761, and", "lift on 761", 0),
        ("(lift on 761)", "lift on 761", 1),
        ("lift on 761", "lift on 761", 0),
        ("the (263 of the 790", "263 of the 790", 5),
        ("they were.\n263 of the 790", "263 of the 790", 11),
        ("lift on 761,000.", "lift on 761", -1),
        ("lift on 7610.", "lift on 761", -1),
        ("lift on 761k.", "lift on 761", -1),
        ("lift on 761 thousand.", "lift on 761", -1),
        ("lift on 761 %.", "lift on 761", -1),
        ("lift on 761.5.", "lift on 761", -1),
        ("at most 0.053%.", "at most 0.053", -1),
        ("at most 0.053 per cent.", "at most 0.053", -1),
        ("they were. -263 of the 790", "263 of the 790", -1),
        ("they were. ~263 of the 790", "263 of the 790", -1),
        ("they were. \u00b1263 of the 790", "263 of the 790", -1),
        ("they were.263 of the 790", "263 of the 790", -1),
    ],
)
def test_a_claim_stands_whole_only_where_nothing_carries_its_number_on(
    text: str, claim: str, at: int
):
    assert where(text, claim) == at


def test_a_number_after_a_comma_or_inside_a_name_is_seen():
    assert numbers("iterations,3000, its cap") == ["3000"]
    assert numbers("the NACA 230,000 camber line", NAMES) == ["000"]
    assert numbers("4,511 and 52,480, 3 and 1.5") == ["4,511", "52,480", "3", "1.5"]


def test_a_link_s_text_is_left_out_only_where_it_is_the_path_it_links_to():
    assert numbers("[studies/naca0012](studies/naca0012/README.md) and [999](999)") == ["999"]


def readme_with(edit: Callable[[str], str], claim: str) -> str:
    """The README without bold, with ``claim`` (wherever its lines wrap) replaced by
    ``edit(claim)``."""
    readme = (ROOT / "README.md").read_text().replace("**", "")
    pattern = r"\s+".join(map(re.escape, claim.split()))
    edited, count = re.subn(pattern, lambda found: edit(found.group(0)), readme, count=1)
    assert count == 1, claim
    return edited


def number_claims(at_end: bool) -> list[str]:
    """The README's claims that end (or start) in a number."""
    said = [claim for claims_of in claims().values() for claim in claims_of]
    return [claim for claim in said if (claim[-1] if at_end else claim[0]).isdigit()]


@pytest.mark.parametrize("unit", ["0", ",000", ".5", "k", "%", " thousand", " %", " per cent"])
def test_a_digit_or_unit_after_any_claim_s_number_is_caught(unit: str):
    for claim in number_claims(at_end=True):
        assert problems(readme_with(lambda text: text + unit, claim)) != [], claim


@pytest.mark.parametrize("sign", ["1", "-", "\u2212", "~", "<", "\u00b1", "\u2013"])
def test_a_digit_or_sign_before_any_claim_s_number_is_caught(sign: str):
    for claim in number_claims(at_end=False):
        assert problems(readme_with(lambda text: sign + text, claim)) != [], claim


def test_emphasis_does_not_change_a_claim():
    # **761** says 761.
    for claim in number_claims(at_end=True):
        edited = readme_with(lambda text: re.sub(r"(\S+)$", r"**\1**", text), claim)
        assert problems(edited) == [], claim


def test_the_readme_holds_the_first_table_as_table_py_writes_it_from_the_committed_results():
    readme = (ROOT / "README.md").read_text()
    assert table_script().written(readme, results()) == readme


def test_a_digit_changed_anywhere_in_the_first_table_is_caught():
    readme = (ROOT / "README.md").read_text()
    for row in table_script().rows(results()):
        assert readme.count(row) == 1, row
        for at, character in enumerate(row):
            if character.isdigit():
                changed = row[:at] + str((int(character) + 1) % 10) + row[at + 1 :]
                assert problems(readme.replace(row, changed)) != [], changed
