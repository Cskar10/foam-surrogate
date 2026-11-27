"""The top README's results: every number in them comes from a committed file."""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "studies" / "dataset"
#: Names that carry digits, set apart by a space or a hyphen, but are not numbers.
NAMES = ("NACA 0012", "NACA 4-digit", "NACA 230")


def section(readme: str, title: str) -> str:
    """The text of the README's section ``## title``, up to the next section."""
    heading = f"\n## {title}\n"
    assert heading in readme, f"the README has no section {title!r}"
    return readme.split(heading, 1)[1].split("\n## ", 1)[0]


def numbers(text: str) -> list[str]:
    """The numbers in Markdown text, digits joined to a word included, leaving out link targets,
    a link's text where it repeats the start of its target (``[studies/naca0012](studies/...)``)
    and the names in ``NAMES``. Numbers written as words are not seen."""

    def link(found: re.Match[str]) -> str:
        shown, target = found.group(1), found.group(2)
        return "" if target.startswith(shown) else shown

    text = re.sub(r"!?\[([^\]]*)\]\(([^)]*)\)", link, text)
    for name in NAMES:
        text = text.replace(name, "")
    return re.findall(r"(?<![\d,])(?<!\d\.)\d+(?:,\d{3})*(?:\.\d+)?", text)


def rows(name: str) -> list[dict[str, str]]:
    with (DATASET / name).open() as f:
        return list(csv.DictReader(f))


def way(deviation: float) -> str:
    """A deviation in percent as the README words it: ``0.20% below``."""
    return f"{abs(deviation):.2f}% {'below' if deviation < 0 else 'above'}"


def claims() -> dict[str, list[str]]:
    """The sentences of each results section that carry a number, written from the committed
    files: the manifests and their summary, the NACA 0012 check and the timing study's size."""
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
    return {
        "The result so far": [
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
            f"({way(cd['deviation_with_drag_ratio_percent'])} with the same correction)",
            f"inside tolerances of {cl['tolerance']} and {cd['tolerance']}",
        ],
        "What it cost": [
            f"the dataset ran {sized['concurrency']} single-core OpenFOAM runs at once on an {cpu}",
            f"A case cost {case:,.0f} core-seconds at its caps, "
            f"{case / sized['case_seconds'] - 1:.0%} more than the {sized['case_seconds']:,.0f} "
            "it was sized on",
            f"{math.fsum(seconds) / 3600:,.0f} core-hours at the caps and {ran_on / 3600:,.0f} "
            "more for the run-ons",
        ],
    }


def test_every_number_in_the_readme_s_results_comes_from_a_committed_file():
    # Each claim is taken out of its section as it is found: a number left over has no file.
    readme = (ROOT / "README.md").read_text()
    for title, said in claims().items():
        rest = " ".join(section(readme, title).split())  # on one line: a claim may wrap
        for claim in said:
            assert claim in rest, (title, claim)
            rest = rest.replace(claim, " ", 1)
        assert numbers(rest) == [], (title, numbers(rest))
