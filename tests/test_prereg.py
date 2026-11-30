"""The pre-registration, ``prereg.md``: its text is the one committed before any surrogate was
trained on the dataset, and every number in its data sections comes from a committed file."""

from __future__ import annotations

import csv
import hashlib
import re
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from foam_surrogate.geometry import Naca5
from foam_surrogate.readme import unbacked

ROOT = Path(__file__).resolve().parent.parent
PREREG = ROOT / "prereg.md"
DATASET = ROOT / "studies" / "dataset"
#: Names that carry digits but are not numbers.
NAMES = ("NACA 230", "230xx", "Naca5")
#: The heading below which changes made after training are listed: everything above it is pinned.
CHANGES = b"\n## Changes after training\n"
#: SHA-256 of prereg.md as committed before any surrogate was trained on the dataset, up to
#: CHANGES.
PINNED = "107052a8478469cd1a9f486722bf3cd587c635b07a6a5722529b2cc04210fa11"
SETS = ("train", "validation", "test", "thick", "high-alpha", "230xx")
HEADER = (
    "| Set | Cases | Flagged | Lift without U_num | Drag without U_num | Lift without φ_ext "
    "| Drag without φ_ext | Used for |"
)
#: The distance of question 3: the mean over this many nearest training cases.
NEAREST = 5


def rows(name: str) -> list[dict[str, str]]:
    with (DATASET / name).open() as f:
        return list(csv.DictReader(f))


def error_bar(row: dict[str, str], quantity: str) -> float | None:
    """U = sqrt(U_num^2 + U_it^2) of a case's quantity, U_it being U_num times the larger of the
    fine level's u_it and last-third change ratios (the change alone where foam-verify gave no
    u_it); none without U_num."""
    if not row[f"{quantity}_u_num"]:
        return None
    u_num = float(row[f"{quantity}_u_num"])
    ratios = [row[f"{quantity}_fine_{part}_ratio"] for part in ("u_it", "tail")]
    u_it = u_num * max(float(ratio) for ratio in ratios if ratio)
    return float(np.hypot(u_num, u_it))


def mean_line_230() -> tuple[float, float]:
    """The 230 mean line's maximum camber and its chordwise position."""
    x = np.linspace(0.0, 1.0, 1_000_001)
    camber = Naca5(0.12).camber(x)[0]
    at = int(np.argmax(camber))
    return float(camber[at]), float(x[at])


def inputs(design: list[dict[str, str]], name: str) -> npt.NDArray[np.float64]:
    """A set's inputs m, p, t, alpha and log10 Re; the 230 mean line's camber for a 230xx case."""
    m230, p230 = mean_line_230()
    return np.array(
        [
            [
                float(r["m"]) if r["m"] else m230,
                float(r["p"]) if r["p"] else p230,
                float(r["t"]),
                float(r["alpha_deg"]),
                np.log10(float(r["reynolds"])),
            ]
            for r in design
            if r["set"] == name
        ]
    )


def distances(design: list[dict[str, str]]) -> dict[str, npt.NDArray[np.float64]]:
    """Each set's distance d: the mean Euclidean distance from a case's inputs, mapped to [0, 1]
    by the training set's extremes without clipping, to its nearest training cases."""
    train = inputs(design, "train")
    low, high = train.min(axis=0), train.max(axis=0)
    scaled = (train - low) / (high - low)
    out: dict[str, npt.NDArray[np.float64]] = {}
    for name in SETS[1:]:
        cases = (inputs(design, name) - low) / (high - low)
        apart = np.linalg.norm(cases[:, None, :] - scaled[None, :, :], axis=2)
        out[name] = np.sort(apart, axis=1)[:, :NEAREST].mean(axis=1)
    return out


def outside(design: list[dict[str, str]], name: str) -> int:
    """How many of a set's cases lie outside the training set's range in at least one input."""
    train = inputs(design, "train")
    cases = inputs(design, name)
    return int(((cases < train.min(axis=0)) | (cases > train.max(axis=0))).any(axis=1).sum())


def listed(names: list[str]) -> str:
    return ", ".join(names[:-1]) + " and " + names[-1]


@cache
def claims() -> dict[str, list[str]]:
    """The sentences of the data sections that carry a number, written from the design, the
    manifest and the 230 mean line."""
    design, manifest = rows("design.csv"), rows("manifest.csv")
    cases = Counter(r["set"] for r in design)
    table = [HEADER]
    for name in SETS:
        of = [r for r in manifest if r["set"] == name]
        counts = [
            cases[name],
            sum(r["flagged"] == "True" for r in of),
            *(
                sum(not r[f"{q}_{column}"] for r in of)
                for column in ("u_num", "phi_ext")
                for q in ("Cl", "Cd")
            ),
        ]
        table.append(f"| {name} | " + " | ".join(str(count) for count in counts) + " |")
    no_u_it = {
        q: sum(bool(r[f"{q}_u_num"]) and not r[f"{q}_fine_u_it_ratio"] for r in manifest)
        for q in ("Cl", "Cd")
    }
    m230, p230 = mean_line_230()
    apart = distances(design)
    farthest = float(apart["validation"].max())
    far = {name: int((apart[name] > farthest).sum()) for name in ("thick", "high-alpha")}
    assert all(outside(design, name) == cases[name] for name in ("thick", "high-alpha", "230xx"))
    checks = [r["name"] for r in manifest if r["check"] == "True"]
    held_out = sorted(r["name"] for r in manifest if r["check"] == "True" and r["set"] != "train")
    train = [r for r in manifest if r["set"] == "train"]
    lift = [u for r in train if (u := error_bar(r, "Cl")) is not None]
    drag = [
        100 * u / abs(float(r["Cd_fine"])) for r in train if (u := error_bar(r, "Cd")) is not None
    ]
    coarse = {
        q: [float(r[f"{q}_coarse"]) - float(r[f"{q}_phi_ext"]) for r in train if r[f"{q}_phi_ext"]]
        for q in ("Cl", "Cd")
    }
    return {
        "The data": [
            f"The {len(design)} cases of",
            *table,
            f"{no_u_it['Cl']} lift values and {no_u_it['Cd']} drag value",
            f"{m230:.2%} of the chord at {p230:.0%}",
            f"{far['thick']} of the {cases['thick']} thick cases and {far['high-alpha']} of the"
            f" {cases['high-alpha']} high-alpha cases lie farther from their {NEAREST} nearest"
            f" training cases than any validation case does ({farthest:.2f} on the scaled inputs)",
            f"as does {outside(design, 'test')} test case",
        ],
        "What was known before training": [
            f"over all {len(manifest)} cases",
            f"the {len(checks)} cases nearest zero lift, {len(held_out)} of them held out:"
            f" {listed(held_out)}",
            f"On the training set, U is a median {np.median(lift):.2g} in lift"
            f" ({np.percentile(lift, 95):.2g} at its 95th percentile)",
            f"a median {np.median(drag):.1f}% of drag ({np.percentile(drag, 95):.1f}% at its 95th"
            " percentile)",
            f"|Cl| is a median {np.median([abs(float(r['Cl_fine'])) for r in train]):.2f} and Cd a"
            f" median {np.median([float(r['Cd_fine']) for r in train]):.3g}",
            *(
                f"{lead}a mean of {np.mean(errors):.2g} with a standard deviation of"
                f" {np.std(errors, ddof=1):.2g} in {word} ({len(errors)} cases)"
                for lead, word, errors in (
                    (
                        "On the training set, the coarse grid's value less φ_ext has ",
                        "lift",
                        coarse["Cl"],
                    ),
                    ("", "drag", coarse["Cd"]),
                )
            ),
        ],
    }


def prereg_with(text: str, claim: str, changed: str) -> str:
    """``text`` with ``claim``, wherever its lines wrap, replaced by ``changed``."""
    pattern = r"\s+".join(map(re.escape, claim.split()))
    edited, count = re.subn(pattern, changed.replace("\\", r"\\"), text, count=1)
    assert count == 1, claim
    return edited


def test_the_prereg_above_its_changes_is_the_text_committed_before_training():
    text = PREREG.read_bytes()
    assert text.count(CHANGES) == 1
    assert hashlib.sha256(text.split(CHANGES)[0]).hexdigest() == PINNED


def test_every_number_in_the_prereg_s_data_sections_comes_from_a_committed_file():
    assert unbacked(PREREG.read_text(), claims(), NAMES) == []


def test_any_changed_digit_in_a_data_claim_is_caught():
    text = PREREG.read_text().replace("**", "")
    for said in claims().values():
        for claim in said:
            for found in re.finditer(r"\d", claim):
                at = found.start()
                changed = claim[:at] + str((int(claim[at]) + 1) % 10) + claim[at + 1 :]
                edited = prereg_with(text, claim, changed)
                assert unbacked(edited, claims(), NAMES) != [], changed


@pytest.mark.parametrize(
    ("claim", "changed"),
    [
        ("| Cases | Flagged |", "| Flagged | Cases |"),
        ("On the training set, U is", "On the test set, U is"),
        ("The flagged cases stay in", "The 999 flagged cases stay in"),
        ("The flagged cases stay in", "The [999](999) flagged cases stay in"),
        ("their 5 nearest training cases", "their five nearest training cases"),
    ],
)
def test_a_swapped_column_a_wrong_set_an_extra_number_or_a_word_for_one_is_caught(
    claim: str, changed: str
):
    edited = prereg_with(PREREG.read_text(), claim, changed)
    assert unbacked(edited, claims(), NAMES) != []
