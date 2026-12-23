"""The demo page (``demo/index.html``) end to end, in headless Chrome, against the committed files.

The page is served from ``demo/`` on the loopback, and ``demo_page.mjs`` beside this file drives
it over Chrome's DevTools protocol: for each design it sets the page's sliders and buttons to the
design's numbers, as a reader would, and reads back every output the page shows. The designs are
the 322 cases with a committed prediction of S0-thin (its 50 validation cases, the dataset's 240
judged cases, predicted after the camber study's answer, and the camber study's 32) and question
4's 12 candidates, each as the file it comes from gives it. Every number read back is held to
the committed files: the design to that file, each slider's range to the week's plan and the
buttons' labels to the series and the line; S0-thin's lift and drag, their bands S +- 1.96
sigma, L/D and d to its committed predictions (at the candidates, which have none, to model.js run
apart from the page, under Node, as ``test_demo_model.py`` holds it at the 322); each gate's flag,
score and signals to ``scalar.Gate`` on those spreads and distances, with the thresholds of
``studies/camber/gate.json``; each band's measured coverage to the counts worked out from
``judged.csv`` and the dataset's manifest, or read from the camber study's ``results.json``; the
training range marked on each slider, shaded as Chrome paints it, and said where a value lies
outside it, to the training cases' extremes in the manifest; and the nearest verified case, which
at each of these designs is the case itself, to its row of the manifest it was solved in. The
page's text outside its outputs is the same at every design, each figure in it from where the
page takes it and the sentences that state a result word for word. The pressure panel's numbers
and its plots are held by ``test_demo_pressure.py`` and the live curves, with the count of the
page's predictions, by ``test_demo_curves.py``, from the same reading. So of the numbers the page
shows in figures two alone escape these checks: the time its live predictions took, and the CPU
time of the nearest verified case. Skipped where ``node`` or Chrome is not found.
"""

from __future__ import annotations

import contextlib
import csv
import functools
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
from collections.abc import Generator
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest

from foam_surrogate import judge, thin_airfoil
from foam_surrogate.geometry import MEAN_LINES
from foam_surrogate.scalar import NEAREST, Gate

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"
CAMBER = ROOT / "studies" / "camber"
DATASET = ROOT / "studies" / "dataset"
SURROGATES = ROOT / "studies" / "surrogates"
DRIVER = Path(__file__).resolve().with_name("demo_page.mjs")
MODEL_HARNESS = Path(__file__).resolve().with_name("demo_model.mjs")
MODEL = "S0-thin"
#: Chrome's names on a PATH, tried in turn where the CHROME variable does not name it.
CHROMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome")
#: The committed files of S0-thin's predictions, each with its column of d.
PREDICTIONS = (
    (CAMBER / "validation.csv", "d"),
    (CAMBER / "judged.csv", f"{MODEL}_d"),
    (CAMBER / "predictions.csv", f"{MODEL}_d"),
)
#: Each case's manifest: the dataset's, question 4's re-run and the camber study's.
MANIFESTS = (
    DATASET / "manifest.csv",
    SURROGATES / "rerun" / "manifest.csv",
    CAMBER / "manifest.csv",
)
#: The page's minus sign.
MINUS = "\u2212"
#: How far model.js may lie from S0-thin's committed predictions, as test_demo_model.py holds it:
#: a mean's difference by quantity, and a spread's as a share of the committed one.
MEAN = {"Cl": 1e-7, "Cd": 2e-10}
SIGMA = 2e-6
DISTANCE = 1e-13
#: The decimals the page shows each kind of number to, and the factor from the committed value to
#: the one shown: a share in per cent, a Reynolds number in millions.
FIGURES: dict[str, tuple[int, float]] = {
    "m": (2, 100.0),
    "p": (3, 1.0),
    "t": (2, 100.0),
    "alpha": (2, 1.0),
    "re": (2, 1e-6),
    "Cl": (4, 1.0),
    "Cd": (6, 1.0),
    "ld": (1, 1.0),
    "d": (3, 1.0),
}
#: Where each family's band coverage was counted, and when, in the page's words.
WHERE = {
    "4-digit": "the test set",
    "230xx": "the 230xx set",
    **{f"{line}xx": f"the camber study's {line}xx cases" for line in ("210", "220", "240", "250")},
}
WHEN = {
    "4-digit": "predicted after the fact",
    "230xx": "predicted after the fact",
    **{f"{line}xx": "reported beside its answer" for line in ("210", "220", "240", "250")},
}
#: The outputs the page shows at every design; then those it shows for a 4-digit section's
#: controls, for a 5-digit one's, and for the nearest case's design when it is a 4-digit section.
SHOWN = {
    "family",
    "t",
    "alpha",
    "re",
    *(f"{kind}-{end}" for kind in ("t", "alpha", "re") for end in ("lo", "hi")),
    "train-count",
    "case-count",
    *(f"live-{part}" for part in ("count", "took", "total", "angles")),
    "ld",
    "d",
    *(
        f"{q}{part}"
        for q in ("Cl", "Cd")
        for part in ("", "-band", "-held", "-cases", "-where", "-when")
    ),
    *(
        f"{q}-{part}"
        for q in ("Cl", "Cd")
        for part in ("flag", "g", "signal", "sigma-ratio", "d-ratio")
    ),
    *(
        f"near-{part}"
        for part in ("name", "set", "family", "t", "alpha", "re", "Cl", "Cd", "flag", "distance")
    ),
    "near-minutes",
    *(
        f"cp-{part}"
        for part in ("name", "set", "family", "m", "p", "t", "alpha", "re", "flag", "distance")
    ),
    *("cp-count", "cp-held", "cp-faces"),
}
FOUR_DIGIT = {"m", "p", "m-lo", "m-hi", "p-lo", "p-hi"}
FIVE_DIGIT = {"line"}
NEAR_FOUR_DIGIT = {"near-m", "near-p"}
#: Each slider's range, as the week's plan sets it (m 0 to 8%, p 0.2 to 0.6, t 8% to 24%,
#: alpha -4 to 14 degrees, Re 2 to 6 million): the design files' column it sets, and its ends as
#: the page's HTML writes them.
SLIDERS = {
    "m": ("m", "0", "0.08"),
    "p": ("p", "0.2", "0.6"),
    "t": ("t", "0.08", "0.24"),
    "alpha": ("alpha_deg", "-4", "14"),
    "re": ("reynolds", "2000000", "6000000"),
}
#: What a slider's readout adds where its value lies outside the training cases' range.
BEYOND = "this value lies outside it"
#: The gate's verdict as the page words it, by whether the gate flags the prediction.
VERDICT = {True: "possible result", False: "trusted result"}
#: The paragraph under the cards as a reader sees it, d's output as {d}: what each of the gate's
#: verdicts means, word for word and nothing else.
EXPLAINED = (
    "d = {d}: the mean distance from this design to its 5 nearest training cases, in S0-thin's"
    " inputs scaled by the training cases' extremes. The gate calls a prediction a"
    f" {VERDICT[True]} when σ or d exceeds its threshold, and a {VERDICT[False]} when both are at"
    " or below theirs. The thresholds are the 95th percentile of each over those of S0-thin's"
    f" validation predictions that lie within the engineering tolerance. A {VERDICT[False]} is no"
    f" promise that the prediction is right, and a {VERDICT[True]} can be right too."
)
#: The labels of the series' buttons.
SERIES = {"4-digit": "NACA 4-digit", "5-digit": "NACA 5-digit"}
#: How far, in pixels, an end of a slider's painted shading may lie from where its thumb's centre
#: stands at that end of the training range: Chrome lays the thumb out in 1/64 px.
SHADED = 0.1
#: How long the driver may take for all the designs.
TIMEOUT = 600

Row = dict[str, str]


def rows(path: Path) -> list[Row]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class Case(NamedTuple):
    """A design the page is set to: its name; its design as its file gives it (its numbers as
    text, m and p empty for a 5-digit section); S0-thin's prediction there (Cl, Cd, each with its
    ``_sigma``, and d), committed or model.js's; and its row of the manifest it was solved in."""

    name: str
    design: Row
    predicted: dict[str, float]
    solved: Row


def designed(row: Row) -> Row:
    return {key: row[key] for key in ("family", "m", "p", "t", "alpha_deg", "reynolds")}


def numeric(design: Row) -> dict[str, Any]:
    """A design as model.js takes it: numbers, and m and p None for a 5-digit section."""
    return {
        "family": design["family"],
        **{key: float(design[key]) if design[key] else None for key in ("m", "p")},
        **{key: float(design[key]) for key in ("t", "alpha_deg", "reynolds")},
    }


def modelled(node: str, designs: list[Row]) -> list[dict[str, float]]:
    """model.js's predictions of designs (Cl, Cd, each with its ``_sigma``, and d), run under
    Node apart from the page."""
    done = subprocess.run(
        [node, str(MODEL_HARNESS), str(DEMO / "data" / "s0-thin.json")],
        input=json.dumps([numeric(design) for design in designs]),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    out: list[dict[str, Any]] = json.loads(done.stdout)
    return [
        {
            **{f"{q}{part}": found[q][key] for q in ("Cl", "Cd") for part, key in PARTS},
            "d": found["d"],
        }
        for found in out
    ]


#: A prediction's parts, as the committed files name them and as model.js does.
PARTS = (("", "mean"), ("_sigma", "sigma"))


def cases(node: str | None) -> list[Case]:
    """The designs the page is set to, in order: the cases with a committed prediction of S0-thin,
    then the candidates, whose prediction is model.js's (none without ``node``)."""
    designs = {row["name"]: row for row in rows(DATASET / "design.csv")}
    designs |= {row["name"]: row for row in rows(CAMBER / "design.csv")}
    solved = {row["name"]: row for path in MANIFESTS for row in rows(path)}
    found: list[Case] = []
    for path, distance in PREDICTIONS:
        for row in rows(path):
            predicted = {
                f"{q}{part}": float(row[f"{MODEL}_{q}{part}"])
                for q in ("Cl", "Cd")
                for part, _ in PARTS
            }
            predicted["d"] = float(row[distance])
            name = row["name"]
            found.append(Case(name, designed(designs[name]), predicted, solved[name]))
    candidates = rows(SURROGATES / "search" / "candidates.csv")
    picked = [designed({**row, "family": solved[row["name"]]["family"]}) for row in candidates]
    none: list[dict[str, float]] = [{} for _ in picked]
    out = modelled(node, picked) if node is not None else none
    for row, design, predicted in zip(candidates, picked, out, strict=True):
        found.append(Case(row["name"], design, predicted, solved[row["name"]]))
    return found


class Controls(NamedTuple):
    """What the controls showed at a design: the label of each button chosen, by its group, and
    each shown slider's range (its min, max and step) and its marks of the training range (from
    and to, shares of its range), as the page holds them."""

    labels: dict[str, str]
    sliders: dict[str, dict[str, str]]


class Page(NamedTuple):
    """What the page showed: on opening, how many predictions it said it had made, its outputs
    without a text and its charts; each case with its outputs' text by name, how many changes of a
    control the driver made to come to it, its controls, its text outside its outputs, the paragraph
    under the cards as a reader saw it there, the pressure plots (their size, each axis's ticks as
    drawn and each curve's path) and the live curves' two plots, lift's and drag's, each its title
    and its drawing, read alike; its text as a reader saw it after the last design (its outputs by
    name), the paint of the plots' curves and of the key's samples, where a reader met each curve
    then, each slider's shading (its track's computed background, the track's width, and the thumb's
    centre at the training range's low and high ends, in pixels from the track's left end), and
    every error it reported."""

    opened: dict[str, Any]
    readings: list[tuple[Case, dict[str, str]]]
    changes: list[int]
    controls: list[Controls]
    skeletons: list[str]
    explained: list[str | None]
    plots: list[dict[str, Any] | None]
    curves: list[list[dict[str, Any]]]
    visible: str
    painted: dict[str, Any]
    met: dict[str, dict[str, list[bool]]]
    shading: dict[str, dict[str, Any]]
    errors: list[str]


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass


@contextlib.contextmanager
def served(folder: Path) -> Generator[str]:
    """``folder`` served on the loopback while the block runs; its URL."""
    handler = functools.partial(_Quiet, directory=str(folder))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def driven(args: list[str], designs: str) -> subprocess.CompletedProcess[str]:
    """The driver, run in a session of its own, so that if it outlives ``TIMEOUT``, or the test
    is interrupted (a terminal's Ctrl-C no longer reaches it), it is killed with the Chrome it
    started."""
    with subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            out, err = process.communicate(designs, timeout=TIMEOUT)
        except BaseException as error:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            out, err = process.communicate()
            if isinstance(error, subprocess.TimeoutExpired):
                raise AssertionError(f"the driver took more than {TIMEOUT} s: {err}") from None
            raise
    return subprocess.CompletedProcess(args, process.returncode, out, err)


@functools.cache
def read() -> Page:
    """The page as the driver read it at every design, once for all the tests that ask."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    chrome = os.environ.get("CHROME") or next(filter(None, map(shutil.which, CHROMES)), None)
    if chrome is None:
        pytest.skip("Chrome is not installed")
    found = cases(node)
    ranges = trained()
    given = {
        "designs": [case.design for case in found],
        "trained": {kind: [repr(low), repr(high)] for kind, (low, high) in ranges.items()},
    }
    with (
        tempfile.TemporaryDirectory(prefix="demo-page-", ignore_cleanup_errors=True) as profile,
        served(DEMO) as url,
    ):
        args = [node, str(DRIVER), chrome, f"{url}/index.html", profile]
        done = driven(args, json.dumps(given))
    assert done.returncode == 0, done.stderr
    result: dict[str, Any] = json.loads(done.stdout)
    readings: list[dict[str, Any]] = result["readings"]
    assert len(readings) == len(found)
    return Page(
        result["opened"],
        [(case, reading["out"]) for case, reading in zip(found, readings, strict=True)],
        [reading["changes"] for reading in readings],
        [Controls(reading["labels"], reading["sliders"]) for reading in readings],
        [reading["skeleton"] for reading in readings],
        [reading["explained"] for reading in readings],
        [reading["plots"] for reading in readings],
        [reading["curves"] for reading in readings],
        result["visible"],
        result["painted"],
        result["met"],
        result["shading"],
        result["errors"],
    )


@pytest.fixture(scope="module")
def page() -> Page:
    return read()


def shown(text: str, decimals: int) -> float:
    """A number as the page shows it, refused unless it has exactly ``decimals`` decimals and the
    page's minus sign."""
    if re.fullmatch(rf"{MINUS}?\d+\.\d{{{decimals}}}", text) is None:
        raise AssertionError(f"not a number shown to {decimals} decimals")
    return float(text.replace(MINUS, "-"))


def near(text: str, expected: float, decimals: int, slack: float = 0.0) -> bool:
    """Whether ``text`` shows ``expected`` to ``decimals`` decimals: within half a unit of its last
    figure, and ``slack`` more for a number the page works out itself."""
    allowed = 0.5 * 10.0**-decimals + slack + 1e-9 * max(1.0, abs(expected))
    return abs(shown(text, decimals) - expected) <= allowed


class Failures:
    """The checks of the outputs shown at each case, and those that failed, reported a few at a
    time."""

    def __init__(self) -> None:
        self.found: list[str] = []
        self.checked = 0

    def _read(self, case: Case, out: dict[str, str], key: str, want: object) -> str | None:
        self.checked += 1
        text = out.get(key)
        if text is None:
            self.found.append(f"{case.name} {key}: not shown, expected {want!r}")
        return text

    def _fail(self, case: Case, key: str, text: str, want: object, why: str = "") -> None:
        self.found.append(f"{case.name} {key}: shown {text!r}, expected {want!r} {why}".strip())

    def number(
        self,
        case: Case,
        out: dict[str, str],
        key: str,
        kind: str,
        value: float,
        slack: float = 0,
        decimals: int | None = None,
    ) -> None:
        """Output ``key`` shows ``value`` as the page shows numbers of ``kind`` (``FIGURES``), or
        to ``decimals`` decimals where they are given, to within ``slack`` more for a number the
        page works out itself."""
        text = self._read(case, out, key, value)
        if text is None:
            return
        figures, factor = FIGURES[kind]
        decimals = figures if decimals is None else decimals
        try:
            if not near(text, value * factor, decimals, slack * factor):
                self._fail(case, key, text, value * factor)
        except AssertionError as error:
            self._fail(case, key, text, value * factor, f"({error})")

    def ratio(self, case: Case, out: dict[str, str], key: str, value: float, slack: float) -> None:
        """Output ``key`` shows the ratio ``value`` to a threshold: to at least 3 decimals, as
        many as it takes to order against 1 as ``value`` does, within half a unit of its last
        figure and ``slack`` more."""
        text = self._read(case, out, key, value)
        if text is None:
            return
        found = re.fullmatch(r"\d+\.(\d{3,})", text)
        if found is None:
            self._fail(case, key, text, value, "(not a ratio to 3 decimals or more)")
            return
        shown_value = float(text)
        ordered = (shown_value > 1.0) == (value > 1.0) and (shown_value < 1.0) == (value < 1.0)
        if not (ordered and near(text, value, len(found[1]), slack)):
            self._fail(case, key, text, value)

    def uncertainty(self, case: Case, out: dict[str, str], key: str, value: float) -> None:
        """Output ``key`` shows the uncertainty ``value`` to two significant figures or more,
        within half a unit of its last figure: never as zero where it is not."""
        text = self._read(case, out, key, value)
        if text is None:
            return
        found = re.fullmatch(r"\d+(?:\.(\d+))?", text)
        if found is None or len(text.replace(".", "").lstrip("0")) < 2:
            self._fail(case, key, text, value, "(not to two significant figures)")
            return
        allowed = 0.5 * 10.0 ** -len(found[1] or "") * (1 + 1e-9)
        if abs(float(text) - value) > allowed:
            self._fail(case, key, text, value)

    def text(self, case: Case, out: dict[str, str], key: str, want: str) -> None:
        """Output ``key`` shows exactly ``want``."""
        text = self._read(case, out, key, want)
        if text is not None and text != want:
            self._fail(case, key, text, want)

    def assert_none(self) -> None:
        assert self.checked > 0
        assert not self.found, f"{len(self.found)} wrong: " + "; ".join(self.found[:8])


def test_the_designs_are_the_cases_with_a_committed_prediction_and_the_candidates():
    found = [case.name for case in cases(None)]
    assert len(found) == len(set(found)) == 334
    prefixes = [re.sub(r"-\d+$", "", name) for name in found]
    counts = {prefix: prefixes.count(prefix) for prefix in dict.fromkeys(prefixes)}
    assert counts == {
        "validation": 50,
        "test": 150,
        "thick": 30,
        "high-alpha": 30,
        "230xx": 30,
        "210xx": 8,
        "220xx": 8,
        "240xx": 8,
        "250xx": 8,
        "S0-plain": 3,
        "S0-gated": 3,
        "S2-plain": 3,
        "S2-gated": 3,
    }


def test_the_page_reports_no_error(page: Page):
    assert page.errors == []


def test_the_page_shows_s0_thin_s_lift_and_drag_with_their_bands(page: Page):
    failures = Failures()
    for case, out in page.readings:
        for q in ("Cl", "Cd"):
            mean, sigma = case.predicted[q], case.predicted[f"{q}_sigma"]
            band = judge.COVERAGE_WIDTH * sigma
            failures.number(case, out, q, q, mean, MEAN[q])
            failures.number(case, out, f"{q}-band", q, band, band * SIGMA)
    failures.assert_none()


def test_the_page_shows_s0_thin_s_lift_to_drag_and_distance(page: Page):
    failures = Failures()
    for case, out in page.readings:
        cl, cd = case.predicted["Cl"], case.predicted["Cd"]
        # L/D moves by at most (|dCl| + |L/D| |dCd|) / |Cd| when Cl and Cd move by dCl and dCd.
        slack = (MEAN["Cl"] + abs(cl / cd) * MEAN["Cd"]) / abs(cd)
        failures.number(case, out, "ld", "ld", cl / cd, slack)
        failures.number(case, out, "d", "d", case.predicted["d"], DISTANCE)
    failures.assert_none()


def gates() -> dict[str, Gate]:
    """S0-thin's gate on lift and on drag, as the camber study set it."""
    found: dict[str, Any] = json.loads((CAMBER / "gate.json").read_text())[MODEL]
    return {q: Gate(found[q]["gate"]["sigma_95"], found[q]["gate"]["d_95"]) for q in ("Cl", "Cd")}


def test_the_page_shows_each_gate_s_flag_and_the_signal_that_set_it(page: Page):
    failures = Failures()
    for q, gate in gates().items():
        for case, out in page.readings:
            sigma = np.array([case.predicted[f"{q}_sigma"]])
            distance = np.array([case.predicted["d"]])
            score = float(gate.score(sigma, distance)[0])
            flagged = bool(gate.flags(sigma, distance)[0])
            by_sigma, by_d = float(sigma[0]) / gate.sigma, float(distance[0]) / gate.distance
            slack = {"sigma": by_sigma * SIGMA, "d": DISTANCE / gate.distance}
            failures.text(case, out, f"{q}-flag", VERDICT[flagged])
            failures.text(case, out, f"{q}-signal", "σ" if by_sigma >= by_d else "d")
            failures.ratio(case, out, f"{q}-sigma-ratio", by_sigma, slack["sigma"])
            failures.ratio(case, out, f"{q}-d-ratio", by_d, slack["d"])
            failures.ratio(case, out, f"{q}-g", score, max(slack.values()))
    failures.assert_none()


def family(case: Case) -> str:
    """The case's family as the page's band coverage takes it: 4-digit, or a 5-digit line."""
    return case.design["family"]


def coverages() -> dict[str, dict[str, tuple[int, int]]]:
    """Each family's band coverage, by quantity, as (cases held, cases): for the 4-digit family the
    test set's and for the 230 line the 230xx set's, counted from S0-thin's predictions of them
    after the fact (``judged.csv``) against the manifest's fine values; for the camber study's four
    lines, as its ``results.json`` reports them beside its answer."""
    manifest = {row["name"]: row for row in rows(DATASET / "manifest.csv")}
    judged = rows(CAMBER / "judged.csv")
    found: dict[str, dict[str, tuple[int, int]]] = {}
    for name, judged_set in (("4-digit", "test"), ("230xx", "230xx")):
        picked = [row for row in judged if manifest[row["name"]]["set"] == judged_set]
        found[name] = {}
        for q in ("Cl", "Cd"):
            share = judge.coverage(
                np.array([float(row[f"{MODEL}_{q}"]) for row in picked]),
                np.array([float(manifest[row["name"]][f"{q}_fine"]) for row in picked]),
                np.array([float(row[f"{MODEL}_{q}_sigma"]) for row in picked]),
            )
            found[name][q] = (share.count, share.cases)
    results: dict[str, Any] = json.loads((CAMBER / "results.json").read_text())
    held = results["coverage"][MODEL]
    for line in ("210", "220", "240", "250"):
        found[f"{line}xx"] = {
            q: (held[q][line]["count"], held[q][line]["cases"]) for q in ("Cl", "Cd")
        }
    # As the camber study's README and the week's plan give them.
    assert found["4-digit"] == {"Cl": (148, 150), "Cd": (145, 150)}
    assert sum(found[f"{line}xx"]["Cl"][0] for line in ("210", "220", "240", "250")) == 17
    return found


def test_the_page_shows_each_band_s_measured_coverage_for_the_section_s_family(page: Page):
    failures = Failures()
    found = coverages()
    for case, out in page.readings:
        for q in ("Cl", "Cd"):
            held, of = found[family(case)][q]
            failures.text(case, out, f"{q}-held", str(held))
            failures.text(case, out, f"{q}-cases", str(of))
            failures.text(case, out, f"{q}-where", WHERE[family(case)])
            failures.text(case, out, f"{q}-when", WHEN[family(case)])
    families = {family(case) for case, _ in page.readings}
    assert families == {"4-digit", "210xx", "220xx", "230xx", "240xx", "250xx"}
    failures.assert_none()


def test_the_nearest_verified_case_is_the_case_itself_with_its_row_as_solved(page: Page):
    failures = Failures()
    for case, out in page.readings:
        row = case.solved
        flagged = {"True": True, "False": False}[row["flagged"]]
        failures.text(case, out, "near-name", case.name)
        failures.text(case, out, "near-set", row["set"])
        failures.text(case, out, "near-family", row["family"])
        if row["family"] == "4-digit":
            failures.number(case, out, "near-m", "m", float(row["m"]))
            failures.number(case, out, "near-p", "p", float(row["p"]))
        for column, kind in (("t", "t"), ("alpha_deg", "alpha"), ("reynolds", "re")):
            failures.number(case, out, f"near-{kind}", kind, float(row[column]))
        for q in ("Cl", "Cd"):
            failures.number(case, out, f"near-{q}", q, float(row[f"{q}_fine"]))
            if row[f"{q}_u_num"]:
                failures.uncertainty(case, out, f"near-{q}-unum", float(row[f"{q}_u_num"]))
        failures.text(case, out, "near-flag", "flagged" if flagged else "not flagged")
        if flagged:
            failures.text(case, out, "near-reason", row["flag_reason"])
        failures.number(case, out, "near-distance", "d", 0.0)
    failures.assert_none()


def pressed(found: list[Case]) -> list[tuple[Row, float]]:
    """The pressure panel's case at each design, as solved, and its distance: of the test set's
    cases and question 4's candidates, the nearest in S0-thin's inputs scaled by the training
    cases' extremes, worked out by ``thin_airfoil`` apart from the page."""
    kept = [row for row in rows(DATASET / "manifest.csv") if row["set"] == "test"]
    kept += rows(SURROGATES / "rerun" / "manifest.csv")
    scaling: dict[str, Any] = json.loads((CAMBER / "fits.json").read_text())["inputs"]
    span = np.array(scaling["high"]) - np.array(scaling["low"])
    given = thin_airfoil.inputs([case.design for case in found])
    apart = np.linalg.norm((given[:, None] - thin_airfoil.inputs(kept)) / span, axis=2)
    first, second = np.sort(apart, axis=1)[:, :2].T
    assert (second - first > 1e-9).all()  # no tie, so no rounding decides which is the nearest
    return [(kept[k], float(apart[j, k])) for j, k in enumerate(apart.argmin(axis=1))]


def trained() -> dict[str, tuple[float, float]]:
    """Each slider's training range: the least and the greatest value of its input over the
    training cases."""
    train = [row for row in rows(DATASET / "manifest.csv") if row["set"] == "train"]
    ranges: dict[str, tuple[float, float]] = {}
    for kind, (column, _, _) in SLIDERS.items():
        values = [float(row[column]) for row in train]
        ranges[kind] = (min(values), max(values))
    return ranges


def visible(case: Case) -> list[str]:
    """The sliders the page shows for the case's series."""
    return list(SLIDERS) if case.design["family"] == "4-digit" else ["t", "alpha", "re"]


def outside(case: Case, ranges: dict[str, tuple[float, float]]) -> list[str]:
    """The sliders shown at the case's design whose value lies outside the training range."""
    found: list[str] = []
    for kind in visible(case):
        value, (low, high) = float(case.design[SLIDERS[kind][0]]), ranges[kind]
        if value < low or value > high:
            found.append(kind)
    return found


def passed(value: float, ends: tuple[float, float]) -> float | None:
    """The end of a training range that a slider's value lies past, if it lies outside it."""
    low, high = ends
    return low if value < low else high if value > high else None


def places(kind: str, value: float, end: float) -> int:
    """The decimals the page shows a slider's value to, and the end of the training range the
    value lies past: its kind's (``FIGURES``), or, where the two would read the same, as many
    more as it takes for them to read apart."""
    decimals, factor = FIGURES[kind]
    while decimals < 17 and round(value * factor, decimals) == round(end * factor, decimals):
        decimals += 1
    return decimals


def test_the_controls_show_the_design(page: Page):
    failures = Failures()
    ranges = trained()
    for (case, out), controls in zip(page.readings, page.controls, strict=True):
        design = case.design
        four_digit = design["family"] == "4-digit"
        series = "4-digit" if four_digit else "5-digit"
        failures.text(case, out, "family", series)
        failures.text(case, controls.labels, "family", SERIES[series])
        if not four_digit:
            failures.text(case, out, "line", design["family"][:3])
            failures.text(case, controls.labels, "line", design["family"][:3])
        for kind in visible(case):
            value = float(design[SLIDERS[kind][0]])
            end = passed(value, ranges[kind])
            decimals = FIGURES[kind][0] if end is None else places(kind, value, end)
            failures.number(case, out, kind, kind, value, decimals=decimals)
        for kind in outside(case, ranges):
            failures.text(case, out, f"{kind}-beyond", BEYOND)
    failures.assert_none()


def test_each_slider_marks_the_training_cases_range_and_the_page_counts_the_cases(page: Page):
    train = [row for row in rows(DATASET / "manifest.csv") if row["set"] == "train"]
    verified = sum(len(rows(path)) for path in MANIFESTS)
    assert (len(train), verified) == (500, 834)
    ranges = trained()
    failures = Failures()
    tied: list[str] = []
    for case, out in page.readings:
        for kind in visible(case):
            value = float(case.design[SLIDERS[kind][0]])
            end = passed(value, ranges[kind])
            for key, mark in zip(("lo", "hi"), ranges[kind], strict=True):
                decimals = None if mark != end else places(kind, value, mark)
                if decimals is not None and decimals > FIGURES[kind][0]:
                    tied.append(f"{case.name} {kind}-{key}")
                failures.number(case, out, f"{kind}-{key}", kind, mark, decimals=decimals)
        failures.text(case, out, "train-count", str(len(train)))
        failures.text(case, out, "case-count", str(verified))
    # Among them, a value past an end that reads as that end at the page's decimals.
    assert tied == ["test-049 m-lo"]
    failures.assert_none()


def test_each_slider_spans_the_plan_s_range_and_marks_the_training_range(page: Page):
    ranges = trained()
    wrong: list[str] = []
    for (case, _), controls in zip(page.readings, page.controls, strict=True):
        if sorted(controls.sliders) != sorted(visible(case)):
            wrong.append(f"{case.name}: sliders shown {sorted(controls.sliders)}")
            continue
        for kind, held in controls.sliders.items():
            _, low_end, high_end = SLIDERS[kind]
            got = (held["min"], held["max"], held["step"])
            if got != (low_end, high_end, "any"):
                wrong.append(f"{case.name} {kind}: min, max and step {got}")
            span = float(high_end) - float(low_end)
            for mark, value in zip(("from", "to"), ranges[kind], strict=True):
                share = (value - float(low_end)) / span
                try:
                    found = float(held[mark])
                except ValueError:
                    found = math.nan
                if not abs(found - share) <= 1e-12:
                    wrong.append(f"{case.name} {kind}: marked {mark} {held[mark]!r}, not {share}")
    assert not wrong, f"{len(wrong)} wrong: " + "; ".join(wrong[:5])
    # Every verified case lies inside the sliders, as the plan has it.
    for path in MANIFESTS:
        for row in rows(path):
            for column, low_end, high_end in SLIDERS.values():
                if row[column]:
                    assert float(low_end) <= float(row[column]) <= float(high_end), row["name"]


def stops(background: str) -> list[tuple[str, str]]:
    """A computed ``linear-gradient(to right, ...)``'s colour stops, each as (colour, position);
    none for any other background."""
    found = re.fullmatch(r"linear-gradient\(to right, (.*)\)", background)
    if found is None:
        return []
    pairs: list[tuple[str, str]] = re.findall(STOP, found[1])
    if ", ".join(f"{colour} {position}" for colour, position in pairs) != found[1]:
        return []
    return pairs


#: A colour stop of a computed gradient: its colour, then its position.
STOP = r"(rgba?\([^()]*\)) (calc\([^()]*\)|[^,()]+)"
#: A term of a gradient stop's position: a signed number of pixels, or of per cent of the track.
TERM = r"\s*([+-]?)\s*(\d+(?:\.\d+)?(?:e[+-]?\d+)?)(px|%)"


def pixels(position: str, width: float) -> float:
    """A gradient stop's position as Chrome computes it (pixels, per cent of the track, or a
    calc() of the two) in pixels from the track's left end, on a track ``width`` pixels long."""
    body = re.sub(r"^calc\((.*)\)$", r"\1", position)
    if re.fullmatch(rf"(?:{TERM})+\s*", body) is None:
        raise AssertionError(f"not a position: {position!r}")
    total = 0.0
    for sign, number, unit in re.findall(TERM, body):
        size = float(number) * (width / 100 if unit == "%" else 1.0)
        total += -size if sign == "-" else size
    return total


def test_each_slider_shades_the_training_range_where_its_thumb_stands_at_its_ends(page: Page):
    """The shading Chrome paints on each slider's track, a stretch of a colour of its own with the
    track's colour on either side, runs from where the thumb's centre stands with the slider at
    the training range's least value to where it stands at its greatest."""
    assert sorted(page.shading) == sorted(SLIDERS)
    wrong: list[str] = []
    for kind, held in page.shading.items():
        background = str(held["background"])
        found = stops(background)
        colours = [colour for colour, _ in found]
        track, shade = (colours[0], colours[2]) if len(found) == 6 else ("", "")
        if not track or track == shade or colours != [track] * 2 + [shade] * 2 + [track] * 2:
            wrong.append(f"{kind}: painted {background!r}")
            continue
        width, low, high = (float(held[key]) for key in ("width", "low", "high"))
        painted = [pixels(position, width) for _, position in found]
        want = [0.0, low, low, high, high, width]
        if any(abs(got - expected) > SHADED for got, expected in zip(painted, want, strict=True)):
            wrong.append(f"{kind}: shaded at {painted} px, its thumb at {low} and {high} px")
    assert not wrong, f"{len(wrong)} wrong: " + "; ".join(wrong)


def test_the_page_shows_each_of_its_outputs_where_it_should_and_no_other(page: Page):
    wrong: list[str] = []
    ranges = trained()
    panel = pressed([case for case, _ in page.readings])
    for (case, out), (held, _) in zip(page.readings, panel, strict=True):
        want = SHOWN | (FOUR_DIGIT if case.design["family"] == "4-digit" else FIVE_DIGIT)
        want |= {f"{kind}-beyond" for kind in outside(case, ranges)}
        row = case.solved
        if row["family"] == "4-digit":
            want |= NEAR_FOUR_DIGIT
        want |= {f"near-{q}-unum" for q in ("Cl", "Cd") if row[f"{q}_u_num"]}
        if row["flagged"] == "True":
            want |= {"near-reason"}
        if held["flagged"] == "True":
            want |= {"cp-reason"}
        if set(out) != want:
            missing, extra = sorted(want - set(out)), sorted(set(out) - want)
            wrong.append(f"{case.name}: missing {missing}, extra {extra}")
    assert not wrong, f"{len(wrong)} wrong: " + "; ".join(wrong[:5])
    solved = [case.solved for case, _ in page.readings]
    # Each kind of nearest case is among them: with and without U_num, flagged or not.
    assert {row["Cl_u_num"] == "" for row in solved} == {True, False}
    assert {row["flagged"] for row in solved} == {"True", "False"}
    assert {row["flagged"] for row, _ in panel} == {"True", "False"}
    # And designs outside the training range in each of the sliders they lie outside of.
    beyond = {kind for case, _ in page.readings for kind in outside(case, ranges)}
    assert beyond == {"m", "t", "alpha", "re"}


def test_the_page_s_text_outside_its_outputs_is_the_same_at_every_design(page: Page):
    assert len(page.skeletons) == 334
    assert len(set(page.skeletons)) == 1


#: The words each output stands in, as the page's text outside its outputs reads (each output's
#: text replaced by its name in braces), in the page's order.
WORDS = (
    "fitted to {train-count} verified RANS cases",
    "the nearest of the {case-count} verified cases",
    "Series NACA 4-digit NACA 5-digit Mean line 210 220 230 240 250",
    "Maximum camber, m {m}% Trained on {m-lo}% to {m-hi}%; {m-beyond}",
    "Its position, p {p} of the chord Trained on {p-lo} to {p-hi}; {p-beyond}",
    "Thickness, t {t}% Trained on {t-lo}% to {t-hi}%; {t-beyond}",
    "Angle of attack, α {alpha}° Trained on {alpha-lo}° to {alpha-hi}°; {alpha-beyond}",
    "Reynolds number, Re {re} million Trained on {re-lo} to {re-hi} million; {re-beyond}",
    "S0-thin's prediction Live {live-count} predictions in {live-took}, worked out in your browser"
    " just now. {live-total} since you opened the page.",
    "S0-thin run at {live-angles} angles for this section and Reynolds number",
    *(
        words
        for q, title, name in (("Cl", "Lift, Cl", "lift"), ("Cd", "Drag, Cd", "drag"))
        for words in (
            f"{title} {{{q}}} ± {{{q}-band}} The band S ± 1.96σ held the CFD's {name} at"
            f" {{{q}-held}} of {{{q}-cases}} cases ({{{q}-where}}; {{{q}-when}}).",
            f"Trust gate: {{{q}-flag}}. g = max(σ/σ95, d/d95) = max({{{q}-sigma-ratio}},"
            f" {{{q}-d-ratio}}) = {{{q}-g}}, set by {{{q}-signal}}.",
        )
    ),
    "Lift to drag, L/D {ld}",
    "d = {d}: the mean distance from this design to its 5 nearest training cases",
    "The nearest verified case Stored CFD {near-name} ({near-set} set), {near-distance} from this"
    " design",
    "Section: {near-family}, m {near-m}%, p {near-p}, t {near-t}%; α {near-alpha}°, Re"
    " {near-re} million.",
    "Cl {near-Cl} ± {near-Cl-unum} (no Unum), Cd {near-Cd} ± {near-Cd-unum} (no Unum)",
    "Solved beforehand, in {near-minutes} minutes of CPU time on its three grids.",
    "Stop rule: {near-flag} ({near-reason}).",
    "The pressure around the section Stored",
    "at the nearest of the {cp-count} cases its pressure was kept for",
    "{cp-name} ({cp-set} set), {cp-distance} from this design",
    "Section: {cp-family}, m {cp-m}%, p {cp-p}, t {cp-t}%; α {cp-alpha}°, Re {cp-re} million.",
    "Stop rule: {cp-flag} ({cp-reason}).",
    "at {cp-held} of the {cp-faces} points around this section",
)


def test_each_output_stands_in_its_words_once(page: Page):
    skeleton = page.skeletons[0]
    at = 0
    for words in WORDS:
        found = skeleton.find(words, at)
        assert found >= 0, f"not found after character {at}: {words!r}"
        at = found + len(words)
    named = re.findall(r"\{([^{}]+)\}", skeleton)
    every = SHOWN | FOUR_DIGIT | NEAR_FOUR_DIGIT
    every |= {"near-Cl-unum", "near-Cd-unum", "near-reason", "cp-reason"}
    every |= {f"{kind}-beyond" for kind in SLIDERS}
    # The series and the mean line chosen are read from the buttons, not from outputs.
    assert sorted(named) == sorted(every - {"family"})


#: The numbers in the page's own words (its text outside its outputs, the names S0-thin, S2 and
#: foam-surrogate left out), in the page's order, each from where the page takes it.
STATIC = [
    "4",  # the lede's NACA 4-digit sections
    str(judge.COVERAGE_WIDTH),  # the lede's band, S ± 1.96σ
    "4",  # the series' buttons: NACA 4-digit
    "5",  # and NACA 5-digit
    *MEAN_LINES,  # the mean lines' buttons, the 210 to the 250
    "4",  # the note under the sliders: question 4's search
    "5",  # and a 5-digit section
    "5",  # the drawing's caption: a 5-digit section cannot be bent
    "4",  # and the 4-digit thickness
    str(judge.COVERAGE_WIDTH),  # the live curves' band, S ± 1.96σ
    *(str(judge.COVERAGE_WIDTH), "95", "95") * 2,  # lift's and drag's bands, their gates' σ95, d95
    str(NEAREST),  # d: the mean distance to the 5 nearest training cases
    "95",  # the gate's thresholds, the 95th percentiles (prereg.md, "Question 3")
    str(judge.COVERAGE_WIDTH),  # the key's band, S ± 1.96σ
]


def test_the_page_s_own_words_hold_the_numbers_they_should(page: Page):
    words = re.sub(r"\{[^{}]*\}", " ", page.skeletons[0])
    for name in ("S0-thin", "S2", "foam-surrogate"):
        words = words.replace(name, " ")
    assert re.findall(r"\d+(?:\.\d+)?", words) == STATIC


def test_the_page_opens_with_every_part_filled(page: Page):
    """Before a reader touches a control: each output shown has a text, and every plot is drawn."""
    plots = page.plots[0]
    assert plots is not None
    curves = [name for figure in page.curves[0] for name in figure["drawing"]["charts"]]
    assert page.opened["charts"] == [*curves, *plots["charts"]]
    assert page.opened["empty"] == []


def said() -> list[str]:
    """The page's own sentences that state what the data are or a result, word for word, in the
    page's order, each output by its name: the training cases' grids and numerical uncertainty,
    what the gate gives, the design search's candidates past the training range, what is live and
    what stored, how to read the live curves, whose pressure the plots show and how to read them,
    the camber study's answer, which its ``results.json`` gives over all 32 cases, in lift and in
    drag, that S2 does not run in the page, and where the page's numbers come from. What each of the
    gate's verdicts means is held whole, as ``EXPLAINED``."""
    results: dict[str, Any] = json.loads((CAMBER / "results.json").read_text())
    answers = {results["answer"][q]["all"]["answer"] for q in ("Cl", "Cd")}
    assert len(answers) == 1, answers  # one word for both, as the page has it
    return [
        "each solved on three grids and assessed for numerical uncertainty",
        f"its trust gate marks each as a {VERDICT[False]} or a {VERDICT[True]}",
        "every design question 4's search found, most of which lie past it in camber",
        "S0-thin's prediction Live {live-count} predictions in {live-took}, worked out in your"
        " browser just now. {live-total} since you opened the page.",
        "S0-thin run at {live-angles} angles for this section and Reynolds number, again on every"
        " change. The dot is your angle. A curve is dashed on either side of each angle where the"
        f" trust gate calls the prediction a {VERDICT[True]}. Shaded: the band S ±"
        f" {judge.COVERAGE_WIDTH}σ, mostly thinner than the line.",
        "At your angle of attack Live",
        "The nearest verified case Stored CFD",
        "The pressure around the section Stored",
        "So the pressure below is not worked out for your design: it is what S2 predicted, beside"
        " the CFD's, at the nearest of the {cp-count} cases its pressure was kept for (the test"
        " set and the design search's candidates).",
        "The two lower plots show S2's difference from the CFD at a larger scale, the CFD being the"
        " line at zero. Where S2's band covers that line it holds the CFD's pressure, as it does at"
        " {cp-held} of the {cp-faces} points around this section.",
        "Its one pre-registered result is the camber study's: by that study's rule,"
        f" {answers.pop()}, in lift and in drag.",
        "S2 does not run here: its pressure is what it predicted at the test set's cases and the"
        " design search's candidates.",
        "every number on it is read from the repository's committed files or worked out from them,"
        " but for the count of its live predictions and the time they took, which it measures in"
        " your browser.",
    ]


def test_the_page_s_sentences_that_state_a_result_say_it_word_for_word(page: Page):
    shown = page.visible
    start = 0
    for words in said():
        found = shown.find(words, start)
        assert found >= 0, f"not found after character {start}: {words!r}"
        start = found + len(words)


def test_the_paragraph_under_the_cards_says_what_each_verdict_means_and_no_more(page: Page):
    assert set(page.explained) == {EXPLAINED}
