"""``studies/surrogates/table.py``: question 4 in ``results.md`` and in the top README's table, from
results the frozen ``judge.py`` works out on ``test_judge_study``'s made-up repository (with its
re-run, before it, with a run not there, near the ends of two bands, and with predictions a
surrogate could not make or of a drag of zero), set beside the committed results of questions 1 to
3, by the command too; the checks ``checked()`` makes of them; and, without a question 4, nothing
of it written."""

from __future__ import annotations

import copy
import csv
import json
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from test_judge_study import build as judged_repository
from test_judge_study import script as judge_script
from test_results_md_refusals_study import Change, holder, let_through, uncopied
from test_results_md_study import ALSO, Q1, Q2, Q3, lines_under, script, unwritten
from test_table_command_study import copied, ran

__all__ = ["uncopied"]  # the fixture, which pytest finds here as it is imported

#: The note in place of question 4's README table while ``results.json`` has no question 4.
NOT_YET = "Not in `results.json` yet."


def committed() -> dict[str, Any]:
    return json.loads((script().HERE / "results.json").read_text())


@pytest.fixture(scope="module")
def judged(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    """What the frozen ``judge.py`` works out on the made-up repository: with its re-run
    (``rerun``), before it (``before``), with a run that gives no candidate not there (``a run
    not there``), with two solves verified near an end of their band (``near an end``:
    S0-plain-0's L/D 96.99, just below its band's 97.02, and S2-plain-0's 123.41, just below its
    band's 123.42), and with S1 unable to predict S0-plain-0 and predicting a drag of zero for
    S0-plain-1 (``predictions``)."""
    out: dict[str, dict[str, Any]] = {}
    for kind in ("rerun", "before", "a run not there", "near an end", "predictions"):
        root = tmp_path_factory.mktemp("judged")
        judged_repository(root)
        here = root / "studies" / "surrogates"
        if kind == "before":
            (here / "rerun" / "manifest.csv").unlink()
        if kind == "a run not there":
            (here / "search" / "S2-gated-2.json").unlink()
        if kind == "near an end":
            near = {"S0-plain-0": "0.9699", "S2-plain-0": "1.2341"}
            rewritten(
                here / "rerun" / "manifest.csv",
                {name: {"Cl_fine": cl} for name, cl in near.items()},
            )
        if kind == "predictions":
            unmade = {"S0-plain-0": {"Cl": "", "Cd": ""}, "S0-plain-1": {"Cd": "0.0"}}
            rewritten(here / "predictions" / "S1-fine-500-candidates.csv", unmade)
        out[kind] = judge_script().numbers(root)
    return out


def rewritten(path: Path, cells: dict[str, dict[str, str]]) -> None:
    """A CSV file with the cells given for the rows named, the rest as they are."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row |= cells.get(row["name"], {})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def question4s(name: str, where: str) -> bool:
    """Whether what ``results.json`` says is missing is question 4's: its searches, candidates or
    re-runs, a run's record, or a surrogate's predictions of the candidates."""
    return (
        name.startswith("question 4")
        or name.endswith("-candidates")
        or where.startswith(("search/", "rerun/"))
    )


def with_question4(results: dict[str, Any], found: dict[str, Any]) -> dict[str, Any]:
    """``results`` (questions 1 to 3 and what is reported beside them) with question 4 as
    ``found`` has it, and with what is not there yet as ``found`` has it (in the made-up
    repository, all of it question 4's: its re-runs, a run, a file of a surrogate's predictions
    of the candidates)."""
    missing = {k: v for k, v in results["missing"].items() if not question4s(k, v)}
    missing |= found["missing"]
    return results | {"question4": copy.deepcopy(found["question4"]), "missing": missing}


def absent(results: dict[str, Any] | None = None) -> dict[str, Any]:
    """The committed results (or ``results``) with no question 4, as ``judge.py`` writes them
    before its searches: so that what is tested of question 4's absence holds once it is
    there."""
    results = committed() if results is None else results
    missing = {k: v for k, v in results["missing"].items() if not question4s(k, v)}
    return results | {"question4": None, "missing": missing | {"question 4's searches": "search/"}}


def test_question_4_s_own_missing_entries_are_the_made_up_judge_s(
    judged: dict[str, dict[str, Any]],
):
    """What ``results.json`` will say is missing once question 4's searches are committed (the
    candidates' predictions, a run, the re-runs) gives way to the made-up judge's, or to none
    but the searches', so that these tests hold then as now; what is not question 4's stays."""
    later = committed()
    later["missing"] = {
        **{
            f"S{k}-fine-500-candidates": f"predictions/S{k}-fine-500-candidates.csv"
            for k in (0, 1, 2)
        },
        "S2-gated-2": "search/S2-gated-2.json",
        "question 4's re-runs": "rerun/manifest.csv",
        "inference times": "timing.json",
    }
    kept = {"inference times": "timing.json"}
    assert with_question4(later, judged["before"])["missing"] == kept | judged["before"]["missing"]
    assert absent(later)["missing"] == kept | {"question 4's searches": "search/"}


def test_question_4_has_the_fourth_markers_and_a_note_until_it_is_in_the_results():
    table = script()
    assert table.MARKERS[3] == (
        "<!-- question 4, written by studies/surrogates/table.py -->",
        "<!-- end of question 4, written by studies/surrogates/table.py -->",
    )
    found = table.checked(absent(), table.gate_files(), table.set_sizes())
    assert table.readme_tables(found)[3] == [NOT_YET]


def test_without_question_4_nothing_of_it_is_written():
    """Its part, its title and its line in the intro: the rest as committed. (With question 4
    missing, as it is until its searches are committed, the committed files are each tested
    as ``table.py`` writes them from the committed results, byte for byte.)"""
    table = script()
    text = table.document(table.checked(absent(), table.gate_files(), table.set_sizes()))
    lines = text.split("\n")
    assert lines[0] == "# Every number of questions 1 to 3"
    assert Q4 not in lines and "In question 4" not in text
    before = (table.HERE / "results.md").read_text()
    for heading in (Q1, Q2, Q3, ALSO):
        assert lines_under(text, heading) == lines_under(before, heading), heading


WHOLE = "a count of candidates or solves that is not a whole number"
COUNTS = "counts that are not its candidates'"
RUNS = "counts where a run is not there, or none where each is"
RERUN = "the re-run's numbers where results.json says it is not there, or none where it is"
THERE = "question 4 where results.json says it is not there"
CANDIDATE = "a run's candidate not among the candidates, or a candidate of no run"
SOLVE = "verified values that are not those of the solve it takes"
OWN = "a solve that is not its own or an earlier candidate's own"
SEARCHES = "searches other than those the prereg runs"
SEEDS = "runs other than the prereg's seeds"
RATIO = "an L/D that is not its lift over its drag"
BAND = "a band that is not the one about its prediction"
ANSWER = "an answer that does not follow from its verified L/D and its band"
S0_PLAIN = ("question4", "searches", "S0", "plain")


def test_question_4_as_the_frozen_judge_py_writes_it_is_taken(judged: dict[str, dict[str, Any]]):
    """With its re-run, before it, and with a run not there: the counts are checked as question
    4's own (a re-run's flag there is a bool), and every rule of question 4 holds."""
    table = script()
    assert any(c["verified"] is not None for c in judged["rerun"]["question4"]["candidates"])
    for found in judged.values():
        results = with_question4(committed(), found)
        table.checked(results, table.gate_files(), table.set_sizes())


def counts_of(question4: dict[str, Any]) -> list[tuple[Any, ...]]:
    """The path of every count of question 4's searches, over all of a search's candidates and
    over the unflagged ones."""
    return [
        ("question4", "searches", surrogate, kind, part, key)
        for surrogate, kinds in question4["searches"].items()
        for kind, search in kinds.items()
        for part in ("all", "unflagged")
        if search[part] is not None
        for key in search[part]
    ]


def test_every_count_of_question_4_otherwise_is_refused(
    uncopied: ModuleType, judged: dict[str, dict[str, Any]]
):
    """Each count of each search, over all its candidates and over the unflagged ones, with the
    re-run and before it: one more or one fewer is refused as not its candidates' (below none, as
    not a whole number), and null, a fraction, a bool or the same number as a float as not a
    whole number."""
    for kind in ("rerun", "before"):
        made = (with_question4(committed(), judged[kind]), uncopied.gate_files())
        found = counts_of(made[0]["question4"])
        assert len(found) == (28 if kind == "rerun" else 8)
        changes: list[Change] = []
        for path in found:
            count: int = holder(made, path)[path[-1]]
            for step in (1, -1):
                changes.append((path, count + step, WHOLE if count + step < 0 else COUNTS))
            changes += [(path, wrong, WHOLE) for wrong in (None, 0.5, count == 0, float(count))]
        assert let_through(uncopied, made, uncopied.set_sizes(), changes) == [], kind


#: For each of the made-up repository's question 4s, changes each refused by the rule it is
#: there for: a path, the value put there, and the refusal.
CHANGES: dict[str, list[Change]] = {
    "rerun": [
        (("missing", "question 4's searches"), "search/", THERE),
        (("missing", "question 4's candidates"), "search/candidates.csv", THERE),
        (("missing", "question 4's re-runs"), "rerun/manifest.csv", RERUN),
        ((*S0_PLAIN, "unflagged"), None, RERUN),
        ((*S0_PLAIN, "all"), None, RUNS),
        ((*S0_PLAIN, "runs", "2", "candidate"), True, CANDIDATE),
        ((*S0_PLAIN, "runs", "0", "candidate"), False, CANDIDATE),
        (("question4", "candidates", 1, "seed"), 2, CANDIDATE),
        (("question4", "candidates", 1, "verified", "Cl_U"), 0.003, SOLVE),
        (("question4", "candidates", 0, "solve"), "S0-plain-1", OWN),
        (("question4", "candidates", 3, "solve"), "S0-plain-1", OWN),
        (("question4", "candidates", 3, "solve"), "S2-plain-0", OWN),
        (("question4", "candidates", 1, "name"), "S0-plain-9", CANDIDATE),
        (("question4", "candidates", 1, "surrogate"), "S2", CANDIDATE),
        (("question4", "candidates", 1, "verified"), None, SOLVE),
        (("question4", "candidates", 0, "predicted", "L/D"), 100.5, RATIO),
        (("question4", "candidates", 0, "verified", "L/D"), 97.0, RATIO),
        (("question4", "candidates", 0, "predictions", "S1", "L/D"), 91.0, RATIO),
        (("question4", "comparison", "L/D"), 120.0, RATIO),
        (("question4", "candidates", 0, "band"), [97.0, 103.02], BAND),
        (("question4", "candidates", 0, "band"), [97.02, 103.1], BAND),
        (("question4", "candidates", 0, "survives"), False, ANSWER),
        (("question4", "candidates", 1, "survives"), True, ANSWER),
        (("question4", "candidates", 0, "survives"), None, ANSWER),
        (("question4", "candidates", 2, "survives"), False, ANSWER),
    ],
    "before": [
        (
            ("question4", "candidates", 0, "verified"),
            {
                "Cl": 0.9704,
                "Cd": 0.01,
                "L/D": 97.04,
                "Cl_U": 0.0025,
                "Cd_U": None,
                "flagged": False,
            },
            RERUN,
        ),
        ((*S0_PLAIN, "unflagged"), {"candidates": 2, "solves": 1, "survive": 0}, RERUN),
        ((*S0_PLAIN, "all", "survive"), 0, RERUN),
        (("question4", "candidates", 0, "survives"), True, ANSWER),
    ],
    "a run not there": [
        (("question4", "searches", "S2", "gated", "all"), {"candidates": 0, "solves": 0}, RUNS),
        (("question4", "searches", "S2", "gated", "runs", "2"), {"candidate": False}, RUNS),
        (
            ("question4", "searches", "S2", "gated", "unflagged"),
            {"candidates": 0, "solves": 0, "survive": 0},
            RUNS,
        ),
    ],
}


def test_each_rule_of_question_4_refuses_what_it_is_there_for(
    uncopied: ModuleType, judged: dict[str, dict[str, Any]]
):
    for kind, changes in CHANGES.items():
        made = (with_question4(committed(), judged[kind]), uncopied.gate_files())
        assert let_through(uncopied, made, uncopied.set_sizes(), changes) == [], kind


def test_searches_runs_and_candidates_other_than_the_prereg_s_are_refused(
    judged: dict[str, dict[str, Any]],
):
    """The searches the prereg runs (a gated one exactly where its surrogate's gates have a gate
    on lift or on drag, as both have here), each with a run for each of seeds 0, 1 and 2 in order
    (none where its record is missing), and the candidates exactly the runs' that gave one, in
    the order they are solved."""
    table = script()
    for change, what in (
        ("plain left out", SEARCHES),
        ("gated left out", SEARCHES),
        ("another surrogate's", SEARCHES),
        ("another kind", SEARCHES),
        ("a seed left out", SEEDS),
        ("the seeds in another order", SEEDS),
        ("another seed", SEEDS),
        ("two candidates in another order", CANDIDATE),
        ("a candidate twice", CANDIDATE),
    ):
        found = copy.deepcopy(judged["rerun"])
        searches, candidates = found["question4"]["searches"], found["question4"]["candidates"]
        runs = searches["S0"]["plain"]["runs"]
        if change == "plain left out":
            del searches["S2"]["plain"]
            del candidates[4]
        elif change == "gated left out":
            del searches["S2"]["gated"]  # it gave no candidate
        elif change == "another surrogate's":
            searches["S1"] = {"plain": copy.deepcopy(searches["S2"]["gated"])}
        elif change == "another kind":
            searches["S2"]["other"] = copy.deepcopy(searches["S2"]["gated"])
        elif change == "a seed left out":
            del runs["2"]  # it gave no candidate
        elif change == "the seeds in another order":
            runs["0"] = runs.pop("0")
        elif change == "another seed":
            runs["3"] = runs.pop("2")
        elif change == "two candidates in another order":
            candidates[0], candidates[1] = candidates[1], candidates[0]
            candidates[0]["solve"] = candidates[1]["solve"] = "S0-plain-1"
        else:
            candidates.insert(1, copy.deepcopy(candidates[0]))
        results = with_question4(committed(), found)
        with pytest.raises(ValueError, match=re.escape(what)):
            table.checked(results, table.gate_files(), table.set_sizes())


def test_a_gated_search_is_run_exactly_where_its_surrogate_has_a_gate(
    judged: dict[str, dict[str, Any]],
):
    """As ``judge.py`` runs it: unless the surrogate's gates are there with no gate on lift or on
    drag, so one gate is enough; ``check_question4`` on the gates' files as given."""
    table = script()
    results = with_question4(committed(), judged["rerun"])
    without = copy.deepcopy(results)
    del without["question4"]["searches"]["S2"]["gated"]  # it gave no candidate
    gates = table.gate_files()
    no_gate, one_gate = copy.deepcopy(gates), copy.deepcopy(gates)
    for quantity in ("Cl", "Cd"):
        no_gate["S2"][quantity]["gate"] = None
    one_gate["S2"]["Cl"]["gate"] = None
    table.check_question4(without, no_gate)
    for found, given in ((results, no_gate), (without, one_gate), (without, gates)):
        with pytest.raises(ValueError, match=re.escape(SEARCHES)):
            table.check_question4(found, given)


def test_counts_are_read_by_their_keys(judged: dict[str, dict[str, Any]]):
    """Each search's counts in another order than ``judge.py`` gives them are taken, and written
    as before, each under its own head (S0's plain search's unflagged ones, 2, 1 and 1, read the
    other way round would not be)."""
    table = script()
    found = copy.deepcopy(judged["rerun"])
    for kinds in found["question4"]["searches"].values():
        for search in kinds.values():
            for part in ("all", "unflagged"):
                search[part] = dict(reversed(list(search[part].items())))
    results = with_question4(committed(), found)
    checked = table.checked(results, table.gate_files(), table.set_sizes())
    assert table.readme_tables(checked)[3] == readme_table(judged["rerun"])
    assert rows(table.document(checked), "### The searches") == rows(
        document(judged["rerun"]), "### The searches"
    )


def readme_table(found: dict[str, Any]) -> list[str]:
    """Question 4's README table, from the committed results with ``found``'s question 4."""
    table = script()
    results = with_question4(committed(), found)
    return table.readme_tables(table.checked(results, table.gate_files(), table.set_sizes()))[3]


HEAD = (
    "| Surrogate | Search | Candidates | Solves | Survive | Not verified | Unflagged that survive |"
)
S0, S2 = "| S0 (Gaussian process) |", "| S2 (Transolver ensemble) |"


def test_question_4_s_readme_table_gives_each_search_s_counts(judged: dict[str, dict[str, Any]]):
    """A row for each surrogate and search, plain before gated: its candidates, their solves, how
    many survive and how many are not verified, and how many of the unflagged ones survive of
    them; before the re-run, its counts alone; with a run missing, none; a gated search not run
    (no gate on lift or on drag), said so."""
    assert readme_table(judged["rerun"]) == [
        HEAD,
        "|---|---|---|---|---|---|---|",
        f"{S0} plain | 2 | 1 | 1 | 0 | 1 of 2 |",
        f"{S0} gated | 2 | 1 | 1 | 1 | 1 of 1 |",
        f"{S2} plain | 1 | 1 | 0 | 0 | 0 of 0 |",
        f"{S2} gated | 0 | 0 | 0 | 0 | 0 of 0 |",
    ]
    yet = "not re-run yet | not re-run yet | not re-run yet |"
    assert readme_table(judged["before"])[2:] == [
        f"{S0} plain | 2 | 1 | {yet}",
        f"{S0} gated | 2 | 1 | {yet}",
        f"{S2} plain | 1 | 1 | {yet}",
        f"{S2} gated | 0 | 0 | {yet}",
    ]
    assert readme_table(judged["a run not there"])[5] == (
        f"{S2} gated | no count: a run is missing | no count | no count | no count | no count |"
    )
    # A gated search left out, as ``checked()`` takes one only where its surrogate has no gate
    # on lift or on drag (the committed gates have both).
    found = copy.deepcopy(judged["rerun"]["question4"])
    del found["searches"]["S2"]["gated"]

    def cells(every: dict[str, Any], unflagged: dict[str, Any] | None) -> list[str]:
        return ["cells"]

    rows_ = script().by_search(found, cells, 5)
    assert [" | ".join(row) for row in rows_][2:] == [
        "S2 (Transolver ensemble) | plain | cells",
        "S2 (Transolver ensemble) | gated | not searched: no gate | not searched | not searched"
        " | not searched | not searched",
    ]


Q4 = "## Question 4: does its optimum survive a re-run in CFD?"
#: The intro's line on how question 4's numbers are written, once it is there.
WRITTEN = (
    "- In question 4 a verified L/D and the ends of its band have three significant figures, or"
    " all as many more as show, as written, which side of each end the L/D lies on, or that it"
    " meets it; a verified drag's U is in Cd."
)


def document(found: dict[str, Any]) -> str:
    """``results.md`` from the committed results with ``found``'s question 4."""
    table = script()
    results = with_question4(committed(), found)
    return table.document(table.checked(results, table.gate_files(), table.set_sizes()))


def rows(text: str, heading: str) -> list[str]:
    """The rows of the table under a heading, without its header and its rule."""
    return [line for line in lines_under(text, heading) if line.startswith("|")][2:]


def test_question_4_is_written_after_question_3_and_nothing_else_changes(
    judged: dict[str, dict[str, Any]],
):
    text = document(judged["rerun"])
    lines = text.split("\n")
    assert lines[0] == "# Every number of questions 1 to 4"
    assert lines.index(Q3) < lines.index(Q4) < lines.index(ALSO)
    assert WRITTEN in " ".join(text.split())
    before = (script().HERE / "results.md").read_text()
    for heading in (Q1, Q2, Q3, ALSO):
        assert lines_under(text, heading) == lines_under(before, heading), heading


def test_question_4_gives_each_search_its_runs_and_each_candidate(
    judged: dict[str, dict[str, Any]],
):
    text = document(judged["rerun"])
    assert rows(text, "### The searches") == [
        f"{S0} plain | 2 | 1 | 1 | 0 | 2 | 1 | 1 |",
        f"{S0} gated | 2 | 1 | 1 | 1 | 1 | 0 | 1 |",
        f"{S2} plain | 1 | 1 | 0 | 0 | 0 | 0 | 0 |",
        f"{S2} gated | 0 | 0 | 0 | 0 | 0 | 0 | 0 |",
    ]
    runs = rows(text, "### The runs")
    assert len(runs) == 12
    assert runs[:6] == [
        f"{S0} plain | 0 | with a result | yes |",
        f"{S0} plain | 1 | with a result | yes |",
        f"{S0} plain | 2 | with a result | no |",
        f"{S0} gated | 0 | with a result | yes |",
        f"{S0} gated | 1 | stopped part-way, then with a result | yes |",
        f"{S0} gated | 2 | without a result, then without a result | no |",
    ]
    assert rows(text, "### The candidates") == [
        "| S0-plain-0 | its own | 1 | 0.01 | 100 | 97.02 to 103 | 0.97 | 0.0025 | 0.01 | no U |"
        " 97.04 | no | survives |",
        "| S0-plain-1 | S0-plain-0 | 1.01 | 0.01 | 101 | 98 to 104 | 0.97 | 0.0025 | 0.01 | no U"
        " | 97 | no | does not survive |",
        "| S0-gated-0 | its own | 0.8 | 0.01 | 80 | 77.4 to 82.6 | no value | no value | no value"
        " | no value | no value | no flag | not verified |",
        "| S0-gated-1 | S0-plain-0 | 0.98 | 0.01 | 98 | 95.1 to 101 | 0.97 | 0.0025 | 0.01 | no U"
        " | 97 | no | survives |",
        "| S2-plain-0 | its own | 1.2 | 0.01 | 120 | 117 to 123 | 1.1 | 0.001 | 0.01 | 0.001 |"
        " 110 | yes | does not survive |",
    ]
    assert rows(text, "### Each fine-trained surrogate's predictions of the candidates")[:3] == [
        "| S0-plain-0 | 0.97, 0.01, 97.04 | 1.5, 0.01, 150 | 0.9, 0.01, 90 | not there yet |",
        "| S0-plain-1 | 0.97, 0.01, 97 | 1.01, 0.01, 101 | 0.9, 0.01, 90 | not there yet |",
        "| S0-gated-0 | not verified | 0.8, 0.01, 80 | 0.9, 0.01, 90 | not there yet |",
    ]
    assert lines_under(text, "### For comparison")[1] == (
        "The training case with t of 12% or more and the highest fine-grid L/D, at its own Re:"
        " train-002, at Re = 2,500,000 and t = 12%, with Cl 1.25, Cd 0.01 and L/D 125."
    )


def test_a_verified_l_d_near_an_end_of_its_band_shows_which_side_of_each_it_lies_on(
    judged: dict[str, dict[str, Any]],
):
    """A verified L/D just below its band's low end (96.99 against 97.02), and one just below its
    high end (123.41 against 123.42): it and the ends to as many figures as show, as written,
    which side of each end it lies on, and the predictions' table writes it so too; another
    candidate's band about the same solve, and its L/D, to three."""
    text = document(judged["near an end"])
    candidates = rows(text, "### The candidates")
    assert [candidates[k] for k in (0, 1, 4)] == [
        "| S0-plain-0 | its own | 1 | 0.01 | 100 | 97.02 to 103 | 0.97 | 0.0025 | 0.01 | no U |"
        " 96.99 | no | does not survive |",
        "| S0-plain-1 | S0-plain-0 | 1.01 | 0.01 | 101 | 98 to 104 | 0.97 | 0.0025 | 0.01 | no U"
        " | 97 | no | does not survive |",
        "| S2-plain-0 | its own | 1.2 | 0.01 | 120 | 116.62 to 123.42 | 1.23 | 0.001 | 0.01 |"
        " 0.001 | 123.41 | yes | survives |",
    ]
    predicted = rows(text, "### Each fine-trained surrogate's predictions of the candidates")
    assert [row.split(" | ")[1] for row in (predicted[0], predicted[4])] == [
        "0.97, 0.01, 96.99",
        "1.23, 0.01, 123.41",
    ]


def test_a_prediction_a_surrogate_could_not_make_or_of_no_drag_is_said_so(
    judged: dict[str, dict[str, Any]],
):
    predicted = rows(
        document(judged["predictions"]),
        "### Each fine-trained surrogate's predictions of the candidates",
    )
    assert predicted[:2] == [
        "| S0-plain-0 | 0.97, 0.01, 97.04 | 1.5, 0.01, 150 | could not predict it |"
        " not there yet |",
        "| S0-plain-1 | 0.97, 0.01, 97 | 1.01, 0.01, 101 | 0.9, 0, no value | not there yet |",
    ]


def test_question_4_before_its_re_run_or_with_a_run_missing_says_so(
    judged: dict[str, dict[str, Any]],
):
    yet = " | ".join(["not re-run yet"] * 7)
    text = document(judged["before"])
    assert rows(text, "### The searches")[0] == (
        f"{S0} plain | 2 | 1 | {' | '.join(['not re-run yet'] * 5)} |"
    )
    assert rows(text, "### The candidates")[0] == (
        f"| S0-plain-0 | its own | 1 | 0.01 | 100 | 97 to 103 | {yet} |"
    )
    assert "- Not in `results.json` yet: S2-fine-500-candidates, question 4's re-runs." in text
    assert rows(text, "### Each fine-trained surrogate's predictions of the candidates")[0] == (
        "| S0-plain-0 | not re-run yet | 1.5, 0.01, 150 | 0.9, 0.01, 90 | not there yet |"
    )
    text = document(judged["a run not there"])
    assert rows(text, "### The searches")[3] == (
        f"{S2} gated | no count: a run is missing | {' | '.join(['no count'] * 6)} |"
    )
    assert rows(text, "### The runs")[-1] == f"{S2} gated | 2 | the run is missing | no record |"
    assert "- Not in `results.json` yet: S2-fine-500-candidates, S2-gated-2." in text


@pytest.mark.parametrize(
    ("taken", "seen"),
    [
        ("0.0025", [(0, "verified", "Cl_U"), (1, "verified", "Cl_U"), (3, "verified", "Cl_U")]),
        ("117", [(4, "band", 0)]),
        ("110", [(4, "verified", "L/D")]),
    ],
)
def test_a_verified_value_or_band_end_taken_out_is_seen(
    taken: str, seen: list[tuple[Any, ...]], judged: dict[str, dict[str, Any]]
):
    """Each is held to its own text, not to the others written with it: the U of a verified
    lift (three candidates share its solve), an end of S2-plain-0's band, or its verified L/D,
    taken out of question 4's part."""
    table = script()
    found = {"question4": with_question4(committed(), judged["rerun"])["question4"]}
    part = "\n".join(lines_under(document(judged["rerun"]), Q4))
    assert unwritten(table, found, part) == []
    paths = [("question4", "candidates", *path) for path in seen]
    assert unwritten(table, found, part.replace(taken, "?")) == paths


def test_every_number_and_word_of_question_4_is_written(judged: dict[str, dict[str, Any]]):
    table = script()
    for kind, found in judged.items():
        results = with_question4(committed(), found)
        text = document(found)
        assert unwritten(table, {"question4": results["question4"]}, text) == [], kind


def test_the_command_writes_question_4_from_results_that_have_it(
    tmp_path: Path, judged: dict[str, dict[str, Any]]
):
    """``table.py`` run as the one command, on a copy whose ``results.json`` has the made-up
    question 4 with its re-run: the README's table and ``results.md`` as ``written()`` and
    ``document()`` give them from the same results checked."""
    results = with_question4(committed(), judged["rerun"])
    copy_ = copied(tmp_path)
    (copy_ / "studies" / "surrogates" / "results.json").write_text(json.dumps(results, indent=1))
    ran(copy_, tmp_path)
    table = script()
    found = table.checked(results, table.gate_files(), table.set_sizes())
    readme = (copy_ / "README.md").read_text()
    assert readme == table.written((table.ROOT / "README.md").read_text(), found)
    assert f"{S0} plain | 2 | 1 | 1 | 0 | 1 of 2 |" in readme.split("\n")
    report = (copy_ / "studies" / "surrogates" / "results.md").read_text()
    assert report == table.document(found) and Q4 in report.split("\n")
