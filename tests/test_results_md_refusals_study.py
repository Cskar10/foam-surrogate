"""The results ``studies/surrogates/table.py`` refuses to write into ``results.md``: a number over
other cases than its row's or its set's in the dataset's manifest, an answer the prereg does not
ask for or that does not follow from what it is read from (or with nothing to read it from), each
count of cases one more or one fewer, and each count that is not a whole number within its cases;
each answer, hypothesis and name of question 1's highest |E|/U otherwise, each record question 3
may hold or not held otherwise, each gate of the gates' files taken out and each ensemble without
its five members, in the committed results too, each refused by the rule it is there for;
question 4 as ``judge.py`` writes it, taken; the ties broken as ``judge.py`` breaks them; and a
refusal that leaves both files as they were. Every refusal is ``checked()``'s, which runs before
anything is written. From made-up results laid out as ``judge.py``, ``fit.py`` and ``s2gate.py``
write them (``test_results_md_study.made_up``)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from itertools import product
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

from foam_surrogate.judge import CLASS_CASES
from test_judge_study import build as judged_repository
from test_judge_study import script as judge_script
from test_results_md_study import (
    BEATS,
    KNOWS,
    NONE_SHOWN,
    NOT_SHOWN,
    POPULATIONS,
    Q1,
    Q3,
    SETS,
    SIZES,
    WORSE,
    made_up,
    put,
    report,
    rows_under,
    script,
)

QUANTITIES = ("Cl", "Cd")


def wrong(*changes: tuple[tuple[Any, ...], Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Made-up results and gates with each change made: a path into the results (into the gates
    where it starts with ``gates``), and the value put there."""
    results, gates = made_up()
    for path, value in changes:
        if path[0] == "gates":
            put(gates, path[1:], value)
        else:
            put(results, path, value)
    return results, gates


def moved(path: tuple[Any, ...], into: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Made-up results and gates with the record at ``path`` (its last key a population; into the
    gates where it starts with ``gates``) put under the other population's name too: a record
    that holds together, over the wrong cases."""
    results, gates = made_up()
    node: Any = gates if path[0] == "gates" else results
    for key in path[1:-1] if path[0] == "gates" else path[:-1]:
        node = node[key]
    node[into] = node[path[-1]]
    return results, gates


def answered_otherwise() -> tuple[dict[str, Any], dict[str, Any]]:
    """Made-up results with question 3's answer on one set turned to the other answer."""
    results, gates = made_up()
    found = results["question3"]["S2"]["Cl"]["thick"]["all"]
    found["answer"] = NOT_SHOWN if found["answer"] == KNOWS else KNOWS
    return results, gates


def with_u(cases: int, high_is: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Made-up results with question 1's record of S0's lift on all the thick cases over
    ``cases`` cases with a U, and the highest |E|/U it gives named ``high_is``."""
    results, gates = made_up()
    found = results["question1"]["S0"]["Cl"]["thick"]["all"]
    for key in ("within_error_bar", "ratio_median", "ratio_high", "u_median"):
        found[key] |= {"cases": cases, "left_out": found["cases"] - cases}
    found["within_error_bar"]["count"] = cases - 1
    found["ratio_high_is"] = high_is
    return results, gates


Q3_ROW = ("question3", "S2", "Cd", "thick", "all")
TOO_FEW = (((*Q3_ROW, "failing"), 4), ((*Q3_ROW, "others"), 26))
UNSCORED = tuple(
    ((*Q3_ROW, *key), None) for key in (("gate", "auroc"), ("sigma",), ("distance",))
) + (((*Q3_ROW, "extra", "OODGuard", "auroc"), None),)
OTHER_CASES = "a number over other cases than its row's"
SET_SIZE = "a number over more or fewer cases than its set has"
UNASKED = "an answer where the prereg asks for none"
RANKED = "an AUROC where too few predictions fail or pass, or none or no interval"
GATE = "a gate where the gates' file has none, or none where it has one"
Q1_ANSWER = "an answer that does not follow from the median of |E|/U"
Q3_ANSWER = "an answer that does not follow from the interval of g's AUROC"
Q3_CASES = "failing and other predictions that are not its set's cases"
TIED_Q1 = ("question1", "S0", "Cd", "thick", "unflagged")
TIED_Q3 = ("question3", "S1", "Cd", "230xx", "all")
Q3_GUARD = ("question3", "S2", "Cd", "test", "all")
Q2_ASKED = ("question2", "S0", "Cl", "coarse", "test", "all")
Q1_ROW = ("question1", "S0", "Cl", "test", "all")
COVERED = ("also", "coverage", "S0", "Cd", "test", "all")
VALUELESS = "an interval without its value"
COUNT = "a count outside the cases it counts"
WHOLE = "a count that is not a whole number of cases"
MEMBERS = "an ensemble without its 5 members"
VALIDATION = "counts over more or fewer cases than the validation set has"


@pytest.mark.parametrize(
    ("made", "what"),
    [
        # question 1: a number that needs U over other cases than those with a U, a number over
        # more cases than the set has, a whole record over one population put under the other,
        # an answer its median does not give (a median of exactly 1 is not bigger), and a
        # maximum of |E|/U where judge.py gives its 95th percentile
        (
            wrong((("question1", "S0", "Cl", "test", "all", "ratio_median", "cases"), 27)),
            OTHER_CASES,
        ),
        (
            wrong((("question1", "S1", "Cd", "thick", "all", "within_tolerance", "cases"), 31)),
            OTHER_CASES,
        ),
        (moved(("question1", "S0", "Cl", "test", "unflagged"), "all"), SET_SIZE),
        (moved(("question1", "S1", "Cd", "thick", "all"), "unflagged"), SET_SIZE),
        (wrong((("question1", "S0", "Cl", "test", "all", "answer"), "bigger")), Q1_ANSWER),
        (
            wrong(((*TIED_Q1, "ratio_median", "value"), 1.0), ((*TIED_Q1, "answer"), "bigger")),
            Q1_ANSWER,
        ),
        (
            wrong((("question1", "S0", "Cl", "test", "all", "ratio_high_is"), "maximum")),
            "a maximum of |E|/U over 148 cases, not its 95th percentile",
        ),
        (with_u(20, "maximum"), "a maximum of |E|/U over 20 cases, not its 95th percentile"),
        (
            with_u(19, "95th percentile"),
            "a 95th percentile of |E|/U over 19 cases, not its maximum",
        ),
        (
            wrong(
                (
                    ("question1", "S2", "Cl", "230xx", "unflagged", "ratio_high_is"),
                    "95th percentile",
                )
            ),
            "a 95th percentile of |E|/U over 17 cases, not its maximum",
        ),
        # question 2: numbers over other cases than their row's or their set's, an answer or a
        # hypothesis where the prereg asks for none, and one that its interval does not give
        (
            wrong(
                (
                    (
                        "question2",
                        "S1",
                        "Cl",
                        "medium",
                        "thick",
                        "all",
                        "sd_difference",
                        "left_out",
                    ),
                    2,
                )
            ),
            OTHER_CASES,
        ),
        (moved(("question2", "S0", "Cl", "coarse", "test", "unflagged"), "all"), SET_SIZE),
        (moved(("question2", "S1", "Cd", "medium", "230xx", "all"), "unflagged"), SET_SIZE),
        (wrong((("question2", "S0", "Cd", "medium", "test", "all", "answer"), WORSE)), UNASKED),
        (
            wrong((("question2", "S0", "Cd", "coarse", "thick", "all", "hypothesis"), "supported")),
            UNASKED,
        ),
        (
            wrong((("question2", "S0", "Cl", "coarse", "test", "all", "answer"), WORSE)),
            "an answer that does not follow from the interval beside it",
        ),
        (
            wrong(
                (("question2", "S0", "Cl", "coarse", "test", "all", "hypothesis"), "not supported")
            ),
            "a hypothesis that does not follow from the intervals",
        ),
        # question 3: counts that are not the set's, no answer where there is one, an answer
        # its interval does not give (a low end of exactly 0.5 is not above it), an answer or
        # an AUROC despite too few failures, an AUROC missing or without its interval, a gate
        # the gates' files do not hold, S2 without its OODGuard, a catch or false-alarm rate
        # missing where predictions fail or pass, and a catch rate over other cases than the
        # failing ones
        (wrong(((*Q3_ROW, "failing"), 9)), Q3_CASES),
        (moved(("question3", "S0", "Cl", "test", "unflagged"), "all"), Q3_CASES),
        (moved(("question3", "S2", "Cl", "thick", "all"), "unflagged"), Q3_CASES),
        (wrong((("question3", "S2", "Cd", "test", "unflagged", "answer"), None)), Q3_ANSWER),
        (answered_otherwise(), Q3_ANSWER),
        (
            wrong(((*TIED_Q3, "gate", "auroc", "low"), 0.5), ((*TIED_Q3, "answer"), KNOWS)),
            Q3_ANSWER,
        ),
        (wrong(*TOO_FEW, *UNSCORED, ((*Q3_ROW, "answer"), KNOWS)), Q3_ANSWER),
        (wrong(*TOO_FEW), RANKED),
        (wrong((("question3", "S2", "Cl", "thick", "all", "gate", "auroc"), None)), RANKED),
        (wrong((("question3", "S2", "Cl", "thick", "all", "gate", "auroc", "low"), None)), RANKED),
        (wrong((("question3", "S0", "Cd", "test", "unflagged", "sigma", "high"), None)), RANKED),
        (wrong((("question3", "S1", "Cl", "thick", "all", "gate"), None)), GATE),
        (wrong((("gates", "S1", "Cl", "gate"), None)), GATE),
        (wrong((("question3", "S2", "Cd", "test", "all", "extra"), {})), "without its OODGuard"),
        (
            wrong(
                (
                    ("question3", "S0", "Cd", "test", "all", "extra"),
                    {"OODGuard": {"catch": None, "false_alarm": None, "auroc": None}},
                )
            ),
            "another surrogate with one",
        ),
        (
            wrong((("question3", "S1", "Cd", "thick", "unflagged", "gate", "catch"), None)),
            "a catch rate that does not fit its counts",
        ),
        (
            wrong(
                (("question3", "S2", "Cl", "test", "all", "extra", "OODGuard", "false_alarm"), None)
            ),
            "a false-alarm rate that does not fit its counts",
        ),
        (
            wrong((("question3", "S1", "Cl", "thick", "all", "gate", "catch", "cases"), 9)),
            OTHER_CASES,
        ),
        # a record whose counts are its row's but which does not hold together in itself: S2's
        # OODGuard there but null (or S0's there, null), an interval without its value (question
        # 2's, the coverage's, one with its high end alone and one with its low end alone), and a
        # count outside the cases it counts (one more than all of them, one more than those taken
        # where some are left out, none at all, one fewer than none, cases and left out moved
        # together below none, failing and others moved together below none, a gate's count
        # above its validation cases)
        (wrong(((*Q3_GUARD, "extra", "OODGuard"), None)), "without its OODGuard"),
        (
            wrong((("question3", "S0", "Cd", "test", "all", "extra"), {"OODGuard": None})),
            "another surrogate with one",
        ),
        (wrong(((*Q2_ASKED, "mean_abs_difference", "value"), None)), VALUELESS),
        (wrong((("also", "coverage", "S1", "Cd", "thick", "unflagged", "value"), None)), VALUELESS),
        (wrong(((*COVERED, "value"), None), ((*COVERED, "low"), None)), VALUELESS),
        (wrong(((*COVERED, "value"), None), ((*COVERED, "high"), None)), VALUELESS),
        (
            wrong((("question1", "S0", "Cl", "test", "all", "within_tolerance", "count"), 151)),
            COUNT,
        ),
        (wrong(((*Q1_ROW, "within_error_bar", "count"), 149)), COUNT),
        (wrong(((*Q1_ROW, "within_tolerance", "count"), None)), WHOLE),
        (wrong((("question3", "S1", "Cd", "test", "all", "gate", "catch", "count"), -1)), WHOLE),
        (wrong(((*COVERED, "cases"), 151), ((*COVERED, "left_out"), -1)), WHOLE),
        (wrong(((*Q3_ROW, "failing"), -1), ((*Q3_ROW, "others"), 31)), WHOLE),
        (
            wrong((("gates", "S2", "OODGuard", "all", "flagged"), 51)),
            f"gate-S2.json: S2/OODGuard/all: {COUNT}",
        ),
        (wrong((("gates", "S2", "Cd", "all", "failing"), 77)), f"gate-S2.json: S2/Cd/all: {COUNT}"),
        (
            wrong((("gates", "S0", "Cl", "unflagged", "flagged_by_d"), 32)),
            f"gate.json: S0/Cl/unflagged: {COUNT}",
        ),
        # the gates' counts over other cases than the validation set's
        (wrong((("gates", "S0", "Cl", "all", "cases"), 49)), "gate.json: S0/Cl/all"),
        (moved(("gates", "S1", "Cd", "all"), "unflagged"), "gate.json: S1/Cd/unflagged"),
        (wrong((("gates", "S2", "OODGuard", "unflagged", "cases"), 30)), "gate-S2.json"),
        (moved(("gates", "S2", "OODGuard", "all"), "unflagged"), "gate-S2.json: S2/OODGuard"),
        # what is reported beside the answers: members over other cases than one another's, and
        # numbers over other cases than their set's
        (
            wrong((("also", "members", "S2", "Cd", "230xx", "unflagged", 3, "left_out"), 1)),
            OTHER_CASES,
        ),
        (moved(("also", "members", "S2", "Cl", "test", "unflagged"), "all"), SET_SIZE),
        (moved(("also", "members", "S1", "Cl", "230xx", "all"), "unflagged"), SET_SIZE),
        (moved(("also", "spearman", "S0", "Cl", "test", "unflagged"), "all"), SET_SIZE),
        (moved(("also", "spearman", "S2", "Cd", "thick", "all"), "unflagged"), SET_SIZE),
        (moved(("also", "coverage", "S2", "Cd", "thick", "unflagged"), "all"), SET_SIZE),
        (moved(("also", "coverage", "S0", "Cl", "test", "all"), "unflagged"), SET_SIZE),
        (moved(("also", "learning_curve", "S1", "Cd", "64", "unflagged"), "all"), SET_SIZE),
        (moved(("also", "learning_curve", "S0", "Cl", "128", "all"), "unflagged"), SET_SIZE),
        (wrong((("also", "moment", "S0", "test", "all", "ratio", "left_out"), 0)), SET_SIZE),
        (moved(("also", "moment", "S1", "thick", "all"), "unflagged"), SET_SIZE),
        (moved(("also", "fields", "surface_tau_y", "unflagged"), "all"), SET_SIZE),
        (moved(("also", "fields", "box_u", "all"), "unflagged"), SET_SIZE),
    ],
)
def test_results_whose_counts_or_answers_do_not_hold_together_are_refused(
    made: tuple[dict[str, Any], dict[str, Any]], what: str
):
    with pytest.raises(ValueError, match=re.escape(what)):
        script().checked(*made, SIZES)


COUNTS = ("cases", "left_out", "failing", "others")
#: What the gates' files count: the validation cases, and of them the failing and flagged ones.
GATE_FILE_COUNTS = ("cases", "failing", "flagged", "flagged_by_sigma", "flagged_by_d")
#: Every answer, hypothesis and name each question gives, by the key it stands under (question 1's
#: name of its highest |E|/U among them), and the refusal each meets given otherwise where the
#: prereg asks for it; where it asks for none (question 2 off the coarse grid's test set), the
#: refusal is ``UNASKED``.
SAID = {
    ("question1", "answer"): (("bigger", "not bigger"), Q1_ANSWER),
    ("question1", "ratio_high_is"): (("95th percentile", "maximum"), "of |E|/U over"),
    ("question2", "answer"): (
        (BEATS, WORSE, NONE_SHOWN),
        "an answer that does not follow from the interval beside it",
    ),
    ("question2", "hypothesis"): (
        ("supported", "not supported"),
        "a hypothesis that does not follow from the intervals beside it",
    ),
    ("question3", "answer"): ((KNOWS, NOT_SHOWN), Q3_ANSWER),
}
#: What question 3's record of a set may hold or not, and the refusal each meets held where it
#: should not be or not held where it should: its gate, and the gate's rates and AUROC; the AUROCs
#: of σ and d; and S2's OODGuard, with its rates and AUROC.
OPTIONAL = {
    "gate": GATE,
    "catch": "a catch rate that does not fit its counts",
    "false_alarm": "a false-alarm rate that does not fit its counts",
    "auroc": RANKED,
    "sigma": RANKED,
    "distance": RANKED,
    "OODGuard": "S2 without its OODGuard, or another surrogate with one",
}
Made = tuple[dict[str, Any], dict[str, Any]]
#: A change: a path (as ``holder`` reads it), the value put there, and the text of the refusal it
#: is there to meet (None where any refusal will do).
Change = tuple[tuple[Any, ...], Any, str | None]


def counts_in(
    tree: Any, keys: tuple[str, ...] = COUNTS, path: tuple[Any, ...] = ()
) -> list[tuple[Any, ...]]:
    """The path of every count in ``tree`` under one of ``keys`` (those of cases if none are
    given)."""
    if isinstance(tree, dict):
        node = cast(dict[str, Any], tree)
        out: list[tuple[Any, ...]] = []
        for key, value in node.items():
            if key in keys and isinstance(value, int):
                out.append((*path, key))
            else:
                out += counts_in(value, keys, (*path, key))
        return out
    if isinstance(tree, list):
        items = cast(list[Any], tree)
        return [
            found for k, item in enumerate(items) for found in counts_in(item, keys, (*path, k))
        ]
    return []


def under(tree: Any, keys: tuple[str, ...], path: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    """The path of every value under one of ``keys`` in ``tree``, whatever it holds, and of those
    under one of them inside it."""
    if isinstance(tree, dict):
        node = cast(dict[str, Any], tree)
        out: list[tuple[Any, ...]] = []
        for key, value in node.items():
            out += [(*path, key)] if key in keys else []
            out += under(value, keys, (*path, key))
        return out
    if isinstance(tree, list):
        items = cast(list[Any], tree)
        return [found for k, item in enumerate(items) for found in under(item, keys, (*path, k))]
    return []


def holder(made: Made, path: tuple[Any, ...]) -> Any:
    """What holds the value at ``path``: in the results, or in the gates where it starts with
    ``gates``."""
    node: Any = made[1] if path[0] == "gates" else made[0]
    for key in path[1:-1] if path[0] == "gates" else path[:-1]:
        node = node[key]
    return node


def let_through(
    table: ModuleType, made: Made, sizes: dict[tuple[str, str], int], changes: list[Change]
) -> list[tuple[Any, ...]]:
    """The changes ``checked()`` does not refuse as each is there to be refused, each made alone
    and then undone: its path, the value put there, and the refusal it met instead (None where
    it met none). A change another rule refuses first cannot show that its own rule holds."""
    missed: list[tuple[Any, ...]] = []
    for path, wrong, what in changes:
        node, key = holder(made, path), path[-1]
        stood = key in node
        before = node[key] if stood else None
        node[key] = wrong
        try:
            table.checked(*made, sizes)
            missed.append((*path, wrong, None))
        except ValueError as error:
            if what is not None and what not in str(error):
                missed.append((*path, wrong, str(error)))
        finally:
            if stood:
                node[key] = before
            else:
                del node[key]
    return missed


def same(found: Any) -> Any:
    """``found`` itself, in place of a deep copy of it."""
    return found


@pytest.fixture
def uncopied(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The script, its ``checked()`` taking the results and the gates as they are: the copies it
    makes refuse nothing and are tested apart, and a sweep is the faster without them."""
    table = script()
    monkeypatch.setattr(table, "copy", SimpleNamespace(deepcopy=same))
    return table


def results_of(name: str, table: ModuleType) -> tuple[Made, dict[tuple[str, str], int]]:
    """The made-up results and gates with their sets' sizes, or the committed ones with the
    dataset's manifest's."""
    if name == "made-up":
        return made_up(), SIZES
    committed = json.loads((table.HERE / "results.json").read_text())
    return (committed, table.gate_files()), table.set_sizes()


def own_refusal(path: tuple[Any, ...], count: int) -> str | None:
    """The refusal a count of cases changed to ``count`` meets: below none, as not a whole number;
    a record's own count, by the rule on its set's size (in questions 1 and 2, and the gates'
    validation cases) or, in question 3, on its failing and other predictions; None for a count
    within a record, which the rule on its row's cases or on what it counts may meet first."""
    if count < 0:
        return WHOLE
    if path[0] == "gates":
        return VALIDATION if path[-1] == "cases" else None
    if len(path) != {"question1": 6, "question2": 7, "question3": 6}.get(path[0]):
        return None
    return Q3_CASES if path[0] == "question3" else SET_SIZE


def test_every_count_of_cases_one_more_or_one_fewer_is_refused(uncopied: ModuleType):
    """Each count of cases in the made-up results, and each of the gates' validation cases, one
    more or one fewer is refused, a record's own count by the rule it is there for
    (``own_refusal``): no count is written unchecked. (The gates' failing predictions are as
    their file holds them; nothing else counts them.)"""
    made = made_up()
    uncopied.checked(*made, SIZES)
    found = counts_in(made[0])
    found += [("gates", *path) for path in counts_in(made[1]) if path[-1] == "cases"]
    assert len(found) > 3000
    changes: list[Change] = []
    for path in found:
        for step in (1, -1):
            count = holder(made, path)[path[-1]] + step
            changes.append((path, count, own_refusal(path, count)))
    assert sum(what is not None for _, _, what in changes) > 500
    assert let_through(uncopied, made, SIZES, changes) == []


def test_every_count_that_is_not_a_whole_number_within_its_cases_is_refused(
    uncopied: ModuleType,
):
    """Each count in the made-up results (a share's, and the cases taken, left out, failing and
    passing) and in the gates' files, made null, one fewer than none, a fraction, a bool or the
    same number as a float, or, where it counts some of its record's cases, one more than they
    are, is refused, and refused as such: as a count that is not a whole number, or as one
    outside the cases it counts (a set's failing predictions as not its cases), so no count is
    written that is not a whole number within its cases."""
    made = made_up()
    found = counts_in(made[0], (*COUNTS, "count"))
    found += [("gates", *path) for path in counts_in(made[1], GATE_FILE_COUNTS)]
    assert len(found) > 3500
    changes: list[Change] = []
    for path in found:
        node = holder(made, path)
        count: int = node[path[-1]]
        wrongs = (None, -1, 0.5, count == 0, float(count))  # the bool never the count
        changes += [(path, wrong, WHOLE) for wrong in wrongs]
        if path[-1] not in ("cases", "left_out"):
            set_cases = path[0] == "question3" and path[-1] in ("failing", "others")
            changes.append((path, node["cases"] + 1, Q3_CASES if set_cases else COUNT))
    assert let_through(uncopied, made, SIZES, changes) == []


def test_question_4_as_the_frozen_judge_py_writes_it_is_not_refused(tmp_path: Path):
    """The committed results with a question 4 as the frozen ``judge.py`` writes it once its
    re-runs are in (``test_judge_study``'s made-up repository, a verified candidate's flag among
    it) are taken: the counts are checked where ``checked()`` checks the results, in questions 1
    to 3, what is reported beside them and the gates' files, and question 4's own records, with
    their bools, are not read as theirs."""
    judged_repository(tmp_path)
    question4 = judge_script().numbers(tmp_path)["question4"]
    assert any(found["verified"] is not None for found in question4["candidates"])
    table = script()
    results = json.loads((table.HERE / "results.json").read_text())
    table.checked(results | {"question4": question4}, table.gate_files(), table.set_sizes())


@pytest.mark.parametrize("name", ["made-up", "committed"])
def test_every_answer_hypothesis_and_name_given_otherwise_or_none_is_refused(
    uncopied: ModuleType, name: str
):
    """Each answer and hypothesis of questions 1 to 3, and question 1's name of its highest
    |E|/U, in the made-up results and in the committed ones, turned to each other one its
    question gives or to none, is refused by the rule it is there for (``SAID``): only the one
    its number or interval gives stands, on either population of every set, for each surrogate
    and quantity, and none where the prereg asks for none."""
    made, sizes = results_of(name, uncopied)
    changes: list[Change] = []
    for (question, key), (said, what) in SAID.items():
        for path in under(made[0][question], (key,), (question,)):
            now = holder(made, path)[key]
            asked = question != "question2" or path[3:5] == uncopied.ASKED
            changes += [
                (path, other, what if asked else UNASKED) for other in (*said, None) if other != now
            ]
    assert len(changes) == 608
    assert let_through(uncopied, made, sizes, changes) == []


def fitted(made: Made, path: tuple[Any, ...], record: dict[str, Any]) -> dict[str, Any]:
    """``record`` given at ``path`` in question 3's record of a set, over the predictions its place
    counts (a catch rate over the failing ones, a false-alarm rate over the others, an AUROC over
    both), none left out and none counted: so that nothing but the rule on whether it is there
    can refuse it."""
    row = holder(made, path[:6])
    cases = {"catch": row["failing"], "false_alarm": row["others"]}
    fit = {"cases": cases.get(path[-1], row["failing"] + row["others"]), "left_out": 0}
    return record | fit | ({"count": 0} if "count" in record else {})


def guarded(made: Made, path: tuple[Any, ...], held: dict[str, Any]) -> dict[str, Any]:
    """An OODGuard given at ``path``, in S0's or S1's record of a set: each of its rates and its
    AUROC (as ``held`` has them) fitted there (``fitted``), and none where that record's
    predictions give none (none failing, none passing, or fewer than ``CLASS_CASES`` of either):
    so that nothing but the rule that S2 alone has one can refuse it."""
    row = holder(made, path[:6])
    there = {
        "catch": row["failing"] > 0,
        "false_alarm": row["others"] > 0,
        "auroc": min(row["failing"], row["others"]) >= CLASS_CASES,
    }
    return {key: fitted(made, (*path, key), held[key]) if there[key] else None for key in there}


@pytest.mark.parametrize("name", ["made-up", "committed"])
def test_every_record_question_3_may_hold_or_not_held_otherwise_is_refused(
    uncopied: ModuleType, name: str
):
    """Each record of question 3 that a result may hold or not (``OPTIONAL``), in the made-up
    results and in the committed ones, taken out where it is held or given where it is not
    (fitted over the predictions it would count), an OODGuard given to S0's or S1's (fitted so),
    and each gate of the gates' files taken out (refused at the first of its records), is refused
    by the rule it is there for: a gate exactly where the gates' files have one, a rate exactly
    where predictions fail or pass, an AUROC exactly where enough do, and an OODGuard on S2's
    alone, on either population of every set."""
    made, sizes = results_of(name, uncopied)
    found = under(made[0]["question3"], tuple(OPTIONAL), ("question3",))
    held: dict[str, Any] = {}
    for path in found:
        if holder(made, path)[path[-1]] is not None:
            held.setdefault(path[-1], holder(made, path)[path[-1]])
    changes: list[Change] = [
        (
            path,
            None
            if holder(made, path)[path[-1]] is not None
            else fitted(made, path, held[path[-1]]),
            OPTIONAL[path[-1]],
        )
        for path in found
    ]
    for surrogate, quantity, set_, population in product(
        ("S0", "S1"), QUANTITIES, SETS, POPULATIONS
    ):
        path = ("question3", surrogate, quantity, set_, population, "extra", "OODGuard")
        changes.append((path, guarded(made, path, held), OPTIONAL["OODGuard"]))
    for surrogate, quantity in product(("S0", "S1", "S2"), QUANTITIES):
        path = ("gates", surrogate, quantity, "gate")
        assert holder(made, path)["gate"] is not None
        changes.append((path, None, GATE))
    assert len(changes) == 390
    assert let_through(uncopied, made, sizes, changes) == []


@pytest.mark.parametrize("name", ["made-up", "committed"])
def test_an_ensemble_with_a_member_taken_out_or_one_more_is_refused(
    uncopied: ModuleType, name: str
):
    """Each ensemble's members, in the made-up results and in the committed ones, with one taken
    out or one more, are refused as an ensemble without its five members, on either population
    of every set."""
    made, sizes = results_of(name, uncopied)
    changes: list[Change] = []
    for surrogate, quantity, set_, population in product(
        ("S1", "S2"), QUANTITIES, SETS, POPULATIONS
    ):
        path = ("also", "members", surrogate, quantity, set_, population)
        five: list[Any] = holder(made, path)[population]
        changes += [(path, members, MEMBERS) for members in (five[:-1], [*five, five[0]])]
    assert len(changes) == 64
    assert let_through(uncopied, made, sizes, changes) == []


def test_a_median_of_exactly_1_is_not_bigger_and_an_auroc_s_low_end_of_exactly_0_5_not_above():
    """Each tie as judge.py breaks it: a median of exactly 1 is not bigger, a low end of exactly
    0.5 is not above 0.5, and the 95th percentile is taken from 20 cases with a U."""
    results, gates = with_u(20, "95th percentile")
    put(results, (*TIED_Q1, "ratio_median", "value"), 1.0)
    put(results, (*TIED_Q1, "answer"), "not bigger")
    put(results, (*TIED_Q3, "gate", "auroc", "low"), 0.5)
    put(results, (*TIED_Q3, "answer"), NOT_SHOWN)
    text = report(results, gates)
    q1 = [row for row in rows_under(text, Q1) if row.startswith("| S0 (Gaussian process) | ")]
    assert any(
        "| drag | thick | unflagged, 11 |" in row and row.endswith("| not bigger |") for row in q1
    )
    assert any("| lift | thick | all, 30 |" in row and "| 95th percentile, " in row for row in q1)
    scored = rows_under(text, Q3)
    assert any(
        row.startswith("| S1 (MLP ensemble) | drag | 230xx | all, 30 |")
        and "(0.5 to " in row
        and row.endswith(f"| {NOT_SHOWN} |")
        for row in scored
    )


def without_u() -> Made:
    """Made-up results with question 1's record of S0's lift on all the thick cases over no case
    with a U: no share within U, no median of |E|/U, and so no answer."""
    results, gates = with_u(0, "maximum")
    found = results["question1"]["S0"]["Cl"]["thick"]["all"]
    found["within_error_bar"] |= {"count": 0, "value": None, "low": None, "high": None}
    for key in ("ratio_median", "ratio_high", "u_median"):
        found[key] |= {"value": None, "low": None, "high": None}
    found["answer"] = None
    return results, gates


def without_ends(key: str, said: str) -> Made:
    """Made-up results with question 2's asked record of S0's lift without the ends of the interval
    of ``key``, and so with no ``said`` (its answer or its hypothesis)."""
    results, gates = made_up()
    found = results["question2"]["S0"]["Cl"]["coarse"]["test"]["all"]
    found[key] |= {"low": None, "high": None}
    found[said] = None
    return results, gates


def no_answer_interval() -> Made:
    return without_ends("mean_abs_difference", "answer")


def no_spread_interval() -> Made:
    return without_ends("sd_difference", "hypothesis")


def ungated() -> Made:
    """Made-up results and gates with no gate on S0's lift, in the gates' file and in each of its
    records of question 3, and so no answer there."""
    results, gates = made_up()
    gates["S0"]["Cl"]["gate"] = None
    for set_, population in product(SETS, POPULATIONS):
        results["question3"]["S0"]["Cl"][set_][population] |= {"gate": None, "answer": None}
    return results, gates


UNGATED = ("question3", "S0", "Cl")
#: The gate S0's lift has on the thick set's unflagged cases in the made-up results.
THICK_GATE = made_up()[0]["question3"]["S0"]["Cl"]["thick"]["unflagged"]["gate"]


@pytest.mark.parametrize(
    ("made", "change", "what"),
    [
        (without_u, (("question1", "S0", "Cl", "thick", "all", "answer"), "bigger"), Q1_ANSWER),
        (
            no_answer_interval,
            ((*Q2_ASKED, "answer"), BEATS),
            "an answer that does not follow from the interval beside it",
        ),
        (
            no_spread_interval,
            ((*Q2_ASKED, "hypothesis"), "supported"),
            "a hypothesis that does not follow from the intervals beside it",
        ),
        (ungated, ((*UNGATED, "test", "all", "answer"), KNOWS), Q3_ANSWER),
        (ungated, ((*UNGATED, "thick", "unflagged", "gate"), THICK_GATE), GATE),
    ],
)
def test_an_answer_with_nothing_to_read_it_from_is_refused(
    made: Callable[[], Made], change: tuple[tuple[Any, ...], Any], what: str
):
    """A record with nothing its answer is read from (question 1's with no case with a U,
    question 2's asked record without the interval its answer or its hypothesis is read from,
    question 3's where neither it nor the gates' file has a gate) is taken with none, and refused
    with one; and a gate on one of those records alone, where the gates' file has none, is
    refused."""
    table = script()
    results, gates = made()
    table.checked(results, gates, SIZES)
    put(results, *change)
    with pytest.raises(ValueError, match=re.escape(what)):
        table.checked(results, gates, SIZES)


def manifest(path: Path) -> Path:
    """A dataset manifest whose sets have the sizes in ``SIZES``, the flagged cases last."""
    lines = ["name,set,flagged"]
    for set_ in ("train", "validation", *SETS):
        every, unflagged = SIZES[(set_, "all")], SIZES[(set_, "unflagged")]
        lines += [f"{set_}-{k:03d},{set_},{k >= unflagged}" for k in range(every)]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_the_sets_sizes_are_counted_from_the_dataset_s_manifest(tmp_path: Path):
    table = script()
    path = manifest(tmp_path / "manifest.csv")
    assert table.set_sizes(path) == SIZES
    path.write_text(path.read_text().replace("test-007,test,False", "test-007,test,no"))
    with pytest.raises(ValueError, match="manifest.csv: test-007"):
        table.set_sizes(path)


def test_a_refused_report_leaves_both_files_as_they_were(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    table = script()
    results, gates = made_up()
    (tmp_path / "gate.json").write_text(json.dumps({s: gates[s] for s in ("S0", "S1")}))
    (tmp_path / "gate-S2.json").write_text(json.dumps({"S2": gates["S2"]}))
    readme = "\n".join(["# x", *(line for pair in table.MARKERS for line in (*pair, "")), ""])
    (tmp_path / "README.md").write_text(readme)
    monkeypatch.setattr(table, "HERE", tmp_path)
    monkeypatch.setattr(table, "ROOT", tmp_path)
    monkeypatch.setattr(table, "RESULTS_MD", tmp_path / "results.md")
    monkeypatch.setattr(table, "MANIFEST", manifest(tmp_path / "manifest.csv"))
    unasked = ("question2", "S0", "Cd", "medium", "test", "all", "answer")
    put(results, unasked, WORSE)
    (tmp_path / "results.json").write_text(json.dumps(results))
    with pytest.raises(ValueError, match=UNASKED):
        table.main()
    assert (tmp_path / "README.md").read_text() == readme
    assert not (tmp_path / "results.md").exists()
    put(results, unasked, None)
    (tmp_path / "results.json").write_text(json.dumps(results))
    table.main()
    found = table.checked(results, gates, SIZES)
    assert (tmp_path / "README.md").read_text() == table.written(readme, found)
    assert (tmp_path / "results.md").read_text() == table.document(found)
