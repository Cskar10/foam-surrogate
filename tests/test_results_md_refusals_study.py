"""The results ``studies/surrogates/table.py`` refuses to write into ``results.md``: a number over
other cases than its row's or its set's in the dataset's manifest, an answer the prereg does not
ask for or that does not follow from what it is read from, each count of cases one more or one
fewer, and each count that is not a whole number within its cases; the ties broken as ``judge.py``
breaks them; and a refusal that leaves both files as they were. Every refusal is ``checked()``'s,
which runs before anything is written. From made-up results laid out as ``judge.py``, ``fit.py``
and ``s2gate.py`` write them (``test_results_md_study.made_up``)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from test_results_md_study import (
    KNOWS,
    NOT_SHOWN,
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
        # 2's, the coverage's, one with its high end alone), and a count outside the cases it
        # counts (one more than all of them, one more than those taken where some are left out,
        # none at all, one fewer than none, cases and left out moved together below none,
        # failing and others moved together below none, a gate's count above its validation
        # cases)
        (wrong(((*Q3_GUARD, "extra", "OODGuard"), None)), "without its OODGuard"),
        (
            wrong((("question3", "S0", "Cd", "test", "all", "extra"), {"OODGuard": None})),
            "another surrogate with one",
        ),
        (wrong(((*Q2_ASKED, "mean_abs_difference", "value"), None)), VALUELESS),
        (wrong((("also", "coverage", "S1", "Cd", "thick", "unflagged", "value"), None)), VALUELESS),
        (wrong(((*COVERED, "value"), None), ((*COVERED, "low"), None)), VALUELESS),
        (
            wrong((("question1", "S0", "Cl", "test", "all", "within_tolerance", "count"), 151)),
            COUNT,
        ),
        (wrong(((*Q1_ROW, "within_error_bar", "count"), 149)), COUNT),
        (wrong(((*Q1_ROW, "within_tolerance", "count"), None)), COUNT),
        (wrong((("question3", "S1", "Cd", "test", "all", "gate", "catch", "count"), -1)), COUNT),
        (wrong(((*COVERED, "cases"), 151), ((*COVERED, "left_out"), -1)), COUNT),
        (wrong(((*Q3_ROW, "failing"), -1), ((*Q3_ROW, "others"), 31)), Q3_CASES),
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


def test_every_count_of_cases_one_more_or_one_fewer_is_refused():
    """Each count of cases in the made-up results, and each of the gates' validation cases, one
    more or one fewer is refused: no count is written unchecked. (The gates' failing predictions
    are as their file holds them; nothing else counts them.)"""
    table = script()
    results, gates = made_up()
    table.checked(results, gates, SIZES)
    found = [(results, path) for path in counts_in(results)]
    found += [(gates, path) for path in counts_in(gates) if path[-1] == "cases"]
    assert len(found) > 3000
    passed: list[tuple[Any, ...]] = []
    for tree, path in found:
        node: Any = tree
        for key in path[:-1]:
            node = node[key]
        count = node[path[-1]]
        for step in (1, -1):
            node[path[-1]] = count + step
            try:
                table.checked(results, gates, SIZES)
                passed.append((*path, step))
            except ValueError:
                pass
            finally:
                node[path[-1]] = count
    assert passed == []


def same(found: Any) -> Any:
    """``found`` itself, in place of a deep copy of it."""
    return found


def test_every_count_that_is_not_a_whole_number_within_its_cases_is_refused(
    monkeypatch: pytest.MonkeyPatch,
):
    """Each count in the made-up results (a share's, and the cases taken, left out, failing and
    passing) and in the gates' files, made null, one fewer than none, a fraction or a bool, or,
    where it counts some of its record's cases, one more than they are, is refused, and refused as
    such: nothing else stops the script first, and no count is written that is not a whole number
    within its cases. ``checked()``'s copies, which refuse nothing and are tested apart, are left
    out to keep the sweep fast."""
    table = script()
    monkeypatch.setattr(table, "copy", SimpleNamespace(deepcopy=same))
    results, gates = made_up()
    found = [(results, path) for path in counts_in(results, (*COUNTS, "count"))]
    found += [(gates, path) for path in counts_in(gates, GATE_FILE_COUNTS)]
    assert len(found) > 3500
    passed: list[tuple[Any, ...]] = []
    for tree, path in found:
        node: Any = tree
        for key in path[:-1]:
            node = node[key]
        count = node[path[-1]]
        beyond = [] if path[-1] in ("cases", "left_out") else [node["cases"] + 1]
        for wrong in (None, -1, 0.5, count == 0, *beyond):  # the bool never equal to the count
            node[path[-1]] = wrong
            try:
                table.checked(results, gates, SIZES)
                passed.append((*path, wrong))
            except ValueError:
                pass
            finally:
                node[path[-1]] = count
    assert passed == []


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


def test_an_ensemble_short_of_a_member_is_refused():
    results, gates = made_up()
    del results["also"]["members"]["S1"]["Cl"]["test"]["all"][4]
    with pytest.raises(ValueError, match="an ensemble without its 5 members"):
        script().checked(results, gates, SIZES)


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
