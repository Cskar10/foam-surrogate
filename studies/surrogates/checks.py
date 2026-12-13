"""The checks ``table.py`` makes of the results (``results.json``, as ``judge.py`` writes it) and
of the gates' files (``gate.json`` and ``gate-S2.json``) before it writes anything from them
(``checked()``), each refusal saying where and what (``refused``): every count a whole number of
cases (``check_counts``, over the parts of the results it checks, ``CHECKED``); and in each of
questions 1 to 3 and in what is reported beside them, each number over its set's cases and its
row's, each count within the cases it counts, each interval with its value, each answer the one
its number or interval gives and none where the prereg asks for none, a gate exactly where the
gates' files have one, an AUROC with its interval exactly where enough predictions fail and pass,
S2 alone with its OODGuard, and each ensemble with its five members.

``table.py`` imports them from here, and this file imports ``layout.py`` and no other script of the
study.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from typing import cast

from layout import (
    ASKED,
    ENSEMBLES,
    FIELDS,
    GRIDS,
    POPULATIONS,
    QUANTITIES,
    SCALAR,
    SETS,
    SURROGATES,
    TRAINED_AGAIN,
    Json,
    Sizes,
)

from foam_surrogate.judge import CLASS_CASES, PERCENTILE_CASES, Estimate, averaged_out, compared
from foam_surrogate.scalar import MEMBERS

#: What each gate counts of the validation cases (``gate.json``, ``gate-S2.json``).
GATE_COUNTS = ("failing", "flagged", "flagged_by_sigma", "flagged_by_d")
#: Question 3's answers, from the interval of the AUROC of g (prereg.md, "Question 3").
KNOWS = "knows when it is wrong"
NOT_SHOWN = "not shown to rank its failures"


def refused(where: str, what: str, source: str = "results.json") -> ValueError:
    return ValueError(f"{source}: {where}: {what}")


def counts(found: object) -> bool:
    """Whether ``found`` is a whole number of cases: an int (not a bool), none or more."""
    return isinstance(found, int) and not isinstance(found, bool) and found >= 0


#: Every key a count stands under, where ``checked()`` checks the results (``CHECKED``) and in the
#: gates' files: the cases a number takes and leaves out, the failing predictions and the others,
#: a share's count and the gates'.
COUNTED = frozenset({"cases", "left_out", "failing", "others", "count", *GATE_COUNTS})
#: The parts of ``results.json`` that ``checked()`` checks: questions 1 to 3 and what is reported
#: beside them. Question 4's records are not among them: a re-run's flag there is a bool.
CHECKED = ("question1", "question2", "question3", "also")


def check_counts(tree: object, where: str, source: str) -> None:
    """``tree``, refused unless every value under a key of ``COUNTED`` in it is a whole number of
    cases (``counts``): checked once, as the files come in, so that every later check compares
    whole numbers."""
    if isinstance(tree, dict):
        for key, found in cast(dict[str, object], tree).items():
            at = f"{where}/{key}" if where else key
            if key in COUNTED and not counts(found):
                raise refused(at, "a count that is not a whole number of cases", source)
            check_counts(found, at, source)
    elif isinstance(tree, list):
        for k, found in enumerate(cast(list[object], tree)):
            check_counts(found, f"{where}/{k}", source)


def bounded(found: Json, keys: Sequence[str], where: str, source: str = "results.json") -> None:
    """Refused unless what ``found`` counts under each of ``keys`` is within its cases."""
    for key in keys:
        if found[key] > found["cases"]:
            raise refused(where, "a count outside the cases it counts", source)


def held(found: Json, where: str) -> None:
    """Refused unless a count ``found`` gives is one within the cases it counts, and an interval
    it gives comes with its value."""
    bounded(found, ["count"] if "count" in found else [], where)
    if found.get("value") is None and (found.get("low"), found.get("high")) != (None, None):
        raise refused(where, "an interval without its value")


def over(found: Json, cases: int, left_out: int, where: str) -> None:
    """Refused unless ``found`` is over ``cases`` with ``left_out`` left out and holds together
    (``held``)."""
    if (found["cases"], found["left_out"]) != (cases, left_out):
        raise refused(where, "a number over other cases than its row's")
    held(found, where)


def whole(found: Json, size: int, where: str) -> None:
    """Refused unless the cases ``found`` takes and those it leaves out are its set's, and it
    holds together (``held``)."""
    if found["cases"] + found["left_out"] != size:
        raise refused(where, "a number over more or fewer cases than its set has")
    held(found, where)


def check_question1(results: Json, sizes: Sizes) -> None:
    """Question 1 on every judged set, refused unless each number is over its set's cases (those
    with a U where it needs one) and each answer follows from the median of |E|/U."""
    for (surrogate, _), (quantity, _), set_, population in product(
        SURROGATES, QUANTITIES, SETS, POPULATIONS
    ):
        where = f"question1/{surrogate}/{quantity}/{set_}/{population}"
        found = results["question1"][surrogate][quantity][set_][population]
        size = found["cases"]
        if size != sizes[(set_, population)]:
            raise refused(where, "a number over more or fewer cases than its set has")
        within, closer = found["within_error_bar"], found["closer_than_fine"]
        over(found["within_tolerance"], size, 0, where)
        for share_ in (within, closer):
            whole(share_, size, where)
        for key in ("ratio_median", "ratio_high", "u_median"):
            over(found[key], within["cases"], within["left_out"], where)
        median = found["ratio_median"]["value"]
        if found["answer"] != (
            None if median is None else "bigger" if median > 1.0 else "not bigger"
        ):
            raise refused(where, "an answer that does not follow from the median of |E|/U")
        high_is = "95th percentile" if within["cases"] >= PERCENTILE_CASES else "maximum"
        if found["ratio_high_is"] != high_is:
            wrong = f"a {found['ratio_high_is']} of |E|/U over {within['cases']} cases"
            raise refused(where, f"{wrong}, not its {high_is}")


def check_question2(results: Json, sizes: Sizes) -> None:
    """Question 2, refused unless each number is over its set's cases with a φ_ext, and an answer
    and a hypothesis are given where the prereg asks for them (the coarse grid's test set), and
    each follows from the intervals beside it, and none elsewhere."""
    for (surrogate, _), (quantity, _), (grid, _), set_, population in product(
        TRAINED_AGAIN, QUANTITIES, GRIDS, SETS, POPULATIONS
    ):
        where = f"question2/{surrogate}/{quantity}/{grid}/{set_}/{population}"
        found = results["question2"][surrogate][quantity][grid][set_][population]
        size, left_out = found["cases"], found["left_out"]
        whole(found, sizes[(set_, population)], where)
        for key in (
            "closer",
            "mean_surrogate",
            "mean_grid",
            "mean_abs_surrogate",
            "mean_abs_grid",
            "mean_abs_difference",
            "sd_difference",
            "mean_difference",
        ):
            over(found[key], size, left_out, where)
        asked = (grid, set_) == ASKED
        if not asked and (found["answer"] is not None or found["hypothesis"] is not None):
            raise refused(where, "an answer where the prereg asks for none")
        if asked:
            spread, shift = Estimate(**found["sd_difference"]), Estimate(**found["mean_difference"])
            if found["answer"] != compared(Estimate(**found["mean_abs_difference"])):
                raise refused(where, "an answer that does not follow from the interval beside it")
            if found["hypothesis"] != averaged_out(spread, shift):
                raise refused(
                    where, "a hypothesis that does not follow from the intervals beside it"
                )


def gate_file(surrogate: str) -> str:
    return "gate-S2.json" if surrogate == "S2" else "gate.json"


def check_gates(gates: Json, sizes: Sizes) -> None:
    """The gates' records (``gate.json``, ``gate-S2.json``), refused unless S2's OODGuard and each
    gate count over the validation set's cases, and each count of theirs is within them."""
    wrong = "counts over more or fewer cases than the validation set has"
    ood = gates["S2"]["OODGuard"]
    for population in POPULATIONS:
        where = f"S2/OODGuard/{population}"
        if ood[population]["cases"] != sizes[("validation", population)]:
            raise refused(where, wrong, gate_file("S2"))
        bounded(ood[population], ["flagged"], where, gate_file("S2"))
    for (surrogate, _), (quantity, _), population in product(SURROGATES, QUANTITIES, POPULATIONS):
        found, where = (
            gates[surrogate][quantity][population],
            f"{surrogate}/{quantity}/{population}",
        )
        if found["cases"] != sizes[("validation", population)]:
            raise refused(where, wrong, gate_file(surrogate))
        bounded(found, GATE_COUNTS, where, gate_file(surrogate))


def none_because(found: Json) -> list[str]:
    """Why a set has no answer to question 3, if it has none (prereg.md, "Question 3")."""
    reasons = ["no gate"] if found["gate"] is None else []
    if found["failing"] < CLASS_CASES:
        reasons.append(f"fewer than {CLASS_CASES} failing")
    if found["others"] < CLASS_CASES:
        reasons.append(f"fewer than {CLASS_CASES} not failing")
    return reasons


def check_rates(found: Json | None, failing: int, others: int, where: str) -> None:
    """A signal's catch and false-alarm rates, each refused unless over the failing predictions
    or the others (and none where there are none), and its AUROC, refused unless over every
    case."""
    if found is None:
        return
    for key, cases, called in (("catch", failing, "catch"), ("false_alarm", others, "false-alarm")):
        share_ = found[key]
        if (share_ is None) != (cases == 0):
            raise refused(where, f"a {called} rate that does not fit its counts")
        if share_ is not None:
            over(share_, cases, 0, where)
    if found["auroc"] is not None:
        over(found["auroc"], failing + others, 0, where)


def ranked(auroc: Json | None) -> bool:
    """Whether an AUROC has its value and both ends of its interval, as ``judge.py`` gives one
    exactly where at least 5 predictions fail and 5 pass."""
    return auroc is not None and None not in (auroc["value"], auroc["low"], auroc["high"])


def check_question3(results: Json, gates: Json, sizes: Sizes) -> None:
    """Question 3 on every judged set, refused unless its failing predictions and the others are
    its set's cases, its gate is the gates' files', S2 alone has its OODGuard, an AUROC with its
    interval is given exactly where at least 5 predictions fail and 5 pass, the answer is the one
    the interval of g's AUROC gives, and each rate is over the predictions it counts."""
    for (surrogate, _), (quantity, _), set_, population in product(
        SURROGATES, QUANTITIES, SETS, POPULATIONS
    ):
        where = f"question3/{surrogate}/{quantity}/{set_}/{population}"
        found = results["question3"][surrogate][quantity][set_][population]
        size, failing = found["cases"], found["failing"]
        if size != sizes[(set_, population)] or failing + found["others"] != size:
            raise refused(where, "failing and other predictions that are not its set's cases")
        gate = found["gate"]
        if (gate is None) != (gates[surrogate][quantity]["gate"] is None):
            raise refused(where, "a gate where the gates' file has none, or none where it has one")
        s2 = surrogate == "S2"
        if ("OODGuard" in found["extra"]) != s2 or (found["extra"].get("OODGuard") is None) == s2:
            raise refused(where, "S2 without its OODGuard, or another surrogate with one")
        ood = found["extra"].get("OODGuard")
        aurocs = [found["sigma"], found["distance"]]
        aurocs += [signal["auroc"] for signal in (gate, ood) if signal is not None]
        enough = failing >= CLASS_CASES and found["others"] >= CLASS_CASES
        if any(not ranked(auroc) if enough else auroc is not None for auroc in aurocs):
            raise refused(
                where, "an AUROC where too few predictions fail or pass, or none or no interval"
            )
        reasons = none_because(found)
        expected = None
        if not reasons:
            expected = KNOWS if gate["auroc"]["low"] > 0.5 else NOT_SHOWN
        if found["answer"] != expected:
            raise refused(where, "an answer that does not follow from the interval of g's AUROC")
        for key in ("sigma", "distance"):
            if found[key] is not None:
                over(found[key], size, 0, where)
        check_rates(gate, failing, found["others"], where)
        check_rates(ood, failing, found["others"], where)


def check_also(results: Json, sizes: Sizes) -> None:
    """What is reported beside the answers, refused unless each number is over its set's cases
    and each ensemble has its five members, each over the same cases."""
    also = results["also"]
    for (surrogate, _), (quantity, _), set_ in product(SURROGATES, QUANTITIES, SETS):
        for key in ("spearman", "coverage"):
            found = also[key][surrogate][quantity][set_]
            for p in POPULATIONS:
                whole(found[p], sizes[(set_, p)], f"also/{key}/{surrogate}/{quantity}/{set_}/{p}")
    for (surrogate, _), (quantity, _), set_, population in product(
        ENSEMBLES, QUANTITIES, SETS, POPULATIONS
    ):
        where = f"also/members/{surrogate}/{quantity}/{set_}/{population}"
        members = also["members"][surrogate][quantity][set_][population]
        if len(members) != MEMBERS:
            raise refused(where, f"an ensemble without its {MEMBERS} members")
        cases, left_out = members[0]["cases"], members[0]["left_out"]
        whole(members[0], sizes[(set_, population)], where)
        for member in members:
            over(member, cases, left_out, where)
    for (surrogate, _), (quantity, _) in product(SCALAR, QUANTITIES):
        curve = also["learning_curve"][surrogate][quantity]
        for prefix in sorted(curve, key=int):
            for p in POPULATIONS:
                where = f"also/learning_curve/{surrogate}/{quantity}/{prefix}/{p}"
                whole(curve[prefix][p], sizes[("test", p)], where)
    for (surrogate, _), set_, population in product(SCALAR, SETS, POPULATIONS):
        found = also["moment"][surrogate][set_][population]
        for key in ("error", "ratio"):
            where = f"also/moment/{surrogate}/{set_}/{population}/{key}"
            whole(found[key], sizes[(set_, population)], where)
    for (key, _), p in product(FIELDS, POPULATIONS):
        whole(also["fields"][key][p], sizes[("test", p)], f"also/fields/{key}/{p}")
