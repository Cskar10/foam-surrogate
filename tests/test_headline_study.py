"""``studies/surrogates/headline.py``: the headline figures of questions 1 to 4, drawn from the
committed files. The numbers on each case that figures 2 and 3 draw come through ``judge.py``'s
readers, and they summarise to the numbers of ``results.json``; CI runs these, as the script needs
matplotlib only to draw. Drawn again from the committed files, each figure is its committed PNG
byte for byte, in the draw that made it no two texts overlap and each lies inside the figure, and
figures 2 and 3 give the answer over the unflagged cases as results.json has it; these need
matplotlib (the plots group), which CI does not install."""

from __future__ import annotations

import copy
import importlib.util
import itertools
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple, cast

import numpy as np
import pytest
from numpy.typing import NDArray

Array = NDArray[np.float64]
STUDY = Path(__file__).resolve().parent.parent / "studies" / "surrogates"
ROOT = STUDY.parent.parent
RESULTS: dict[str, Any] = json.loads((STUDY / "results.json").read_text())
#: How far a summary may lie from results.json's, as a share of it: the same numbers summed on
#: another CPU can differ in their last bits (tests/test_results_json_study.py, ``REL``).
REL = 1e-12
SETS = ("test", "thick", "high-alpha", "230xx")


def script() -> ModuleType:
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))  # the script imports judge.py and table.py beside it
    spec = importlib.util.spec_from_file_location("surrogates_headline", STUDY / "headline.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def close(found: float | None, expected: float) -> bool:
    return found is not None and found == pytest.approx(expected, rel=REL, abs=0.0)


def same(estimate: Any, expected: dict[str, Any]) -> bool:
    """An estimate of ``foam_surrogate.judge`` with results.json's value and interval."""
    return all(close(getattr(estimate, end), expected[end]) for end in ("value", "low", "high"))


def test_question_2_s_errors_on_each_test_case_summarise_to_results_json_s():
    from foam_surrogate.judge import bootstrap, mean_abs_apart, mean_apart, sd_apart

    module = script()
    drawn = module.question2_cases(module.judge.Inputs(ROOT))
    assert [(c.surrogate, c.quantity) for c in drawn] == [
        ("S0", "Cl"),
        ("S0", "Cd"),
        ("S1", "Cl"),
        ("S1", "Cd"),
    ]
    for c in drawn:
        numbers = RESULTS["question2"][c.surrogate][c.quantity]["coarse"]["test"]
        assert len(c.e_s) == len(c.e_c) == len(c.flagged)
        assert c.left_out == numbers["all"]["left_out"]
        for population, kept in (("all", np.ones(len(c.e_s), bool)), ("unflagged", ~c.flagged)):
            found = numbers[population]
            e_s: Array = c.e_s[kept]
            e_c: Array = c.e_c[kept]
            assert len(e_s) == found["cases"], (c.surrogate, c.quantity, population)
            # The bias and the scatter of each, as judge.py worked them out.
            assert close(float(np.mean(e_s)), found["mean_surrogate"]["value"])
            assert close(float(np.mean(e_c)), found["mean_grid"]["value"])
            assert close(float(np.std(e_s, ddof=1)), found["sd_surrogate"])
            assert close(float(np.std(e_c, ddof=1)), found["sd_grid"])
            assert close(float(np.mean(np.abs(e_s))), found["mean_abs_surrogate"]["value"])
            assert close(float(np.mean(np.abs(e_c))), found["mean_abs_grid"]["value"])
            # Each case's two errors paired: the cases where the surrogate is closer, and the paired
            # differences with their bootstrap intervals, which resample the pairs in the cases'
            # order and so pin both.
            assert int(np.count_nonzero(np.abs(e_s) < np.abs(e_c))) == found["closer"]["count"]
            for key, statistic in (
                ("mean_abs_difference", mean_abs_apart),
                ("sd_difference", sd_apart),
                ("mean_difference", mean_apart),
            ):
                assert same(bootstrap(statistic, e_s, e_c), found[key]), (c.surrogate, key)


def test_question_3_s_score_and_error_on_each_case_summarise_to_results_json_s():
    from foam_surrogate.judge import CLASS_CASES, auroc, bootstrap_classes, median

    module = script()
    inputs = module.judge.Inputs(ROOT)
    drawn = module.question3_cases(inputs)
    expected = [(s, q, set_) for s in ("S0", "S1", "S2") for q in ("Cl", "Cd") for set_ in SETS]
    assert [(c.surrogate, c.quantity, c.set) for c in drawn] == expected
    gates = {
        **json.loads((STUDY / "gate.json").read_text()),
        **json.loads((STUDY / "gate-S2.json").read_text()),
    }
    for c in drawn:
        # The line at 1 of |E| over the tolerance parts the failing predictions from the others.
        assert np.array_equal(c.over > 1.0, c.fails)
        assert np.array_equal(c.gated, c.g > 1.0)
        # g at its scale: max(sigma / sigma_95, d / d_95), the thresholds the gates' files hold.
        m = inputs.populations[c.set]["all"]
        sigma = inputs.predictions(c.surrogate, "fine", 500)[f"{c.quantity}_sigma"][m]
        gate = gates[c.surrogate][c.quantity]["gate"]
        g: Array = np.maximum(sigma / gate["sigma_95"], inputs.distance[m] / gate["d_95"])
        assert np.allclose(c.g, g, rtol=REL, atol=0.0), (c.surrogate, c.quantity, c.set)
        everyone = np.ones(len(c.g), bool)
        for population, kept in (("all", everyone), ("unflagged", ~c.flagged)):
            found = RESULTS["question3"][c.surrogate][c.quantity][c.set][population]
            where = (c.surrogate, c.quantity, c.set, population)
            fails, gated, scores = c.fails[kept], c.gated[kept], c.g[kept]
            assert len(scores) == found["cases"], where
            assert int(np.count_nonzero(fails)) == found["failing"], where
            scored = found["gate"]
            for share, chosen in ((scored["catch"], fails), (scored["false_alarm"], ~fails)):
                if share is None:
                    assert not chosen.any(), where
                else:
                    assert share["cases"] == np.count_nonzero(chosen), where
                    assert share["count"] == np.count_nonzero(gated[chosen]), where
            if scored["auroc"] is None:
                assert min(np.count_nonzero(fails), np.count_nonzero(~fails)) < CLASS_CASES
            else:
                ranked = bootstrap_classes(auroc, scores[fails], scores[~fails])
                assert same(ranked, scored["auroc"]), where
            # |E| over the tolerance at its scale: times the tolerance (the prereg's, 0.01 in lift
            # and 2% of |phi1| in drag) and over U, its median is question 1's.
            taken = inputs.populations[c.set][population]
            fine = inputs.label(c.quantity, "fine")[taken]
            u = module.judge.error_bar(inputs.judged, c.quantity)[taken]
            tolerance = 0.01 if c.quantity == "Cl" else 0.02 * np.abs(fine)
            with_u = np.isfinite(u)
            ratio: Array = (c.over[kept] * tolerance / u)[with_u]
            asked = RESULTS["question1"][c.surrogate][c.quantity][c.set][population]
            assert close(float(median(ratio)), asked["ratio_median"]["value"]), where


class Drawn(NamedTuple):
    """A figure as ``main()`` wrote it: its file, the size of its PNG in pixels, and each text the
    draw that made the file drew, with its box in the PNG's pixels."""

    path: Path
    size: tuple[int, int]
    texts: list[tuple[str, Any]]


@pytest.fixture(scope="module")
def drawn(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Drawn]:
    """``main()`` run on the committed files, each figure written to a scratch folder, with the
    texts drawn by the draw that made each file. A figure is drawn more than once as it is saved
    (its layout first), so each draw of a figure starts its list afresh."""
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure
    from matplotlib.text import Text

    module = script()
    folder = tmp_path_factory.mktemp("figures")
    texts: list[tuple[str, Any]] = []
    found: dict[str, Drawn] = {}
    draw_figure = cast(Callable[..., Any], Figure.draw)
    draw_text = cast(Callable[..., Any], Text.draw)
    save = cast(Callable[..., Any], module.save)

    def figure_draw(fig: Any, renderer: Any) -> Any:
        texts.clear()
        return draw_figure(fig, renderer)

    def text_draw(text: Any, renderer: Any) -> Any:
        out = draw_text(text, renderer)
        if text.get_visible() and text.get_text().strip():
            texts.append((text.get_text(), text.get_window_extent(renderer)))
        return out

    def saved(fig: Any, path: Path) -> None:
        save(fig, path)
        data = path.read_bytes()
        size = (int.from_bytes(data[16:20]), int.from_bytes(data[20:24]))  # the PNG's IHDR
        found[path.stem] = Drawn(path, size, list(texts))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Figure, "draw", figure_draw)
        patch.setattr(Text, "draw", text_draw)
        patch.setattr(module, "save", saved)
        patch.setattr(module, "FIGURES", {k: folder / v.name for k, v in module.FIGURES.items()})
        module.main()
    return found


FIGURES = ("question1", "question2", "question3", "question4")


def test_each_figure_drawn_again_from_the_committed_files_is_its_committed_png(
    drawn: dict[str, Drawn],
):
    assert sorted(drawn) == sorted(FIGURES)
    for name in FIGURES:
        committed = STUDY / f"{name}.png"
        assert drawn[name].path.read_bytes() == committed.read_bytes(), name


def overlapping(texts: list[tuple[str, Any]]) -> list[tuple[str, str]]:
    """The pairs of texts whose boxes overlap (touching is not overlapping)."""
    return [
        (a, b)
        for (a, box_a), (b, box_b) in itertools.combinations(texts, 2)
        if box_a.x0 < box_b.x1
        and box_b.x0 < box_a.x1
        and box_a.y0 < box_b.y1
        and box_b.y0 < box_a.y1
    ]


def test_no_two_texts_of_a_figure_overlap_and_each_lies_inside_it(drawn: dict[str, Drawn]):
    for name in FIGURES:
        figure = drawn[name]
        width, height = figure.size
        assert len(figure.texts) > 20, name  # its ticks, labels, titles and legend at least
        assert overlapping(figure.texts) == [], name
        outside = [
            text
            for text, box in figure.texts
            if box.x0 < 0 or box.y0 < 0 or box.x1 > width or box.y1 > height
        ]
        assert outside == [], name


def unflagged_lines(figure: Drawn) -> list[str]:
    """The last lines of a figure's texts that give an answer over the unflagged cases, sorted."""
    last = [text.splitlines()[-1] for text, _ in figure.texts]
    return sorted(line for line in last if line.startswith("unflagged ("))


def test_figures_2_and_3_give_the_answer_over_the_unflagged_cases_beside_the_headline(
    drawn: dict[str, Drawn],
):
    """The prereg gives the answer over the unflagged cases beside the headline ("Which cases
    enter each number"): under each of figure 2's panels with the hypothesis, and in each of
    figure 3's titles, each with the count of the cases it is over, from results.json."""
    module = script()
    below: list[str] = []
    for surrogate in module.SCALAR:
        for quantity in module.QUANTITIES:
            two = RESULTS["question2"][surrogate][quantity]["coarse"]["test"]["unflagged"]
            below.append(
                f"unflagged ({two['cases']}): {two['answer'] or 'none'};"
                f" hypothesis {two['hypothesis'] or 'none'}"
            )
    assert unflagged_lines(drawn["question2"]) == sorted(below)
    titled: list[str] = []
    for surrogate in module.SURROGATES:
        for quantity in module.QUANTITIES:
            for set_ in SETS:
                three = RESULTS["question3"][surrogate][quantity][set_]["unflagged"]
                why = "no answer, " + "; ".join(module.table.none_because(three))
                titled.append(f"unflagged ({three['cases']}): {three['answer'] or why}")
    assert unflagged_lines(drawn["question3"]) == sorted(titled)


KNOWS, NOT_SHOWN = "knows when it is wrong", "not shown to rank its failures"
#: Figure 2's panels' unflagged records, each made its own, and the line each panel must give.
OWN_2: dict[tuple[str, str], tuple[dict[str, Any], str]] = {
    ("S0", "Cl"): (
        {"cases": 91, "answer": "beats the coarse CFD", "hypothesis": "supported"},
        "unflagged (91): beats the coarse CFD; hypothesis supported",
    ),
    ("S0", "Cd"): (
        {"cases": 92, "answer": "worse than the coarse CFD", "hypothesis": None},
        "unflagged (92): worse than the coarse CFD; hypothesis none",
    ),
    ("S1", "Cl"): (
        {"cases": 93, "answer": None, "hypothesis": "supported"},
        "unflagged (93): none; hypothesis supported",
    ),
    ("S1", "Cd"): (
        {"cases": 94, "answer": "beats the coarse CFD", "hypothesis": None},
        "unflagged (94): beats the coarse CFD; hypothesis none",
    ),
}


def alone(results: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    """``results`` with nothing in it but what stands under ``path``, so that a read of any other
    record fails."""
    node: Any = results
    for key in path:
        node = node[key]
    for key in reversed(path):
        node = {key: node}
    return node


def test_each_panel_of_figures_2_and_3_reads_its_lines_from_its_own_records():
    """Each panel's last line is read from its unflagged record, and every other line from its
    headline record: on the committed results with each panel's unflagged record cut to what that
    line reads (its count, its answer and hypothesis, or why it has none), the count and the
    answer (and the hypothesis) not the headline's, or, on half of figure 3's panels, no answer
    and a reason for none the headline's record does not give. Any other read of the unflagged
    record fails, the lines are the same from the panel's own records alone, and all but the
    last are those the committed results give. So a line read from another surrogate's,
    quantity's, set's or grid's record, or from the unflagged record in place of the headline's
    or the other way round, is seen. Needs no matplotlib, so CI runs it."""
    from foam_surrogate.judge import CLASS_CASES

    module = script()
    results = copy.deepcopy(RESULTS)
    for (surrogate, quantity), (own, _) in OWN_2.items():
        results["question2"][surrogate][quantity]["coarse"]["test"]["unflagged"] = dict(own)
    for (surrogate, quantity), (_, line) in OWN_2.items():
        path = ("question2", surrogate, quantity, "coarse", "test")
        lines = module.errors_lines(results, surrogate, quantity)
        assert module.errors_lines(alone(results, path), surrogate, quantity) == lines
        assert lines == [*module.errors_lines(RESULTS, surrogate, quantity)[:-1], line]
    expected: dict[tuple[str, str, str], str] = {}
    panels = itertools.product(module.SURROGATES, module.QUANTITIES, SETS)
    for k, (surrogate, quantity, set_) in enumerate(panels):
        record = results["question3"][surrogate][quantity][set_]
        if k % 2:
            answer = KNOWS if record["all"]["answer"] != KNOWS else NOT_SHOWN
            record["unflagged"] = {"cases": 41 + k, "answer": answer}
            expected[(surrogate, quantity, set_)] = f"unflagged ({41 + k}): {answer}"
            continue
        # No answer, for too few failing where the headline's record has enough, and for too
        # few passing where it has too few failing; a gate with nothing in it, so that the
        # reason is not its want of one and no line reads the unflagged gate's rates.
        few = record["all"]["failing"] < CLASS_CASES
        failing, others = (41 + k - 2, 2) if few else (2, 41 + k - 2)
        record["unflagged"] = {
            "cases": 41 + k,
            "answer": None,
            "failing": failing,
            "others": others,
            "gate": {},
        }
        why = f"fewer than {CLASS_CASES} {'not failing' if few else 'failing'}"
        expected[(surrogate, quantity, set_)] = f"unflagged ({41 + k}): no answer, {why}"
    assert len(expected) == 24
    for (surrogate, quantity, set_), line in expected.items():
        path = ("question3", surrogate, quantity, set_)
        lines = module.scored_title(results, surrogate, quantity, set_)
        assert module.scored_title(alone(results, path), surrogate, quantity, set_) == lines
        assert lines == [*module.scored_title(RESULTS, surrogate, quantity, set_)[:-1], line]


def test_a_panel_of_figures_2_and_3_written_out_in_full():
    """Every line of one panel of each figure, as results.md gives its numbers: S0's lift in
    figure 2 (its two means and its two SDs differ in their third figure) and S2's drag on the
    test set in figure 3 (its catches and its false alarms differ), so that a line that reads
    another number of its own record than its words say is seen. Needs no matplotlib."""
    module = script()
    assert module.errors_lines(RESULTS, "S0", "Cl") == [
        "147 test cases (3 without φ_ext left out)",
        "e_S: mean -0.00272, SD 0.00237",
        "e_C: mean -0.00271, SD 0.00236",
        "the surrogate closer on 76 of 147",
        "mean |e_S| − mean |e_C|: 1.05e-05 (-1.06e-05 to 3.29e-05)",
        "answer: no difference shown",
        "SD of e_S − SD of e_C: 9.74e-06 (-1.63e-05 to 3.83e-05)",
        "mean e_S − mean e_C: -9.08e-06 (-3.04e-05 to 1.29e-05)",
        "hypothesis: not supported",
        "unflagged (100): no difference shown; hypothesis not supported",
    ]
    assert module.scored_title(RESULTS, "S2", "Cd", "test") == [
        "99 of 150 fail",
        "caught 26 of 99; false alarms 5 of 51",
        "AUROC of g 0.634 (0.543 to 0.725)",
        KNOWS,
        f"unflagged (100): {NOT_SHOWN}",
    ]


def test_the_overlap_check_sees_boxes_that_share_an_area_and_not_those_that_touch():
    pytest.importorskip("matplotlib")
    from matplotlib.transforms import Bbox

    def box(x0: float, y0: float, x1: float, y1: float) -> Any:
        return Bbox.from_extents(x0, y0, x1, y1)

    assert overlapping([("a", box(0, 0, 10, 10)), ("b", box(9, 9, 20, 20))]) == [("a", "b")]
    assert overlapping([("a", box(0, 0, 10, 10)), ("b", box(10, 0, 20, 10))]) == []
    assert overlapping([("a", box(0, 0, 10, 10)), ("b", box(0, 10, 10, 20))]) == []
    assert overlapping([("a", box(0, 0, 10, 10)), ("b", box(2, 2, 3, 3))]) == [("a", "b")]
    assert overlapping([("a", box(0, 0, 10, 10)), ("b", box(5, -5, 6, 15))]) == [("a", "b")]
    assert overlapping([("a", box(0, 0, 10, 10)), ("b", box(11, 0, 12, 10))]) == []
