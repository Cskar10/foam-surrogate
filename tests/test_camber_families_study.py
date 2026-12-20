"""The top README's figure of both models across the judged sets and the camber lines,
``studies/camber/families.png``: drawn again from the committed files by ``families.py`` it is the
committed PNG, byte for byte; in the draw that made it no two texts overlap, each lies inside the
figure and no point lies under a text; it draws every case of both models, in each panel; and it
marks the judged sets alone as seen before the camber study's rule, saying what the mark means."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from test_headline_study import overlapping

STUDY = Path(__file__).resolve().parent.parent / "studies" / "camber"


def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("camber_families", STUDY / "families.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Drawn(NamedTuple):
    """The figure as ``main()`` wrote it: its file, the size of its PNG in pixels, each text the
    draw that made the file drew, with its box, and each point, its centre and its marker's radius,
    all in the PNG's pixels."""

    path: Path
    size: tuple[int, int]
    texts: list[tuple[str, Any]]
    points: list[tuple[float, float, float]]


@pytest.fixture(scope="module")
def drawn(tmp_path_factory: pytest.TempPathFactory) -> Drawn:
    """``main()`` run on the committed files, the figure written to a scratch folder, with the
    texts drawn by the draw that made the file (a figure is drawn more than once as it is saved,
    its layout first, so each draw starts the list afresh) and the points of that figure."""
    pytest.importorskip("matplotlib")
    from matplotlib.collections import PathCollection
    from matplotlib.figure import Figure
    from matplotlib.text import Text

    module = script()
    path = tmp_path_factory.mktemp("families") / "families.png"
    texts: list[tuple[str, Any]] = []
    figures: list[Any] = []
    draw_figure = cast(Callable[..., Any], Figure.draw)
    draw_text = cast(Callable[..., Any], Text.draw)

    def figure_draw(fig: Any, renderer: Any) -> Any:
        texts.clear()
        figures.append(fig)
        return draw_figure(fig, renderer)

    def text_draw(text: Any, renderer: Any) -> Any:
        out = draw_text(text, renderer)
        if text.get_visible() and text.get_text().strip():
            texts.append((text.get_text(), text.get_window_extent(renderer)))
        return out

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Figure, "draw", figure_draw)
        patch.setattr(Text, "draw", text_draw)
        patch.setattr(module, "FIGURE", path)
        module.main()
    data = path.read_bytes()
    size = (int.from_bytes(data[16:20]), int.from_bytes(data[20:24]))  # the PNG's IHDR
    fig = figures[-1]
    points: list[tuple[float, float, float]] = []
    for ax in fig.axes:
        for found in ax.collections:
            if isinstance(found, PathCollection):
                where = found.get_offset_transform().transform(found.get_offsets())
                sizes: NDArray[np.float64] = np.asarray(found.get_sizes(), dtype=float)
                radius = np.broadcast_to(np.sqrt(sizes) / 2 * fig.dpi / 72, len(where))
                for (x, y), r in zip(where, radius, strict=True):
                    points.append((float(x), float(y), float(r)))
    return Drawn(path, size, list(texts), points)


def test_the_figure_drawn_again_from_the_committed_files_is_the_committed_png(drawn: Drawn):
    assert drawn.path.read_bytes() == (STUDY / "families.png").read_bytes()


def test_no_two_texts_of_the_figure_overlap_and_each_lies_inside_it(drawn: Drawn):
    width, height = drawn.size
    assert len(drawn.texts) > 20  # its ticks, labels, counts, headings, legend and footnote
    assert overlapping(drawn.texts) == []
    outside = [
        text
        for text, box in drawn.texts
        if box.x0 < 0 or box.y0 < 0 or box.x1 > width or box.y1 > height
    ]
    assert outside == []


def test_no_point_of_the_figure_lies_under_a_text(drawn: Drawn):
    under = [
        (text, round(x), round(y))
        for x, y, r in drawn.points
        for text, box in drawn.texts
        if box.x0 - r < x < box.x1 + r and box.y0 - r < y < box.y1 + r
    ]
    assert under == []


def test_the_figure_draws_every_case_of_both_models_in_each_panel(drawn: Drawn):
    module = script()
    cases = sum(group.fine["Cl"].size for group in [*module.judged_groups(), *module.line_groups()])
    assert len(drawn.points) == len(module.PANELS) * len(module.MODELS) * cases


def test_the_judged_sets_alone_are_marked_as_seen_before_the_rule(drawn: Drawn):
    """The camber study's rule: S0-thin's numbers on a set the probe had judged are marked as seen
    before the rule. Each set's and line's label is drawn, each judged set's with the mark and no
    line's, and the footnote says what the mark means."""
    module = script()
    texts = [" ".join(text.split()) for text, _ in drawn.texts]
    groups = [*module.judged_groups(), *module.line_groups()]
    assert [group.label for group in groups if " ".join(group.label.split()) not in texts] == []
    assert {group.key for group in groups if "†" in group.label} == set(module.SETS)
    assert any("† Seen before the camber study's rule" in text for text in texts)
