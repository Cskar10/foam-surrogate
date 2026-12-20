"""The camber study's committed results: ``studies/camber/results.json``, ``results.md`` and the
block of its README between the ``results.md`` markers are what ``answer.py`` writes from the
committed files (the run's manifest and summary, the design, both models' predictions, their record
and the gates), so that none is edited by hand or left behind by a change to what it is written
from. A float of ``results.json`` may lie from the committed one by ``REL`` of it, as in
``test_results_json_study``; a key given twice in it is refused, which ``json.loads`` would read
as the last alone."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

from test_results_json_study import differences

STUDY = Path(__file__).resolve().parent.parent / "studies" / "camber"


def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A JSON object's members, a key given twice refused (``json.loads`` keeps the last)."""
    keys = [key for key, _ in pairs]
    twice = sorted({key for key in keys if keys.count(key) > 1})
    assert twice == [], f"keys given twice: {twice}"
    return dict(pairs)


def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("camber_answer", STUDY / "answer.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_results_are_what_answer_py_writes_from_the_committed_files():
    answer = script()
    results, text = answer.evaluate(STUDY.parent.parent)
    assert results is not None  # the run's manifest is committed
    # As main() writes it: through JSON, so a tuple is a list, with no NaN.
    written = json.loads(json.dumps(results, allow_nan=False))
    committed = json.loads((STUDY / "results.json").read_text(), object_pairs_hook=unique)
    assert differences(written, committed) == []
    assert (STUDY / "results.md").read_text() == text
    readme = (STUDY / "README.md").read_text()
    assert answer.with_block(readme, "results.md", answer.readme_block(text)) == readme
