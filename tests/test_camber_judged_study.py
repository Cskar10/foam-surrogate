"""S0-thin's committed predictions of the dataset's judged cases, ``studies/camber/judged.csv``:
what ``predict_judged.py`` writes from the committed fits, byte for byte (it refuses to predict
unless both models' validation predictions come out as recorded, to the bit, and both models are
read from the files the design was predicted from), so that the file is neither edited by hand nor
left behind by a change to what it is made from; and the script writes it once, whole, and never
over a file that is there."""

from __future__ import annotations

import importlib.util
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

STUDY = Path(__file__).resolve().parent.parent / "studies" / "camber"
#: Each file ``predict_design.models`` reads for each model, as ``predictions.json`` names them.
FILES: list[tuple[str, str]] = [
    (model, key) for model in ("S0", "S0-thin") for key in ("fit", "record", "validation", "gate")
]


def script() -> ModuleType:
    path = STUDY / "predict_judged.py"
    spec = importlib.util.spec_from_file_location("camber_predict_judged", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def models_extra() -> None:
    """The predictions need the ml extra: scikit-learn, and PyTorch, which fit.py imports."""
    pytest.importorskip("sklearn")
    pytest.importorskip("torch")


def test_the_committed_judged_predictions_are_what_predict_judged_writes():
    models_extra()
    assert script().written() == (STUDY / "judged.csv").read_bytes()


def test_no_judged_case_is_predicted_unless_the_validation_predictions_are_the_recorded_ones(
    monkeypatch: pytest.MonkeyPatch,
):
    models_extra()
    module = script()
    design = module.predict_design()
    predicted: list[int] = []
    real = design.predict

    def unlike(found: Sequence[Any], validation: list[dict[str, str]]) -> list[str]:
        return ["S0-thin validation-001 S0-thin_Cl: 0.5, not 0.6"]

    def counted(model: Any, rows: Sequence[Mapping[str, str]]) -> Any:
        predicted.append(len(rows))
        return real(model, rows)

    monkeypatch.setattr(design, "unlike_validation", unlike)
    monkeypatch.setattr(design, "predict", counted)
    with pytest.raises(SystemExit, match="validation predictions differ"):
        module.written()
    assert predicted == []


def test_a_model_read_from_other_files_than_the_design_s_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    models_extra()
    module = script()
    record = json.loads((STUDY / "predictions.json").read_text())
    record["models"]["S0"]["gate"]["sha256"] = "0" * 64
    other = tmp_path / "predictions.json"
    other.write_text(json.dumps(record))
    monkeypatch.setattr(module, "RECORD", other)
    with pytest.raises(SystemExit, match="S0: not read from the files"):
        module.written()


@pytest.fixture(scope="module")
def found() -> list[Any]:
    """Both models as ``written()`` builds them from the committed files."""
    models_extra()
    design = script().predict_design()
    train, _ = design.fit_thin().surrogates_fit().read()
    return design.models(train, design.Read.of(STUDY / "fits.json"))


@pytest.mark.parametrize(("model", "key"), FILES)
def test_each_file_of_each_model_is_held_to_the_design_s(
    found: list[Any], model: str, key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    module.checked(found)
    record = json.loads((STUDY / "predictions.json").read_text())
    record["models"][model][key]["sha256"] = "0" * 64
    other = tmp_path / "predictions.json"
    other.write_text(json.dumps(record))
    monkeypatch.setattr(module, "RECORD", other)
    with pytest.raises(SystemExit, match=re.escape(f"{model}: not read from the files")):
        module.checked(found)


def test_predict_judged_writes_its_file_once_and_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    there = tmp_path / "judged.csv"

    def made() -> bytes:
        return b"made\n"

    def never() -> bytes:
        raise AssertionError("the judged cases predicted although their file is there")

    monkeypatch.setattr(module, "OUTPUT", there)
    monkeypatch.setattr(module, "written", made)
    module.main()
    assert there.read_bytes() == b"made\n"
    monkeypatch.setattr(module, "written", never)
    with pytest.raises(SystemExit, match="there already"):
        module.main()
    assert there.read_bytes() == b"made\n"
    assert [path.name for path in tmp_path.iterdir()] == ["judged.csv"]


def test_a_file_made_while_the_cases_are_predicted_is_not_written_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()
    there = tmp_path / "judged.csv"

    def racing() -> bytes:
        there.write_bytes(b"theirs\n")
        return b"mine\n"

    monkeypatch.setattr(module, "OUTPUT", there)
    monkeypatch.setattr(module, "written", racing)
    with pytest.raises(SystemExit, match="there already"):
        module.main()
    assert there.read_bytes() == b"theirs\n"
    assert [path.name for path in tmp_path.iterdir()] == ["judged.csv"]


@pytest.mark.parametrize("step", ["fsync", "link"])
def test_a_publication_that_fails_leaves_nothing_behind(
    step: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    module = script()

    def made() -> bytes:
        return b"made\n"

    def failing(*args: object) -> None:
        raise OSError(f"{step} failed")

    monkeypatch.setattr(module, "OUTPUT", tmp_path / "judged.csv")
    monkeypatch.setattr(module, "written", made)
    monkeypatch.setattr(module.os, step, failing)
    with pytest.raises(OSError, match=f"{step} failed"):
        module.main()
    assert list(tmp_path.iterdir()) == []
