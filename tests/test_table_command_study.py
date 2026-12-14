"""``studies/surrogates/table.py`` run as the one command that writes the top README's tables and
``results.md``, as the study README runs it: on a copy of what it reads (``table.py``, the modules
it imports beside it, and its files), whose tables are blanked and whose ``results.md`` is absent,
from a folder of its own, with nothing on ``PYTHONPATH``, so that those modules must be found
beside it as a plain run finds them, and not through the tests' ``sys.path``. And the imports that
keep it one command: ``layout.py`` imports no script of the study, ``readme_tables.py`` imports
``layout.py`` and takes ``table.py`` for the type checker alone, by names ``table.py`` has, and
``checks.py`` imports ``layout.py`` and no other script of the study."""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from test_results_md_study import script

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / "studies" / "surrogates"
#: ``table.py`` and the modules it imports beside it: a new one is added here on purpose.
SCRIPTS = ("table.py", "layout.py", "readme_tables.py", "checks.py")
#: What the command reads besides ``SCRIPTS``, each where it lies in the repository.
READ = (
    "README.md",
    "studies/dataset/manifest.csv",
    "studies/surrogates/results.json",
    "studies/surrogates/gate.json",
    "studies/surrogates/gate-S2.json",
)
START = re.compile(r"<!-- question \d, written by studies/surrogates/table\.py -->")
END = re.compile(r"<!-- end of question \d, written by studies/surrogates/table\.py -->")


def blanked(readme: str) -> str:
    """``readme`` with every line between a table's two marker lines taken out."""
    out: list[str] = []
    inside = False
    for line in readme.split("\n"):
        inside = inside and not END.fullmatch(line)
        if not inside:
            out.append(line)
        inside = inside or bool(START.fullmatch(line))
    return "\n".join(out)


def copied(tmp_path: Path) -> Path:
    """A copy of what the command reads, and of ``SCRIPTS``, in ``tmp_path``: its README's tables
    blanked, and no ``results.md``."""
    copy = tmp_path / "repository"
    for name in READ:
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, copy / name)
    for name in SCRIPTS:
        shutil.copyfile(STUDY / name, copy / "studies" / "surrogates" / name)
    readme = copy / "README.md"
    readme.write_text(blanked(readme.read_text()))
    return copy


def ran(copy: Path, tmp_path: Path) -> None:
    """The copy's ``table.py`` run as a command, from a folder of its own and with nothing on
    ``PYTHONPATH``; refused unless it exits cleanly."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    # PYTHONPATH could lend the command the tests' own paths; PYTHONHOME is a shell's own Python's.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    command = [sys.executable, "-B", str(copy / "studies" / "surrogates" / "table.py")]
    run = subprocess.run(
        command, cwd=elsewhere, env=env, capture_output=True, text=True, timeout=300, check=False
    )
    assert run.returncode == 0, run.stderr


def test_the_command_writes_the_committed_tables_and_results_md_from_a_copy(tmp_path: Path):
    copy = copied(tmp_path)
    readme, report = copy / "README.md", copy / "studies" / "surrogates" / "results.md"
    assert len(START.findall(readme.read_text())) == 4
    assert readme.read_bytes() != (ROOT / "README.md").read_bytes()  # the tables are gone
    assert not report.exists()
    ran(copy, tmp_path)
    assert readme.read_bytes() == (ROOT / "README.md").read_bytes()
    assert report.read_bytes() == (STUDY / "results.md").read_bytes()


#: The study's folder as a package, from the repository's root.
FOLDER = "studies.surrogates"


def absolute(node: ast.ImportFrom) -> str:
    """The module a ``from`` import names; a relative one as a study script makes it, level 1 the
    study's folder and 2 its parent."""
    base = FOLDER.split(".")[: max(0, 3 - node.level)] if node.level else []
    return ".".join([*base, *([node.module] if node.module else [])])


def loaded(module: str, names: list[str], scripts: set[str]) -> set[str]:
    """The study's scripts an import of ``names`` from ``module``, or of ``module`` itself, loads:
    one named alone (``import layout``), one through the study's folder
    (``studies.surrogates.layout``), or one the folder's import names (``from studies.surrogates
    import layout``)."""
    if module.partition(".")[0] in scripts:
        return {module.partition(".")[0]}
    if module == FOLDER:
        return {name for name in names if name in scripts}
    if module.startswith(f"{FOLDER}."):
        return {module.removeprefix(f"{FOLDER}.").partition(".")[0]} & scripts
    return set()


def study_imports(tree: ast.Module) -> tuple[set[str], set[str]]:
    """The study's scripts a module imports when it runs, and those it imports in a top-level
    ``if TYPE_CHECKING:`` block, which runs for the type checker alone (its ``else`` runs): named
    alone, through the study's folder from the repository's root, or relative to the folder (an
    import in a study script, ``from . import layout``). Only ``import`` statements are read (not
    ``importlib`` or ``__import__``), and only that spelling of the guard: ``typing.TYPE_CHECKING``,
    or the guard inside a ``try``, counts as running."""
    scripts = {path.stem for path in STUDY.glob("*.py")}
    typed = {
        id(node)
        for top in tree.body
        if isinstance(top, ast.If) and ast.unparse(top.test) == "TYPE_CHECKING"
        for statement in top.body
        for node in ast.walk(statement)
    }
    runs: set[str] = set()
    types: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found = {name for alias in node.names for name in loaded(alias.name, [], scripts)}
        elif isinstance(node, ast.ImportFrom):
            found = loaded(absolute(node), [alias.name for alias in node.names], scripts)
        else:
            continue
        (types if id(node) in typed else runs).update(found)
    return runs, types


def test_layout_imports_no_script_and_readme_tables_takes_table_for_the_type_checker_alone():
    assert study_imports(ast.parse((STUDY / "layout.py").read_text())) == (set(), set())
    readme = ast.parse((STUDY / "readme_tables.py").read_text())
    assert study_imports(readme) == ({"layout"}, {"table"})
    names = [
        alias.name
        for node in ast.walk(readme)
        if isinstance(node, ast.ImportFrom) and absolute(node) in ("table", f"{FOLDER}.table")
        for alias in node.names
    ]
    table = script()
    assert names and all(hasattr(table, name) for name in names)


def test_checks_imports_layout_and_no_other_script_of_the_study():
    assert study_imports(ast.parse((STUDY / "checks.py").read_text())) == ({"layout"}, set())


GUARD = "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n"
#: Each import, and the study scripts it loads when it runs and for the type checker alone.
IMPORTS: list[tuple[str, tuple[set[str], set[str]]]] = [
    ("import headline", ({"headline"}, set())),
    ("import os, headline", ({"headline"}, set())),
    ("def f():\n    from headline import x", ({"headline"}, set())),
    ("import studies.surrogates.headline", ({"headline"}, set())),
    ("from studies.surrogates import headline, layout", ({"headline", "layout"}, set())),
    ("def f():\n    from studies.surrogates.headline import x", ({"headline"}, set())),
    ("from . import headline", ({"headline"}, set())),
    ("from .headline import x", ({"headline"}, set())),
    ("from ..surrogates import headline", ({"headline"}, set())),
    (GUARD + "    import headline", (set(), {"headline"})),
    (GUARD + "    from studies.surrogates import headline", (set(), {"headline"})),
    (GUARD + "    from . import headline", (set(), {"headline"})),
    # Only the guard's own body is for the type checker: its else, another test, a guard that is
    # not at the top level and one spelled otherwise all run.
    (GUARD + "    pass\nelse:\n    import headline", ({"headline"}, set())),
    ("if True:\n    import headline", ({"headline"}, set())),
    (
        "from typing import TYPE_CHECKING\n\n\ndef f():\n    if TYPE_CHECKING:\n"
        "        import headline",
        ({"headline"}, set()),
    ),
    ("import typing\n\nif typing.TYPE_CHECKING:\n    import headline", ({"headline"}, set())),
    ("from foam_surrogate.judge import CLASS_CASES", (set(), set())),
    ("import foam_surrogate.scalar", (set(), set())),
    ("from studies import surrogates", (set(), set())),
]


@pytest.mark.parametrize(("source", "found"), IMPORTS)
def test_a_study_script_is_seen_however_an_import_names_it(
    source: str, found: tuple[set[str], set[str]]
):
    """By name, through the study's folder from the repository's root, or relative to the folder;
    the package's own modules (its ``judge`` among them) and the folder itself are no script."""
    assert study_imports(ast.parse(source)) == found
