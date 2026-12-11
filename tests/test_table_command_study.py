"""``studies/surrogates/table.py`` run as the one command that writes the top README's tables and
``results.md``, as the study README runs it: on a copy of what it reads (``table.py``, the modules
it imports beside it, and its files), whose tables are blanked and whose ``results.md`` is absent,
from a folder of its own, with nothing on ``PYTHONPATH``, so that those modules must be found
beside it as a plain run finds them, and not through the tests' ``sys.path``. And the imports that
keep it one command: ``layout.py`` imports no script of the study, and ``readme_tables.py`` imports
``layout.py`` and takes ``table.py`` for the type checker alone, by names ``table.py`` has."""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from test_results_md_study import script

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / "studies" / "surrogates"
#: ``table.py`` and the modules it imports beside it: a new one is added here on purpose.
SCRIPTS = ("table.py", "layout.py", "readme_tables.py")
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


def test_the_command_writes_the_committed_tables_and_results_md_from_a_copy(tmp_path: Path):
    copy = tmp_path / "repository"
    for name in READ:
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, copy / name)
    for name in SCRIPTS:
        shutil.copyfile(STUDY / name, copy / "studies" / "surrogates" / name)
    readme, report = copy / "README.md", copy / "studies" / "surrogates" / "results.md"
    readme.write_text(blanked(readme.read_text()))
    assert len(START.findall(readme.read_text())) == 3
    assert readme.read_bytes() != (ROOT / "README.md").read_bytes()  # the tables are gone
    assert not report.exists()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    # PYTHONPATH could lend the command the tests' own paths; PYTHONHOME is a shell's own Python's.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    command = [sys.executable, "-B", str(copy / "studies" / "surrogates" / "table.py")]
    run = subprocess.run(
        command, cwd=elsewhere, env=env, capture_output=True, text=True, timeout=300, check=False
    )
    assert run.returncode == 0, run.stderr
    assert readme.read_bytes() == (ROOT / "README.md").read_bytes()
    assert report.read_bytes() == (STUDY / "results.md").read_bytes()


def study_imports(tree: ast.Module) -> tuple[set[str], set[str]]:
    """The study's scripts a module imports when it runs, and those it imports in a top-level
    ``if TYPE_CHECKING:`` block, which runs for the type checker alone (its ``else`` runs). Only
    ``import`` statements are read (not ``importlib`` or ``__import__``), and only that spelling of
    the guard: ``typing.TYPE_CHECKING``, or the guard inside a ``try``, counts as running."""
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
            names = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module.split(".")[0]]
        else:
            continue
        for name in names:
            if name in scripts:
                (types if id(node) in typed else runs).add(name)
    return runs, types


def test_layout_imports_no_script_and_readme_tables_takes_table_for_the_type_checker_alone():
    assert study_imports(ast.parse((STUDY / "layout.py").read_text())) == (set(), set())
    readme = ast.parse((STUDY / "readme_tables.py").read_text())
    assert study_imports(readme) == ({"layout"}, {"table"})
    names = [
        alias.name
        for node in ast.walk(readme)
        if isinstance(node, ast.ImportFrom) and node.module == "table"
        for alias in node.names
    ]
    table = script()
    assert names and all(hasattr(table, name) for name in names)
