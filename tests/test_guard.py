"""Where a run starts from (``foam_surrogate.guard``), on throwaway git repositories: only from a
pushed commit with nothing of its code modified or left out, which it records; and a run
recorded by an earlier commit is this code's only if that commit is an ancestor of HEAD and none
of the run's files changed since."""

from __future__ import annotations

import subprocess
from pathlib import Path

from foam_surrogate import guard

SOURCES = ("src", "studies/*.py", "pyproject.toml")
IDENTITY = (
    "-c",
    "user.name=test",
    "-c",
    "user.email=test@example.com",
    "-c",
    "commit.gpgsign=false",
)


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def commit(repo: Path, message: str) -> str:
    git(repo, "add", "-A")
    git(repo, *IDENTITY, "commit", "-q", "--no-verify", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def repository(path: Path) -> Path:
    """A made-up repository: code, a study's script and its data, an ignored folder; one commit,
    pushed."""
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    for name, text in {
        "src/pkg/a.py": "A = 1\n",
        "studies/s/run.py": "print(1)\n",
        "studies/s/data.csv": "x\n1\n",
        "pyproject.toml": "[project]\n",
        "README.md": "readme\n",
        ".gitignore": "build/\n",
    }.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    commit(path, "first")
    git(path, "update-ref", "refs/remotes/origin/main", "HEAD")
    return path


def test_a_run_starts_only_from_a_pushed_commit_with_nothing_of_its_code_modified_or_left_out(
    tmp_path: Path,
):
    repo = repository(tmp_path / "repo")
    head = git(repo, "rev-parse", "HEAD")
    assert guard.unready(repo, SOURCES) == []
    assert guard.code_version(repo, SOURCES) == {"commit": head, "modified": False}
    # What a run writes, beside its code or in an ignored folder, is neither code nor modified.
    (repo / "studies" / "s" / "out.json").write_text("{}\n")
    (repo / "studies" / "s" / "build").mkdir()
    (repo / "studies" / "s" / "build" / "b.py").write_text("print(2)\n")
    assert guard.unready(repo, SOURCES) == []
    assert guard.code_version(repo, SOURCES)["modified"] is False
    # A file of the code that git neither tracks nor ignores, in src or a study's script.
    for name in ("src/pkg/b.py", "studies/s/new.py"):
        (repo / name).write_text("B = 2\n")
        assert guard.unready(repo, SOURCES) == [f"{name} is not committed"]
        assert guard.code_version(repo, SOURCES) == {"commit": head, "modified": True}
        (repo / name).unlink()
    # A tracked file changed, in the working tree or only in the index, code or not.
    for name in ("src/pkg/a.py", "README.md", "studies/s/data.csv"):
        held = (repo / name).read_text()
        (repo / name).write_text(held + "more\n")
        assert guard.unready(repo, SOURCES) == [f"{name} differs from the commit"]
        assert guard.code_version(repo, SOURCES)["modified"] is True
        git(repo, "add", name)
        (repo / name).write_text(held)
        assert guard.unready(repo, SOURCES) == [f"{name} differs from the commit"]
        git(repo, "reset", "-q", "HEAD", "--", name)
    assert guard.unready(repo, SOURCES) == []
    # A commit that is not pushed.
    (repo / "README.md").write_text("later\n")
    later = commit(repo, "later")
    assert guard.unready(repo, SOURCES) == ["HEAD is not pushed: not in origin/main"]
    assert guard.code_version(repo, SOURCES) == {"commit": later, "modified": False}


def test_a_run_from_an_earlier_commit_is_this_code_s_only_from_an_ancestor_with_its_files_unchanged(
    tmp_path: Path,
):
    repo = repository(tmp_path / "repo")
    paths = (*SOURCES, "studies/s/data.csv")
    recorded = guard.code_version(repo, SOURCES)
    assert guard.since(repo, recorded, paths) == []
    # Commits that change none of the run's files: its outputs, the README.
    (repo / "studies" / "s" / "out.json").write_text("{}\n")
    (repo / "README.md").write_text("results\n")
    commit(repo, "the run's outputs")
    assert guard.since(repo, recorded, paths) == []
    # A run made with its code modified is no commit's.
    assert guard.since(repo, recorded | {"modified": True}, paths) == [
        "it was made with code that differs from its commit"
    ]
    # A commit that changes one of its files, code or data, or adds one.
    for name in ("src/pkg/a.py", "studies/s/data.csv", "src/pkg/c.py"):
        target = repo / name
        held = target.read_text() if target.exists() else None
        target.write_text("changed\n")
        commit(repo, f"change {name}")
        assert guard.since(repo, recorded, paths) == [
            f"{name} has changed since its commit {recorded['commit'][:12]}"
        ]
        if held is None:
            target.unlink()
        else:
            target.write_text(held)
        commit(repo, f"restore {name}")
        assert guard.since(repo, recorded, paths) == []
    # A commit that is not an ancestor of HEAD: on another branch, or not in the repository.
    git(repo, "checkout", "-q", "-b", "side")
    (repo / "README.md").write_text("side\n")
    sha = commit(repo, "side")
    side = {"commit": sha, "modified": False}
    git(repo, "checkout", "-q", "main")
    assert guard.since(repo, side, paths) == [f"its commit {sha[:12]} is not in HEAD"]
    gone = recorded | {"commit": "0" * 40}
    assert guard.since(repo, gone, paths) == [f"its commit {'0' * 12} is not in HEAD"]
    # A name that is not a commit's full one: a branch, HEAD or an abbreviation, each of which
    # git would resolve to HEAD's commit, or none.
    for name in ("HEAD", "main", "HEAD^{}", git(repo, "rev-parse", "HEAD")[:12], None, 40):
        named = recorded | {"commit": name}
        assert guard.since(repo, named, paths) == [f"its commit {name!r} is not a full commit id"]
