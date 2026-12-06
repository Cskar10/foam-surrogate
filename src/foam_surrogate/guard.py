"""Where a run starts from, for a run whose results are committed and judged by the commit that
made them: the searches of question 4, and the timing of each surrogate's predictions.

Such a run starts only from a commit that is pushed (in ``origin/main``), with no tracked file
differing from it and no file of its code (``sources``, as git pathspecs) that git neither tracks
nor ignores, and it records that commit and whether anything of its code differed from it
(``code_version``). A run recorded by an earlier commit is this code's only if it was made with
nothing modified, its commit, named by its full id, is an ancestor of HEAD, and none of the run's
files (``paths``) changed between that commit and HEAD (``since``): so a commit of the run's
outputs, or of any file it does not read, does not set it apart.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def changed(repo: Path) -> list[str]:
    """The tracked files that differ from HEAD, in the index or in the working tree."""
    names = git(repo, "diff", "--name-only", "HEAD").splitlines()
    names += git(repo, "diff", "--name-only", "--cached", "HEAD").splitlines()
    return sorted(set(names))


def untracked(repo: Path, sources: Sequence[str]) -> list[str]:
    """The files of the code (``sources``) that git neither tracks nor ignores."""
    return git(repo, "ls-files", "--others", "--exclude-standard", "--", *sources).splitlines()


def pushed(repo: Path) -> bool:
    """Whether HEAD is in origin/main."""
    ancestor = ["git", "merge-base", "--is-ancestor", "HEAD", "origin/main"]
    return subprocess.run(ancestor, cwd=repo, capture_output=True).returncode == 0


def unready(repo: Path, sources: Sequence[str]) -> list[str]:
    """What keeps a run from starting: a tracked file that differs from HEAD, a file of the code
    that is not committed, and a HEAD that is not pushed."""
    found = [f"{name} differs from the commit" for name in changed(repo)]
    found += [f"{name} is not committed" for name in untracked(repo, sources)]
    if not pushed(repo):
        found.append("HEAD is not pushed: not in origin/main")
    return found


def code_version(repo: Path, sources: Sequence[str]) -> dict[str, Any]:
    """The commit a run starts from, and whether anything of its code differs from it."""
    modified = bool(changed(repo) or untracked(repo, sources))
    return {"commit": git(repo, "rev-parse", "HEAD"), "modified": modified}


def since(repo: Path, recorded: Mapping[str, Any], paths: Sequence[str]) -> list[str]:
    """Why a run recorded with ``recorded`` (a ``code_version``) is not this code's: it was made
    with code that differs from its commit, its commit is not named by its full id (a branch, HEAD
    or an abbreviation names whatever commit git finds now), its commit is not an ancestor of HEAD,
    or a file of ``paths`` changed between its commit and HEAD. Nothing, if it is this code's."""
    if recorded.get("modified") is not False:
        return ["it was made with code that differs from its commit"]
    commit = recorded.get("commit")
    if not (isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit)):
        return [f"its commit {commit!r} is not a full commit id"]
    ancestor = ["git", "merge-base", "--is-ancestor", commit, "HEAD"]
    if subprocess.run(ancestor, cwd=repo, capture_output=True).returncode != 0:
        return [f"its commit {commit[:12]} is not in HEAD"]
    names = git(repo, "diff", "--name-only", commit, "HEAD", "--", *paths).splitlines()
    return [f"{name} has changed since its commit {commit[:12]}" for name in names]
