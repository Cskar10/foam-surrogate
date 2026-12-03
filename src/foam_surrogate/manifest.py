"""The dataset's manifest, read only as far as its training and validation rows.

The manifest (``studies/dataset/manifest.csv``) lists the 500 training cases, then the 50
validation cases, then the judged sets. Until the freeze nothing may read a judged case's labels
(prereg.md, "The freeze"), so the readers here take the rows that head the file, check each by
name and set before taking it, and stop after the last validation row: no judged row is parsed.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

#: The sets that head the manifest, in order, with their case counts.
SETS: tuple[tuple[str, int], ...] = (("train", 500), ("validation", 50))


def names(sets: tuple[tuple[str, int], ...] = SETS) -> list[str]:
    """The cases of ``sets``, in the manifest's order: ``train-001`` to ``validation-050``."""
    return [f"{kind}-{k:03d}" for kind, count in sets for k in range(1, count + 1)]


def head(lines: Iterable[str], sets: tuple[tuple[str, int], ...] = SETS) -> list[dict[str, str]]:
    """The rows of ``sets`` that head the manifest's ``lines``, each checked by name and set before
    it is taken, and not a line after them."""
    reader = csv.DictReader(lines)
    rows: list[dict[str, str]] = []
    for name in names(sets):
        kind = name.rsplit("-", 1)[0]
        row = next(reader, None)
        if row is None or (row["name"], row["set"]) != (name, kind):
            raise ValueError(f"the manifest: expected {name}, of the {kind} set, next")
        rows.append(row)
    return rows


def rows(root: Path, sets: tuple[tuple[str, int], ...] = SETS) -> list[dict[str, str]]:
    """The training and validation rows of ``root``'s ``manifest.csv``."""
    with (root / "manifest.csv").open() as f:
        return head(f, sets)
