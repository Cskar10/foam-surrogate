"""The camber study's design (README.md, "The cases"): 32 cases, 8 on each of the NACA 5-digit
series' four other simple mean lines, the 210, 220, 240 and 250, drawn once from a seed.

    uv run --group design python studies/camber/design.py

writes ``design.csv``, or checks that the one there is the same draw; it never writes over it.

The draw is the dataset's (``studies/dataset/generate.py``, ``design``), as its 230xx set was
drawn: one scrambled Sobol sequence over the thickness, the angle of attack and the Reynolds
number, each over the dataset's in-distribution range, here of 32 points from the seed 7 (the
dataset's sets took 1 to 6). Its points are cut into four blocks of 8, in sequence order, one for
each line in the order 210, 220, 240, 250: each block of a base-2 Sobol sequence that starts at a
multiple of 8 is a net of its own, so each line's 8 cases fall one in each eighth of each input's
range. A case is named for its line's set (``210xx-001``), and like the dataset's 230xx cases it
has no m or p: its family names its mean line (``foam_surrogate.thin_airfoil.section_of``).
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DESIGN = HERE / "design.csv"
README = HERE / "README.md"
#: The README's rule: its text above this heading, held to the SHA-256 it was committed with
#: (``RULE``), so that the commands that fit and predict refuse to run under another rule.
RULE_ENDS = b"\n## Files\n"
RULE = "5f0dcbb47dad0d6806eb8d5a8a94034ce14bfad7942855841a14d949cc56f5f1"
#: The mean lines, in the order their blocks of the sequence are taken, and each one's cases.
LINES = ("210", "220", "240", "250")
PER_LINE = 8
#: The seed of the scrambled Sobol sequence.
SEED = 7
#: The dataset's in-distribution ranges of the thickness, the angle of attack in degrees and the
#: Reynolds number (``studies/dataset/generate.py``, ``SPACE``).
SPACE = {"t": (0.08, 0.18), "alpha_deg": (-4.0, 10.0), "reynolds": (2.0e6, 6.0e6)}
#: The dataset's design columns.
COLUMNS = ("name", "set", "seed", "family", "m", "p", "t", "alpha_deg", "reynolds")


def draw() -> list[dict[str, str]]:
    """The design's rows, as text: the sequence's points scaled to the ranges, a block of
    ``PER_LINE`` to each line in turn, each float written exactly (shortest round-trip form)."""
    from scipy.stats import qmc

    size = len(LINES) * PER_LINE
    lows, highs = zip(*SPACE.values(), strict=True)
    sobol = qmc.Sobol(d=len(SPACE), scramble=True, rng=SEED)
    points = qmc.scale(sobol.random_base2(math.ceil(math.log2(size)))[:size], lows, highs)
    rows: list[dict[str, str]] = []
    for k, point in enumerate(points):
        line = LINES[k // PER_LINE]
        values = {key: repr(float(v)) for key, v in zip(SPACE, point, strict=True)}
        kind = f"{line}xx"
        name = f"{kind}-{k % PER_LINE + 1:03d}"
        rows.append(
            {"name": name, "set": kind, "seed": str(SEED), "family": kind, "m": "", "p": ""}
            | values
        )
    return rows


def table(rows: list[dict[str, str]]) -> str:
    """The design as CSV text, in ``COLUMNS``' order."""
    lines = [",".join(COLUMNS)]
    lines += [",".join(row[column] for column in COLUMNS) for row in rows]
    return "\n".join(lines) + "\n"


def rule(text: bytes) -> str | None:
    """The README's rule, the text above ``RULE_ENDS``, or None where that heading is not there
    once."""
    if text.count(RULE_ENDS) != 1:
        return None
    return hashlib.sha256(text.split(RULE_ENDS)[0]).hexdigest()


def contents(path: Path) -> bytes | None:
    """A file's bytes, or None where it is not there."""
    return path.read_bytes() if path.exists() else None


def unchanged(design: bytes | None, readme: bytes | None) -> list[str]:
    """Why a design and a README, given as their bytes (None for a file that is not there), are
    not the study's: the design is not the draw from the seed, or the README's rule is not the one
    committed (``RULE``). Nothing, if both are."""
    problems: list[str] = []
    if design != table(draw()).encode():
        problems.append(f"{DESIGN.name} is not the draw from seed {SEED}")
    if (rule(readme) if readme is not None else None) != RULE:
        problems.append(f"{README.name}'s rule is not the one committed (its SHA-256)")
    return problems


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.parse_args(argv)
    text = table(draw())
    if DESIGN.exists():
        if DESIGN.read_text() != text:
            raise SystemExit(f"{DESIGN} is not the draw from seed {SEED}; it is not written over")
        print(f"{DESIGN} is the draw from seed {SEED}")
        return
    DESIGN.write_text(text)
    print(f"wrote {DESIGN}")


if __name__ == "__main__":
    main()
