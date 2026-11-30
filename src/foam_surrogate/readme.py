"""A study's committed text carried in its README between two markers, so that the numbers in
the README are the ones its script wrote, and a test can say so; and, for text written by hand,
the means to check that every number in it comes from a committed file."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence


def markers(name: str) -> tuple[str, str]:
    """The two lines that hold the text of the file ``name`` in a README."""
    return f"<!-- {name}: begin -->", f"<!-- {name}: end -->"


def readme_block(text: str) -> str:
    """A study's text as a block of its README: without its title, every heading one level down."""
    body = text.split("\n", 2)[2]
    return "\n".join("#" + line if line.startswith("##") else line for line in body.split("\n"))


def with_block(readme: str, name: str, block: str) -> str:
    """The README with the text between the two markers of ``name`` replaced by ``block``."""
    begin, end = markers(name)
    if (
        readme.count(begin) != 1
        or readme.count(end) != 1
        or readme.index(begin) > readme.index(end)
    ):
        raise ValueError(f"README.md needs each of the two {name} markers once, begin before end")
    head, rest = readme.split(begin)
    return f"{head}{begin}\n\n{block}\n{end}{rest.split(end)[1]}"


def section(text: str, title: str) -> str:
    """The text of the Markdown section ``## title``, up to the next section."""
    heading = f"\n## {title}\n"
    if heading not in text:
        raise ValueError(f"the text has no section {title!r}")
    return text.split(heading, 1)[1].split("\n## ", 1)[0]


def numbers(text: str, names: Sequence[str] = ()) -> list[str]:
    """The numbers in Markdown text, digits joined to a word included, leaving out link targets,
    a link's text where it is the path it links to (``[studies/naca0012](studies/...)``) and the
    ``names`` given (``"NACA 0012"``). Numbers written as words are not seen."""

    def link(found: re.Match[str]) -> str:
        shown, target = found.group(1), found.group(2)
        return "" if "/" in shown and target.startswith(shown) else shown

    text = re.sub(r"!?\[([^\]]*)\]\(([^)]*)\)", link, text)
    for name in names:
        text = text.replace(name, "")
    return re.findall(r"(?<!\d)(?<!\d[.,])\d+(?:,\d{3})*(?:\.\d+)?", text)


#: What may stand at the edge of a claim that starts or ends in a number, so that nothing
#: carries the number on: before it, a space or an opening bracket (or the start of the text);
#: after it, the end of the text, or punctuation that ends a clause and then a space. After the
#: number, a sign, a unit or a multiplier is refused, joined or a space away; before it, only one
#: joined to it, since a list item may open with a claim ("- 263 of the 790 ...").
RUNS_ON_BEFORE = re.compile(r"[^\s(]\Z")
RUNS_ON_AFTER = re.compile(r"(?!$|[.;:,)]+(?:\s|$))")


def where(text: str, claim: str) -> int:
    """Where ``claim`` stands whole in ``text``: no number at either end of it runs on past that
    end (``761`` inside ``761,000``, ``-263``, ``0.053%`` or ``761 thousand``). -1 if it does
    not."""
    start = 0
    while (at := text.find(claim, start)) >= 0:
        before, after = text[:at], text[at + len(claim) :]
        if not (claim[0].isdigit() and RUNS_ON_BEFORE.search(before)) and not (
            claim[-1].isdigit() and RUNS_ON_AFTER.match(after)
        ):
            return at
        start = at + 1
    return -1


def unbacked(
    text: str, claims: Mapping[str, Sequence[str]], names: Sequence[str] = ()
) -> list[tuple[str, str]]:
    """What the sections of ``text`` named in ``claims`` say that no committed file backs: each
    claim not found whole in its section, and each number left over once every claim is taken
    out of it. A claim is a sentence written from the committed files."""
    found: list[tuple[str, str]] = []
    for title, said in claims.items():
        # On one line, as a claim may wrap, and without bold: **761** says 761.
        rest = " ".join(section(text, title).replace("**", "").split())
        for claim in said:
            at = where(rest, claim)
            if at < 0:
                found.append((title, claim))
            else:
                rest = rest[:at] + " " + rest[at + len(claim) :]
        found += [(title, number) for number in numbers(rest, names)]
    return found
