"""A study's committed text carried in its README between two markers, so that the numbers in
the README are the ones its script wrote, and a test can say so."""

from __future__ import annotations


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
