"""The README blocks: a study's committed text carried between two markers."""

from __future__ import annotations

import pytest

from foam_surrogate.readme import readme_block, with_block


def test_a_block_takes_the_place_of_the_text_between_its_markers_and_of_nothing_else():
    readme = "head\n<!-- x.md: begin -->\n\nold\n<!-- x.md: end -->\ntail\n"
    assert with_block(readme, "x.md", "new\n") == (
        "head\n<!-- x.md: begin -->\n\nnew\n\n<!-- x.md: end -->\ntail\n"
    )


@pytest.mark.parametrize(
    "readme",
    [
        "no markers here",
        "<!-- x.md: begin -->\n<!-- x.md: begin -->\n<!-- x.md: end -->",
        "<!-- x.md: end -->\ntext\n<!-- x.md: begin -->\n",  # the wrong way round
    ],
)
def test_a_readme_without_its_two_markers_in_order_is_refused(readme: str):
    with pytest.raises(ValueError, match="x.md"):
        with_block(readme, "x.md", "new")


def test_a_block_drops_the_title_and_takes_every_heading_one_level_down():
    text = "# Title\n\n## Section\n\ntext\n\n### Part\n\n#hashtag\n"
    assert readme_block(text) == "### Section\n\ntext\n\n#### Part\n\n#hashtag\n"
