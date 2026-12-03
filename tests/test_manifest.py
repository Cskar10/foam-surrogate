"""The dataset manifest's training and validation rows, read without parsing a judged row."""

from collections.abc import Iterator

import pytest

from foam_surrogate import manifest

HEADER = "name,set,seed,Cl_fine\n"
ROWS = [
    "train-001,train,11,0.5\n",
    "train-002,train,12,0.6\n",
    "validation-001,validation,13,0.7\n",
]
SETS = (("train", 2), ("validation", 1))


def stream(lines: list[str]) -> Iterator[str]:
    """The lines, then a failure if the line after them is asked for."""
    yield from lines
    raise AssertionError("a line after the validation rows was asked for")


def test_the_rows_are_taken_in_order_and_not_a_line_after_the_last_validation_row():
    rows = manifest.head(stream([HEADER, *ROWS]), SETS)
    assert [(row["name"], row["set"], row["Cl_fine"]) for row in rows] == [
        ("train-001", "train", "0.5"),
        ("train-002", "train", "0.6"),
        ("validation-001", "validation", "0.7"),
    ]


@pytest.mark.parametrize(
    "lines",
    [
        [HEADER, ROWS[1], ROWS[0], ROWS[2]],  # out of order
        [HEADER, ROWS[0], ROWS[1]],  # one missing at the end
        [HEADER, ROWS[0], ROWS[1], "validation-001,train,13,0.7\n"],  # the wrong set
        [HEADER, ROWS[0], "train-003,train,12,0.6\n", ROWS[2]],  # the wrong name
    ],
)
def test_a_row_that_is_not_the_next_expected_case_is_refused(lines: list[str]):
    with pytest.raises(ValueError, match="expected"):
        manifest.head(iter(lines), SETS)


def test_the_parsed_sets_are_the_500_training_and_50_validation_cases():
    assert manifest.SETS == (("train", 500), ("validation", 50))
    assert manifest.names() == [f"train-{k:03d}" for k in range(1, 501)] + [
        f"validation-{k:03d}" for k in range(1, 51)
    ]
