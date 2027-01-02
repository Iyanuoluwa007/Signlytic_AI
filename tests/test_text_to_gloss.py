"""The rule-based English to gloss converter used by the Python server."""
from pathlib import Path
import sys

import pytest

# Imported directly: the src.inference package loads torch, which CI does not have.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "inference"))

from speech_to_bsl import TextToGloss


@pytest.fixture(scope="module")
def converter() -> TextToGloss:
    return TextToGloss(mode="simple")


@pytest.mark.parametrize("apostrophe", ["'", "\u2019", "\u2018", "\u02bc", "\uff07"])
@pytest.mark.parametrize(
    ("english", "glosses"),
    [
        ("I don't like it", ["I", "NOT", "LIKE"]),
        ("I can't come", ["I", "NOT", "COME"]),
        ("It isn't safe", ["NOT", "SAFE"]),
    ],
)
def test_not_survives_any_kind_of_apostrophe(converter, apostrophe, english, glosses) -> None:
    assert converter.convert(english.replace("'", apostrophe)) == glosses


def test_curly_quotation_marks_are_still_dropped(converter) -> None:
    assert converter.convert("He said \u2018hello friend\u2019") == converter.convert("He said hello friend")
